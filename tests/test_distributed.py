"""Devices, fog nodes and the server as separate processes must decide exactly as the simulator does,
and fog nodes must hold up when attackers crowd onto one of them or when a node itself lies. Updates are
signed, links can be encrypted, and fog nodes can mask their combined updates."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from bcfl_ids.config import DEFENCES, FOG_OF, REP_PROBATION, SimConfig
from bcfl_ids.distributed import wire
from bcfl_ids.distributed.device import Device
from bcfl_ids.distributed.fog import FogNode
from bcfl_ids.distributed.run import run_federation
from bcfl_ids.distributed.security import MaskingKey, SigningKey, from_fixed, make_certificates, mask, unmask_sum
from bcfl_ids.distributed.server import AggregationServer
from bcfl_ids.distributed.topology import classic, load_device, scaled
from bcfl_ids.distributed.wire import Endpoint, WireError, decode, encode, post
from bcfl_ids.ledger import InMemoryLedger
from bcfl_ids.simulator import run_simulation, weights_hash
from bcfl_ids.storage import UpdateStore, cid_from_hash
from bcfl_ids.reverify import recheck_run

from conftest import make_clients


def cfg(**kw) -> SimConfig:
    return SimConfig(**{"rounds": 3, "batch_size": 64, **kw})


@pytest.fixture(scope="module")
def data_file(tmp_path_factory):
    """The synthetic federation, written in the layout device processes read."""
    clients = make_clients()
    arrays = {"devices": np.array([c.device for c in clients])}
    for c in clients:
        arrays |= {f"x_train_{c.device}": c.x_train, f"y_train_{c.device}": c.y_train, f"x_test_{c.device}": c.x_test, f"y_test_{c.device}": c.y_test}
    path = tmp_path_factory.mktemp("federation") / "devices.npz"
    np.savez(path, **arrays)
    return str(path), clients


def simulate(clients, config: SimConfig) -> dict:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # the device processes train with one thread each
    try:
        return run_simulation(clients, config)
    finally:
        torch.set_num_threads(threads)


def comparable(records: list[dict]) -> list[tuple]:
    return [(r["round"], r["client"], r["record_hash"], r["rep_after"]) for r in records]


def test_wire_round_trip_keeps_dtype_and_values():
    a = np.arange(5, dtype=np.float64) / 3
    header, payload = decode(encode({"x": 1}, a))
    assert header == {"x": 1} and payload.dtype == np.float64 and np.array_equal(payload, a)
    header, payload = decode(encode({"y": [1, 2]}))
    assert header == {"y": [1, 2]} and payload is None


def test_endpoint_reports_errors_instead_of_dropping_the_connection():
    def boom(header, payload):
        raise ValueError("bad input")

    endpoint = Endpoint({"/boom": boom}).start()
    try:
        with pytest.raises(WireError, match="bad input"):
            post(endpoint.url, "/boom", {})
        with pytest.raises(WireError, match="no route"):
            post(endpoint.url, "/missing", {})
    finally:
        endpoint.close()


@pytest.mark.parametrize("defence,attack,attackers", [("fog", "sign_flip", [4, 8]), ("fog", "label_flip", [2]), ("proposed", "scaling", [1, 5, 9]), ("fog_cross", "sign_flip", [4, 5, 6])])
def test_processes_decide_exactly_as_the_simulator(data_file, defence, attack, attackers):
    path, clients = data_file
    config = cfg(defence=defence, attack=attack, n_attackers=len(attackers), attacker_ids=attackers)
    sim = simulate(clients, config)
    net = run_federation(config, path, timeout=180)
    assert net["error"] is None and all("error" not in d for d in net["workers"].values())
    assert comparable(net["records"]) == comparable(sim["records"])
    assert [m["model_hash"] for m in net["models"]] == [h["model_hash"] for h in sim["history"]]
    assert torch.equal(net["weights"], sim["weights"])
    expected_fog = FOG_OF if DEFENCES[defence].fog else dict.fromkeys(FOG_OF)
    assert {r["client"]: r["fog"] for r in net["records"]} == expected_fog


def test_fog_nodes_hold_back_what_they_reject_and_the_run_still_rechecks(data_file, tmp_path):
    path, _ = data_file
    config = cfg(defence="fog", attack="sign_flip", n_attackers=2, attacker_ids=[4, 8])
    net = run_federation(config, path, store_dir=str(tmp_path / "store"), timeout=180)
    assert net["error"] is None
    fog = net["traffic"]["fog"]
    assert fog["A"]["held_back"] == 0 and fog["B"]["held_back"] == 3 and fog["C"]["held_back"] == 3
    update_bytes = net["weights"].numel() * 4
    assert fog["B"]["forwarded_bytes"] == 2 * 3 * update_bytes  # two of three devices, three rounds

    # The server never received the rejected updates, but the fog nodes stored them, so an
    # auditor can fetch every update by its on-chain hash and rerun every decision.
    store = UpdateStore(tmp_path / "store")
    for r in net["records"]:
        store.get(cid_from_hash(r["update_hash"]))
    ledger_entries = [{"round": r["round"], "client": r["client"], "score": r["score"], "rep_before": r["rep_before"], "update_hash": r["update_hash"]} for r in net["records"]]
    data = np.load(path)
    sizes = {d: len(data[f"y_train_{d}"]) for d in range(1, 10)}
    report = recheck_run(net["config"], ledger_entries, net["models"], sizes, store)
    assert report["valid"], report["problems"]


def test_a_crowded_fog_node_cannot_hide_its_attackers_with_the_cross_node_check(data_file):
    """All three devices of fog node B attack. B's own median is theirs, so B's own gate passes them;
    against the median across nodes they fail, and no honest device is turned away."""
    path, _ = data_file
    attackers = [4, 5, 6]
    runs = {d: run_federation(cfg(defence=d, attack="sign_flip", n_attackers=3, attacker_ids=attackers), path, timeout=180) for d in ("fog", "fog_cross")}
    for result in runs.values():
        assert result["error"] is None
    used = {d: {r["client"] for r in r_["records"] if r["included"]} & set(attackers) for d, r_ in runs.items()}
    assert used["fog"] == set(attackers)
    assert used["fog_cross"] == set()
    assert all(r["gate_passed"] for r in runs["fog_cross"]["records"] if r["client"] not in attackers)
    checks = runs["fog_cross"]["timeline"][-1]["fog_checks"]
    assert checks["B"]["crowded"] and not checks["A"]["crowded"] and not checks["C"]["crowded"]
    assert all(c["passed"] for c in checks.values())  # B is crowded, but it reported honestly


def test_crafted_attacks_run_over_the_network_with_the_attackers_own_updates(data_file):
    path, _ = data_file
    with pytest.raises(ValueError, match="attackers' channel"):
        Device(make_clients()[0], "http://x", "http://x", cfg(attack="minmax", n_attackers=1, attacker_ids=[1]))
    attackers = [1, 2]
    net = run_federation(cfg(defence="fog_cross", attack="minmax", n_attackers=2, attacker_ids=attackers), path, timeout=180)
    assert net["error"] is None
    rows = [r for r in net["records"] if r["client"] in attackers]
    assert len(rows) == 6 and len({(r["round"], r["update_hash"]) for r in rows}) == 3  # one crafted update per round, shared


@pytest.mark.parametrize("forward", ["updates", "aggregate"])
@pytest.mark.parametrize("misbehave", ["pass_all", "flip"])
def test_the_server_catches_a_fog_node_that_lies(data_file, tmp_path, forward, misbehave):
    """Fog node B passes its attackers' updates on as clean, or reverses what it sends. The server
    re-scores what B forwarded and samples what B held back from the store, so B loses reputation
    and nothing it let through reaches the model."""
    path, _ = data_file
    attackers = [4, 5]
    config = cfg(defence="fog_cross", attack="sign_flip", n_attackers=2, attacker_ids=attackers, rounds=4)
    net = run_federation(config, path, store_dir=str(tmp_path / "store"), forward=forward, bad_fogs=["B"], fog_attack=misbehave, timeout=180, spot_checks=3)
    assert net["error"] is None
    assert not any(r["included"] for r in net["records"] if r["client"] in attackers)
    assert all(not t["fog_checks"]["B"]["passed"] for t in net["timeline"])
    assert all(t["fog_checks"][f]["passed"] for t in net["timeline"] for f in ("A", "C"))
    assert net["fog_reputation"]["B"] < REP_PROBATION < net["fog_reputation"]["A"] == net["fog_reputation"]["C"]
    if forward == "aggregate":
        assert all(t["fog_checks"]["B"]["left_out"] for t in net["timeline"])


def test_virtual_devices_share_out_real_records_without_overlap(data_file):
    path, clients = data_file
    topo = scaled(per_source=3, n_fog=2)
    assert len(topo.devices) == 27 and set(topo.fogs) == {"F000", "F001"}
    for fog, members in topo.fogs.items():
        assert len({topo.source[d][0] for d in members}) > 1  # each node serves a mix of device types
    real = clients[0]
    shares = [load_device(d, topo.source[d], path) for d in topo.devices if topo.source[d][0] == real.device]
    rows = np.concatenate([s.x_train for s in shares])
    assert len(rows) == len(real.x_train)
    assert np.array_equal(np.sort(rows, axis=0), np.sort(real.x_train, axis=0))  # every real row, once


def test_aggregating_fog_nodes_cut_server_traffic_and_keep_attackers_out(data_file):
    path, _ = data_file
    topo = scaled(per_source=2, n_fog=2)
    attackers = [d for d in topo.devices if d % 3 == 0][:3]
    config = cfg(defence="fog", attack="sign_flip", n_attackers=len(attackers), attacker_ids=attackers)
    runs = {mode: run_federation(config, path, topology=topo, forward=mode, workers=2, timeout=180) for mode in ("updates", "aggregate")}
    for result in runs.values():
        assert result["error"] is None
        last = result["records"][-len(topo.devices):]
        assert {r["client"] for r in last if not r["included"]} == set(attackers)
    per_round = {mode: r["timeline"][-1]["server"]["bytes_in"] for mode, r in runs.items()}
    update_size = runs["updates"]["weights"].numel() * 4
    assert per_round["updates"] > (len(topo.devices) - len(attackers)) * update_size  # every passing update
    assert per_round["aggregate"] < 3 * update_size  # one combined update per fog node
    fog = runs["aggregate"]["timeline"][-1]["fog"]
    assert sum(f["rejected"] for f in fog.values()) == len(attackers)


def test_fog_nodes_classify_live_traffic_with_the_latest_model(data_file):
    path, _ = data_file
    topo = scaled(per_source=1, n_fog=2)
    net = run_federation(cfg(defence="fog", rounds=4), path, topology=topo, forward="aggregate", workers=2, stream_rate=20, linger=2, timeout=180)
    assert net["error"] is None
    final = net["fog_final"]
    assert set(final) == {"F000", "F001"}
    for counters in final.values():
        d = counters["detect"]
        assert d["flows"] > 0 and d["labelled"] == d["flows"]
        assert d["model_round"] == 5  # the trained model, after round 4
        assert sum(d["by_class"]) == d["flows"]
    right = sum(c["detect"]["correct"] for c in final.values()) / sum(c["detect"]["labelled"] for c in final.values())
    assert right > 0.8


def test_tls_encrypts_every_link_and_changes_no_decision(data_file, tmp_path):
    path, _ = data_file
    config = cfg(defence="fog_cross", attack="sign_flip", n_attackers=2, attacker_ids=[4, 5], rounds=2)
    plain = run_federation(config, path, timeout=180)
    tls = run_federation(config, path, timeout=180, tls=True)
    assert tls["error"] is None and tls["tls"]
    assert comparable(tls["records"]) == comparable(plain["records"])
    assert torch.equal(tls["weights"], plain["weights"])

    # Only clients that trust the federation's authority get through, and only over TLS.
    made = make_certificates(tmp_path / "ours", ["127.0.0.1"])
    other = make_certificates(tmp_path / "theirs", ["127.0.0.1"])
    before = wire.tls_state()
    try:
        wire.use_tls(made["ca"], **made["hosts"]["127.0.0.1"])
        endpoint = Endpoint({"/x": lambda h, p: ({"ok": True}, None)}).start()
        assert endpoint.url.startswith("https://") and post(endpoint.url, "/x", {})[0] == {"ok": True}
        with pytest.raises(WireError):
            post(endpoint.url.replace("https", "http"), "/x", {}, wait_for=0.5)  # plain HTTP is refused
        wire.use_tls(other["ca"])
        with pytest.raises(WireError, match="CERTIFICATE_VERIFY_FAILED"):
            post(endpoint.url, "/x", {}, wait_for=0.5)  # a server this client cannot verify
        endpoint.close()
    finally:
        wire.restore_tls(before)


def test_masks_cancel_in_the_sum_and_hide_each_node():
    rng = np.random.default_rng(0)
    keys = {name: MaskingKey() for name in "ABC"}
    public = {name: k.public_hex() for name, k in keys.items()}
    values = {name: rng.normal(size=1000) * 100 for name in "ABC"}
    masked = {name: mask(values[name], name, keys[name], public, round_no=3) for name in "ABC"}
    assert np.abs(unmask_sum(list(masked.values())) - sum(values.values())).max() < 1e-6
    alone = from_fixed(masked["A"])  # what the server would read from one node's share
    assert abs(np.corrcoef(alone, values["A"])[0, 1]) < 0.1
    assert not np.array_equal(masked["A"], mask(values["A"], "A", keys["A"], public, round_no=4))  # fresh masks each round


def test_secure_aggregation_gives_the_same_model_without_showing_any_node(data_file):
    path, _ = data_file
    config = cfg(defence="fog_cross", attack="sign_flip", n_attackers=2, attacker_ids=[4, 5], rounds=3)
    plain = run_federation(config, path, timeout=180, forward="aggregate")
    secure = run_federation(config, path, timeout=180, forward="aggregate", secure_agg=True)
    assert secure["error"] is None and secure["secure_agg"]
    assert float((secure["weights"] - plain["weights"]).abs().max()) < 1e-3
    assert [r["included"] for r in secure["records"]] == [r["included"] for r in plain["records"]]
    for t in secure["timeline"]:
        assert all(c["aggregate_cosine"] is None and c["passed"] for c in t["fog_checks"].values())  # nothing to compare: the server saw only the sum


def test_an_update_changed_by_a_fog_node_is_blamed_on_the_node(data_file, tmp_path):
    path, _ = data_file
    config = cfg(defence="fog_cross", attack="sign_flip", n_attackers=2, attacker_ids=[4, 5], rounds=3)
    net = run_federation(config, path, store_dir=str(tmp_path / "store"), bad_fogs=["B"], fog_attack="flip", timeout=180)
    assert net["error"] is None
    six = [r for r in net["records"] if r["client"] == 6]  # B's honest device: B reversed its update
    assert not any(r["included"] for r in six)
    assert all("changed after the device signed it" in r["reason"] for r in six)
    assert [r["rep_after"] for r in six] == [72, 74, 76]  # the device keeps its standing
    assert all(6 in t["fog_checks"]["B"]["forged"] for t in net["timeline"])


def test_an_update_sent_in_another_devices_name_is_turned_away():
    """In one process: a server, fog nodes and nine devices. Someone posts an update to fog node B in
    device 4's name, signed with their own key, before device 4 does. B refuses it at the door without
    keeping it, so the real device 4 still gets its update in, and nobody is blamed."""
    clients = make_clients()
    config = cfg(defence="fog_cross", rounds=1)
    topology = classic("fog_cross")
    server = AggregationServer(config, topology).start()
    fogs = {name: FogNode(name, members, server.endpoint.url, config.cos_min, config.ratio_max).start() for name, members in topology.fogs.items()}
    devices = [Device(c, server.endpoint.url, fogs[topology.fog_of[c.device]].endpoint.url, config) for c in clients]
    try:
        for d in devices:
            d.register()
        for d in devices:
            d.fetch_scale()
        announced = [d.next_round(0) for d in devices]  # each fog node learns of the round from its devices
        round_no, w = announced[0]
        fake = torch.zeros_like(w)
        with pytest.raises(WireError, match="not signed with device 4's key"):
            post(fogs["B"].endpoint.url, "/update", {"device": 4, "round": round_no, "n": 10, "signature": SigningKey().sign(4, round_no, 10, weights_hash(fake))}, fake.numpy())
        for d, (round_no, w) in zip(devices, announced):
            d.send(round_no, d.train(round_no, w))
        assert server.wait(60)
    finally:
        for f in fogs.values():
            f.close()
        server.close()
    assert fogs["B"].bad_signatures == 1 and fogs["B"].refused == 1
    assert all(r["gate_passed"] and r["included"] for r in server.records)
    assert server.fog_checks["B"]["passed"]
