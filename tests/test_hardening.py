"""Rough use: what a careless or hostile device, fog node or stranger can do, and what must still hold.

Everything runs in one process (server, fog nodes and devices as threads) with keys provisioned
ahead, as run_federation does, and short round deadlines so dropouts resolve in seconds.
"""
from __future__ import annotations

import socket
import struct
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
import torch

from bcfl_ids.config import DEFENCES, SimConfig
from bcfl_ids.defences import BROKEN, gate_round, score_updates
from bcfl_ids.distributed import fog as fog_module
from bcfl_ids.distributed.device import Device
from bcfl_ids.distributed.fog import FogNode
from bcfl_ids.distributed.security import SigningKey
from bcfl_ids.distributed.server import AggregationServer
from bcfl_ids.distributed.topology import classic
from bcfl_ids.distributed.wire import Endpoint, WireError, post
from bcfl_ids.simulator import weights_hash

from conftest import make_clients

TIMEOUT = 4.0  # fog nodes close a round 2 s after their first update; the server 6 s after the round opens


class Federation:
    def __init__(self, rounds=2, defence="fog_cross", forward="updates", secure=False):
        self.config = SimConfig(rounds=rounds, batch_size=64, defence=defence)
        self.topology = classic(defence)
        self.device_keys = {d: SigningKey() for d in self.topology.devices}
        self.node_keys = {f: SigningKey() for f in self.topology.fogs}
        self.forward = forward
        self.server = AggregationServer(self.config, self.topology, forward=forward, secure_agg=secure, round_timeout=TIMEOUT,
                                        device_keys={d: k.public_hex() for d, k in self.device_keys.items()},
                                        node_keys={f: k.public_hex() for f, k in self.node_keys.items()}).start()
        self.fogs = {name: self.start_fog(name) for name in self.topology.fogs}
        self.devices = {c.device: Device(c, self.server.endpoint.url, self.fogs[self.topology.fog_of[c.device]].endpoint.url, self.config, key=self.device_keys[c.device])
                        for c in make_clients()}

    def start_fog(self, name, port=0):
        node = FogNode(name, self.topology.fogs[name], self.server.endpoint.url, self.config.cos_min, self.config.ratio_max, forward=self.forward,
                       node_key=self.node_keys[name], round_timeout=TIMEOUT, port=port).start()
        time.sleep(0.2)  # its hello reaches the server
        return node

    def register(self):
        for d in self.devices.values():
            d.register()
        for d in self.devices.values():
            d.fetch_scale()

    def round(self, after, skip=(), change=None):
        announced = {d.id: d.next_round(after) for d in self.devices.values() if d.id not in skip}
        for d in self.devices.values():
            if d.id in skip:
                continue
            round_no, w = announced[d.id]
            update = d.train(round_no, w)
            d.send(round_no, change(d.id, update) if change else update)

    def wait_round(self, round_no, seconds=20):
        started = time.time()
        while self.server.round == round_no and not self.server.done and time.time() - started < seconds:
            time.sleep(0.1)

    def close(self):
        for node in self.fogs.values():
            node.close()
        self.server.close()


@pytest.fixture
def federation():
    made = []

    def make(**kw):
        made.append(Federation(**kw))
        return made[-1]

    yield make
    for f in made:
        f.close()


def test_endpoints_refuse_oversized_or_malformed_bodies_and_keep_serving(monkeypatch):
    monkeypatch.setattr("bcfl_ids.distributed.wire.MAX_BODY_BYTES", 1000)
    endpoint = Endpoint({"/x": lambda h, p: ({"ok": True}, None)}).start()
    try:
        port = int(endpoint.url.rsplit(":", 1)[1])
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            s.sendall(b"POST /x HTTP/1.1\r\nHost: x\r\nContent-Length: 10000000000\r\n\r\n")
            assert b" 413 " in s.recv(200)  # refused before anything is read
        for body in (b"", struct.pack(">I", 2) + b"[]", struct.pack(">I", 99) + b"{}"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(urllib.request.Request(endpoint.url + "/x", data=body, method="POST"), timeout=5)
        assert post(endpoint.url, "/x", {})[0] == {"ok": True}
    finally:
        endpoint.close()


def test_one_nan_update_fails_alone_and_leaves_everyone_elses_check_as_it_was():
    torch.manual_seed(0)
    updates = torch.randn(9, 40) * 0.1 + torch.randn(40)
    clean = score_updates(updates[[0, 1, 2, 4, 5, 6, 7, 8]], 0.1, 2.0)
    updates[3, 5] = float("nan")
    verdicts = score_updates(updates, 0.1, 2.0)
    assert verdicts[3].reason == BROKEN and not verdicts[3].passed
    assert [v.cosine for i, v in enumerate(verdicts) if i != 3] == [v.cosine for v in clean]
    cross = gate_round(updates, list(range(1, 10)), DEFENCES["fog_cross"], 0.1, 2.0)
    assert [v.passed for v in cross] == [True] * 3 + [False] + [True] * 5


def test_registration_checks_statistics_and_provisioned_keys_and_lets_a_device_rejoin(federation):
    f = federation()
    url = f.server.endpoint.url
    key = f.device_keys[1].public_hex()
    for stats in (np.ones(8), np.full(230, np.nan), np.ones(230, dtype=np.float32)):
        with pytest.raises(WireError):
            post(url, "/register", {"device": 1, "n": 10, "key": key}, stats)
    with pytest.raises(WireError, match="not the one provisioned"):
        post(url, "/register", {"device": 1, "n": 10, "key": SigningKey().public_hex()}, np.ones(230))
    f.register()
    assert f.server.round == 1
    again = Device(f.devices[1].client, url, f.devices[1].report_url, f.config, key=f.device_keys[1])
    again.register()  # the same device after a restart: same key, so it is let back in


def test_a_dead_device_does_not_stop_the_round(federation):
    f = federation(rounds=2)
    f.register()
    f.round(0, skip=(9,))
    f.wait_round(1)
    f.round(1)
    assert f.server.wait(20) and f.server.error is None
    assert [t["absent"] for t in f.server.timeline] == [[9], []]
    nine = [r for r in f.server.records if r["client"] == 9]
    assert nine[0]["missing"] and nine[0]["rep_after"] == nine[0]["rep_before"] and nine[1]["included"]


def test_a_fog_node_can_die_and_come_back(federation):
    f = federation(rounds=3)
    f.register()
    f.round(0)
    f.wait_round(1)
    port = int(f.fogs["B"].endpoint.url.rsplit(":", 1)[1])
    f.fogs["B"].close()
    f.round(1, skip=(4, 5, 6))
    f.wait_round(2)
    f.fogs["B"] = f.start_fog("B", port=port)
    f.round(2)
    assert f.server.wait(20) and f.server.error is None
    assert [t["absent"] for t in f.server.timeline] == [[], [4, 5, 6], []]
    assert f.server.timeline[1]["fog_checks"]["B"]["silent"] and f.server.timeline[2]["fog_checks"]["B"]["passed"]


def test_strangers_cannot_use_a_devices_slot_or_speak_for_a_fog_node(federation):
    f = federation(rounds=1)
    f.register()
    round_no, w = f.devices[4].next_round(0)
    zeros = torch.zeros_like(w)
    bad = {"device": 4, "round": round_no, "n": 5, "signature": SigningKey().sign(4, round_no, 5, weights_hash(zeros))}
    with pytest.raises(WireError, match="not signed"):
        post(f.devices[4].report_url, "/update", bad, zeros.numpy())
    with pytest.raises(WireError, match="not open"):
        post(f.devices[4].report_url, "/update", {**bad, "round": 500}, zeros.numpy())
    with pytest.raises(WireError, match="key"):
        post(f.server.endpoint.url, "/fog_hello", {"fog": "B", "url": "http://elsewhere", "node_key": SigningKey().public_hex()}, signer=("B", SigningKey()))
    assert not f.fogs["B"].pending  # nothing a stranger sent is held
    f.round(0)
    assert f.server.wait(20)
    assert all(r["included"] for r in f.server.records)


def test_an_aggregating_fog_node_cannot_inflate_its_weight(federation, monkeypatch):
    f = federation(rounds=1, defence="fog", forward="aggregate")
    f.register()
    real_post = fog_module.post

    def inflate(url, path, header, payload=None, **kw):
        if path == "/fog_batch" and header.get("fog") == "B":
            header = {**header, "weight": header["weight"] * 1000}
        return real_post(url, path, header, payload, **kw)

    monkeypatch.setattr(fog_module, "post", inflate)
    f.round(0)
    assert f.server.wait(20)
    check = f.server.fog_checks["B"]
    assert not check["passed"] and check["left_out"] and "declared weight" in check["problems"][0]


def test_secure_aggregation_skips_a_round_with_a_silent_node_and_carries_on(federation):
    f = federation(rounds=2, forward="aggregate", secure=True)
    f.register()
    before = f.server.w.clone()
    f.round(0, skip=(7, 8, 9))  # fog node C's devices are all gone this round
    f.wait_round(1)
    assert "cannot cancel" in f.server.timeline[0]["secure_sum"] and torch.equal(f.server.w, before)
    f.round(1)
    assert f.server.wait(20) and f.server.timeline[1]["secure_sum"] == "used"
    assert not torch.equal(f.server.w, before) and bool(torch.isfinite(f.server.w).all())


def test_many_devices_waiting_for_a_round_do_not_queue(monkeypatch):
    """Devices waiting at a fog node for the next round all get an answer within one wait, not one after another."""
    from bcfl_ids.distributed import server as server_module
    import threading

    monkeypatch.setattr(server_module, "POLL_SECONDS", 0.5)
    monkeypatch.setattr(fog_module, "ROUND_WAIT_SECONDS", 1.5)
    fed = Federation(rounds=2)
    try:
        fed.register()
        url = fed.fogs["A"].endpoint.url
        after = fed.devices[1].next_round(0)[0]  # round 1 is open and stays open: nobody sends an update
        took = []

        def ask():
            started = time.monotonic()
            header, _ = post(url, "/round", {"after": after, "device": 1})
            took.append((time.monotonic() - started, header))

        threads = [threading.Thread(target=ask) for _ in range(30)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        assert len(took) == 30
        assert all(h.get("wait") for _, h in took)
        assert max(s for s, _ in took) < 4.0  # one after another, the last would wait 30 x 0.5 s
    finally:
        fed.close()


def test_a_device_gone_for_two_rounds_no_longer_holds_up_the_round_and_can_still_come_back(federation):
    """The first round without a device waits for its fog node's deadline; the next waits a short grace; after
    that the round closes as soon as everyone else is in. A device that comes back late is refused once, and
    from then on its fog node waits the grace for it again."""
    f = federation(rounds=6)
    f.register()
    for after in range(4):
        f.round(after, skip=(9,))
        f.wait_round(after + 1)
    seconds = [t["seconds"] for t in f.server.timeline]
    assert [t["absent"] for t in f.server.timeline] == [[9]] * 4
    assert seconds[0] > TIMEOUT / 2  # the fog node's deadline: nobody knows yet that it is gone
    assert max(seconds[2:4]) < seconds[0] - 1.0  # presumed gone: no deadline, no grace
    announced = {d.id: d.next_round(4) for d in f.devices.values()}
    for d in f.devices.values():  # device 9 last: everyone else is in before it, so its round has closed
        round_no, w = announced[d.id]
        if d.id == 9:
            with pytest.raises(WireError, match="not open"):
                d.send(round_no, d.train(round_no, w))
        else:
            d.send(round_no, d.train(round_no, w))
    f.wait_round(5)
    assert 9 in f.fogs["C"].tried_late  # it tried, so its fog node will wait the short grace for it again
    announced = {d.id: d.next_round(5) for d in f.devices.values()}
    for d in sorted(f.devices.values(), key=lambda d: d.id != 9):  # device 9 first, so the test does not race the grace
        d.send(announced[d.id][0], d.train(*announced[d.id]))
    assert f.server.wait(20) and f.server.error is None
    assert [t["absent"] for t in f.server.timeline][4:] == [[9], []]
    assert [r for r in f.server.records if r["client"] == 9][-1]["included"]
