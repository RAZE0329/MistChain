"""Start a federation of separate processes, or one role of it.

On this computer, every role in its own process:

    python -m bcfl_ids.distributed.run local --rounds 3                         # 9 devices, fog nodes A, B, C
    python -m bcfl_ids.distributed.run local --defence proposed                 # no fog tier, for comparison
    python -m bcfl_ids.distributed.run local --attack sign_flip --attacker-ids 4 8
    python -m bcfl_ids.distributed.run local --per-device 100 --fogs 10 --forward aggregate --attack-share 0.1 --attack sign_flip
    python -m bcfl_ids.distributed.run local --defence fog_cross --attack sign_flip --attacker-ids 4 5 6   # crowded fog node B
    python -m bcfl_ids.distributed.run local --defence fog_cross --attack lie --attacker-ids 1 2           # crafted, over the network
    python -m bcfl_ids.distributed.run local --defence fog_cross --bad-fogs B --fog-attack pass_all --store /tmp/store
    python -m bcfl_ids.distributed.run local --defence fog_cross --tls --forward aggregate --secure-agg  # encrypted, masked

`--per-device K` splits each of the nine real devices' traffic into K virtual devices (9K in all),
spread over `--fogs` fog nodes. Every virtual device trains on its own share of real N-BaIoT records.

One role per computer, for a real network (start the server first, then fog nodes, then devices).
Make the certificates once, copy the folder to every computer, and use https addresses:

    python -m bcfl_ids.distributed.run certs --dir certs --hosts SERVER FOG_A FOG_B FOG_C
    python -m bcfl_ids.distributed.run server --host 0.0.0.0 --port 9100 --rounds 3 --certs certs --me SERVER
    python -m bcfl_ids.distributed.run fog --name A --host 0.0.0.0 --port 9101 --server https://SERVER:9100 --certs certs --me FOG_A
    python -m bcfl_ids.distributed.run device --device 1 --server https://SERVER:9100 --report https://FOG_A:9101 --certs certs

While a run is going, the server's /metrics route gives its live per-round timeline (see
`python -m bcfl_ids.distributed.watch`).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import random
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .. import attacks as atk
from ..config import DEFENCES, FOG_GROUPS, SimConfig
from ..simulator import choose_attackers
from .collude import Colluders
from .device import DEVICE_ATTACKS, Device, run_device, run_devices
from . import wire
from .fog import FOG_ATTACKS, FogNode
from .security import SigningKey, certificate_files, load_or_make_key, make_certificates
from .server import FORWARD_MODES, ROUND_TIMEOUT, SPOT_CHECKS, AggregationServer
from .topology import Topology, classic, data_label, load_device, scaled


GRACE_SECONDS = 5.0


def make_store(store_dir: str | None, ipfs_api: str | None):
    if not store_dir:
        return None
    from ..storage import IpfsClient, UpdateStore

    return UpdateStore(Path(store_dir), IpfsClient(ipfs_api) if ipfs_api else None)


def setup_tls(certs: dict | None, serve: bool = True) -> None:
    """In a process: trust only the federation's authority, and serve with its certificate."""
    if certs:
        wire.use_tls(certs["ca"], certs["cert"] if serve else None, certs["key"] if serve else None)


def certificate_paths(folder: str | None, me: str | None) -> dict | None:
    if not folder:
        return None
    try:
        return certificate_files(folder, me)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from None


def make_ledger(chain_rpc: str | None):
    if not chain_rpc:
        return None
    from ..chain import ChainLedger

    return ChainLedger(chain_rpc)


def pick_attackers(cfg: SimConfig, topology: Topology, share: float | None, crowd: int | None = None) -> list[int]:
    """The classic federation picks attackers as the simulator does; a scaled one picks a share.

    With `crowd`, the share is picked only among the devices of the first `crowd` fog nodes, so those
    nodes are crowded with attackers instead of each getting a few.
    """
    if cfg.attack == "none":
        return []
    if cfg.attacker_ids:
        return sorted(cfg.attacker_ids)
    if share is not None:
        k = round(share * len(topology.devices))
        pool = topology.devices
        if crowd:
            crowded = sorted(topology.fogs)[:crowd]
            pool = [d for d in topology.devices if topology.fog_of[d] in crowded]
            if k > len(pool):
                raise ValueError(f"{k} attackers do not fit on {crowd} fog nodes of {len(pool)} devices")
        return sorted(random.Random(10_000 + cfg.seed).sample(pool, k))
    return choose_attackers(cfg)


# Process entry points (top level, so they can be started with "spawn" on every platform) ----------

def _wait_stop(stop) -> None:
    """Wait for the launcher's stop flag. A plain shared byte, polled, not an Event: a process killed
    while waiting on an Event leaves it unable to be set, and the launcher would hang on stop.set()."""
    while not stop.value:
        time.sleep(0.2)


def _server_main(cfg: dict, topology: dict, forward: str, store: tuple, chain_rpc: str | None, out: mp.Queue, timeout: float, port: int, data: str, stop, spot_checks: int = SPOT_CHECKS, certs: dict | None = None, secure_agg: bool = False,
                 round_timeout: float = ROUND_TIMEOUT, device_keys: dict | None = None, node_keys: dict | None = None) -> None:
    torch.set_num_threads(1)
    setup_tls(certs)
    server = AggregationServer(SimConfig(**cfg), Topology.from_dict(topology), make_ledger(chain_rpc), make_store(*store), port=port, forward=forward, data=data,
                               spot_checks=spot_checks, secure_agg=secure_agg, round_timeout=round_timeout, device_keys=device_keys, node_keys=node_keys).start()
    out.put(("url", "server", server.endpoint.url))
    finished = server.wait(timeout)
    result = server.result()
    if not finished:
        result["error"] = result["error"] or f"timed out after {timeout:.0f} s"
    out.put(("result", "server", result))
    _wait_stop(stop)  # stays up while fog nodes keep detecting, so /metrics can still be read
    server.close()


def _fog_main(groups: dict[str, list[int]], server_url: str, cos_min: float, ratio_max: float, forward: str, store: tuple, out: mp.Queue, stop, misbehave: dict[str, str] | None = None, certs: dict | None = None,
              node_keys: dict[str, str] | None = None, round_timeout: float = ROUND_TIMEOUT) -> None:
    """One or more fog nodes. Each keeps its own address, state and threads; sharing a process
    only saves memory (every Python process that loads PyTorch takes a few hundred MB)."""
    torch.set_num_threads(1)
    setup_tls(certs)
    misbehave = misbehave or {}
    node_keys = node_keys or {}
    nodes = [FogNode(name, devices, server_url, cos_min, ratio_max, make_store(*store), forward=forward, misbehave=misbehave.get(name),
                     node_key=SigningKey.from_private_hex(node_keys[name]) if name in node_keys else None, round_timeout=round_timeout).start()
             for name, devices in groups.items()]
    for node in nodes:
        out.put(("url", node.name, node.endpoint.url))
    _wait_stop(stop)
    for node in nodes:
        node.close()


def _worker_main(worker: int, devices: list[int], topology: dict, data_path: str | None, max_rows: int | None, server_url: str, report: dict, cfg: dict, out: mp.Queue, stream_rate: float, linger: float, colluders_url: str | None = None, certs: dict | None = None, keys: dict | None = None) -> None:
    torch.set_num_threads(1)
    setup_tls(certs, serve=False)
    try:
        topo = Topology.from_dict(topology)
        config = SimConfig(**cfg)
        keys = keys or {}
        hosted = [Device(load_device(d, topo.source[d], data_path, max_rows, config.seed), server_url, report[d], config, colluders_url,
                         SigningKey.from_private_hex(keys[d]) if d in keys else None) for d in devices]
        out.put(("worker", worker, {"rounds": run_devices(hosted, stream_rate, linger)}))
    except Exception as exc:
        out.put(("worker", worker, {"error": f"{type(exc).__name__}: {exc}"}))


def _fog_status(urls: dict[str, str]) -> dict[str, dict]:
    from .wire import WireError, post

    found = {}
    for name, url in urls.items():
        try:
            found[name] = post(url, "/status", {}, timeout=5, wait_for=0)[0]["traffic"]
        except WireError:
            pass
    return found


def _wait_for(out: mp.Queue, kind: str, name, deadline: float, seen: dict, watch: list | None = None):
    """The next message of this kind from this sender. Fails early if a watched process has died."""
    while (kind, name) not in seen:
        if time.monotonic() > deadline:
            raise TimeoutError(f"no {kind} from {name}")
        try:
            item = out.get(timeout=1.0)
        except queue.Empty:
            for p in watch or []:
                if p.exitcode not in (None, 0):
                    how = f"was killed by signal {-p.exitcode}" if p.exitcode < 0 else f"stopped with exit code {p.exitcode}"
                    raise RuntimeError(f"process {p.name} {how}") from None
            continue
        seen[(item[0], item[1])] = item[2]
    return seen.pop((kind, name))


def run_federation(
    cfg: SimConfig,
    data_path: str | None = None,
    store_dir: str | None = None,
    ipfs_api: str | None = None,
    chain_rpc: str | None = None,
    timeout: float = 600.0,
    topology: Topology | None = None,
    forward: str = "updates",
    workers: int | None = None,
    max_rows: int | None = None,
    attack_share: float | None = None,
    server_port: int = 0,
    stream_rate: float = 0.0,
    linger: float = 0.0,
    fog_processes: int | None = None,
    crowd: int | None = None,
    bad_fogs: list[str] | None = None,
    fog_attack: str = "pass_all",
    spot_checks: int = SPOT_CHECKS,
    tls: bool = False,
    secure_agg: bool = False,
    round_timeout: float = ROUND_TIMEOUT,
) -> dict:
    """Run one federation: a server process, fog node processes and device worker processes.

    Fog nodes are spread over `fog_processes` processes (default: one per CPU), each node with its own
    address. Devices are spread over `workers` processes the same way.

    With no topology, the nine real devices run one per process, behind fog nodes A, B and C if the
    defence has a fog tier. With the same seed that run equals the simulator's, except under a crafted
    attack: here the attackers see only their own honest updates, not everyone's (see collude.py).

    `bad_fogs` names fog nodes that misbehave as `fog_attack` says (see fog.FOG_ATTACKS), to test the
    server's checks on fog nodes, which need the cross-node check ("fog_cross") and an update store.

    `tls` encrypts every link with certificates from a certificate authority made for this run.
    `secure_agg` (with forward="aggregate") has fog nodes mask their combined updates.

    Every device and fog node gets its key here, ahead of the run, and the server is told the public
    halves, so nobody can register as a device or speak for a fog node with a key of their own.
    """
    if cfg.attack not in DEVICE_ATTACKS and cfg.attack not in atk.CRAFTED_ATTACKS:
        raise ValueError(f"{cfg.attack} cannot run over the network")
    topology = topology or classic(cfg.defence)
    for name in bad_fogs or []:
        if name not in topology.fogs:
            raise ValueError(f"{name} is not a fog node of this federation")
    attackers = pick_attackers(cfg, topology, attack_share, crowd)
    cfg = SimConfig(**{**cfg.to_dict(), "attacker_ids": attackers, "n_attackers": len(attackers)})
    colluders = Colluders(cfg, len(topology.devices)).start() if attackers and cfg.attack in atk.CRAFTED_ATTACKS else None
    workers = workers or min(len(topology.devices), os.cpu_count() or 1)
    store = (store_dir, ipfs_api)
    certs = None
    if tls:
        made = make_certificates(tempfile.mkdtemp(prefix="bcfl-certs-"), ["127.0.0.1"])
        certs = {"ca": made["ca"], **made["hosts"]["127.0.0.1"]}  # one computer, one certificate
    device_keys = {d: SigningKey() for d in topology.devices}  # provisioned: the server knows the public halves
    node_keys = {f: SigningKey() for f in topology.fogs}
    tls_before = wire.tls_state()
    setup_tls(certs, serve=False)  # this process asks the fog nodes for their final counters

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    stop = ctx.RawValue("b", 0)
    started = time.monotonic()
    deadline = started + timeout
    seen: dict = {}
    processes = [ctx.Process(target=_server_main, args=(cfg.to_dict(), topology.to_dict(), forward, store, chain_rpc, out, timeout, server_port, data_label(data_path), stop, spot_checks, certs, secure_agg,
                                                       round_timeout, {d: k.public_hex() for d, k in device_keys.items()}, {f: k.public_hex() for f, k in node_keys.items()}), daemon=True, name="server")]
    processes[0].start()
    try:
        server_url = _wait_for(out, "url", "server", deadline, seen, processes)
        fog_urls = {}
        names = sorted(topology.fogs)
        hosts = min(len(names), fog_processes or os.cpu_count() or 1)
        for i in range(hosts):
            groups = {name: topology.fogs[name] for name in names[i::hosts]}
            misbehave = {name: fog_attack for name in bad_fogs or [] if name in groups}
            p = ctx.Process(target=_fog_main, args=(groups, server_url, cfg.cos_min, cfg.ratio_max, forward, store, out, stop, misbehave, certs,
                                                         {name: node_keys[name].private_hex() for name in groups}, round_timeout), daemon=True, name=f"fog-host-{i}")
            p.start()
            processes.append(p)
        for name in names:
            fog_urls[name] = _wait_for(out, "url", name, deadline, seen, processes)
        report = {d: fog_urls[f] if f is not None else server_url for d, f in topology.fog_of.items()}
        shares = [topology.devices[i::workers] for i in range(workers)]
        for i, devices in enumerate(shares):
            p = ctx.Process(target=_worker_main, args=(i, devices, topology.to_dict(), data_path, max_rows, server_url, report, cfg.to_dict(), out, stream_rate, linger, colluders and colluders.endpoint.url, certs,
                                                            {d: device_keys[d].private_hex() for d in devices}), daemon=True, name=f"devices-{i}")
            p.start()
            processes.append(p)
        # Only the server's death ends the run: devices and fog nodes that die are missed by the deadlines.
        result = _wait_for(out, "result", "server", deadline + 5, seen, processes[:1])
        workers = [p for p in processes if p.name.startswith("devices-")]
        result["workers"] = {}
        for i in range(len(shares)):
            try:
                result["workers"][i] = _wait_for(out, "worker", i, time.monotonic() + 15 + linger, seen, [workers[i]])
            except (TimeoutError, RuntimeError) as exc:
                result["workers"][i] = {"error": f"device worker {i} did not finish: {exc}"}
        result["fog_final"] = _fog_status(fog_urls)  # counters after the last live traffic
        if linger:
            time.sleep(GRACE_SECONDS)  # a dashboard polling /metrics catches the final counters
    finally:
        stop.value = 1
        for p in processes:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        if colluders:
            colluders.close()
        wire.restore_tls(tls_before)
        if certs:
            shutil.rmtree(Path(certs["ca"]).parent, ignore_errors=True)
    result["worker_errors"] = [w["error"] for w in result["workers"].values() if "error" in w]
    result["weights"] = torch.from_numpy(result["weights"])
    result["attacker_ids"] = attackers
    result["bad_fogs"] = {name: fog_attack for name in bad_fogs or []}
    result["processes"] = len(processes)
    result["tls"] = tls
    result["data"] = data_label(data_path)
    result["wall_seconds"] = time.monotonic() - started
    return result


def _config(args) -> SimConfig:
    ids = list(args.attacker_ids or [])
    return SimConfig(attack=args.attack, n_attackers=len(ids) or args.attackers, defence=args.defence, rounds=args.rounds, seed=args.seed, batch_size=args.batch_size, attacker_ids=ids)


def evaluate(result: dict, data_path: str | None) -> dict:
    """Accuracy of the final model on the real devices' held-out traffic."""
    from ..config import DEVICE_IDS
    from ..metrics import summarise
    from ..model import Detector, load_flat
    from ..scaler import aggregate_robust, client_stats
    from ..simulator import evaluate_cube

    clients = [load_device(d, None, data_path) for d in DEVICE_IDS]
    model = Detector()
    load_flat(model, result["weights"])
    scale = aggregate_robust([client_stats(np.asarray(c.x_train)) for c in clients], 3)  # evaluation only, honest statistics
    return summarise(evaluate_cube(model, clients, scale))


def _summary(result: dict, data_path: str | None) -> None:
    print(f"{len(result['topology']['devices'])} devices, {len(set(v for v in result['topology']['fog_of'].values() if v))} fog nodes, "
          f"{len(result['attacker_ids'])} attackers, forwarding {result['forward']}, data: {result['data']}")
    print(f"{result['processes']} processes, {result['wall_seconds']:.1f} s")
    for t in result["timeline"]:
        fog_in = sum(f["bytes_in"] for f in t["fog"].values())
        print(f"round {t['round']}: {t['accepted']} of {t['devices']} updates used, {t['rejected']} rejected, {t['seconds']:.2f} s, "
              f"server in {t['server']['bytes_in'] / 1e6:.2f} MB, fog in {fog_in / 1e6:.2f} MB")
    malicious = set(result["attacker_ids"])
    last = result["records"][-len(result["topology"]["devices"]):]
    if malicious:
        caught = sum(1 for r in last if r["client"] in malicious and not r["included"])
        wrong = sum(1 for r in last if r["client"] not in malicious and not r["gate_passed"])
        print(f"last round: {caught} of {len(malicious)} attackers kept out, {wrong} honest devices rejected")
    if result.get("fog_reputation"):
        checks = result["timeline"][-1].get("fog_checks", {}) if result["timeline"] else {}
        for name, rep in sorted(result["fog_reputation"].items()):
            c = checks.get(name, {})
            notes = [k for k in ("crowded", "left_out") if c.get(k)] + (["failed the server's re-check"] if c and not c.get("passed") else [])
            print(f"fog {name}: reputation {rep}{', ' + ', '.join(notes) if notes else ''}")
    for name, f in sorted((result.get("fog_final") or result["traffic"]["fog"]).items()):
        d = f.get("detect", {})
        if d.get("flows"):
            right = f", {d['correct'] / d['labelled']:.1%} right (attack vs benign)" if d.get("labelled") else ""
            print(f"fog {name}: classified {d['flows']} live records, {d['alerts']} alerts{right}, {1000 * d['infer_seconds'] / d['flows']:.3f} ms per record")
    m = evaluate(result, data_path)
    print(f"macro F1 {m['macro_f1']:.3f}, attack recall {m['attack_recall']:.4f}, benign recall {m['benign_recall']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="role", required=True)

    def run_options(p):
        p.add_argument("--rounds", type=int, default=3)
        p.add_argument("--defence", default="fog", choices=sorted(DEFENCES))
        p.add_argument("--attack", default="none", choices=sorted(DEVICE_ATTACKS | atk.CRAFTED_ATTACKS))
        p.add_argument("--attackers", type=int, default=0, help="how many attackers, chosen from the seed")
        p.add_argument("--attacker-ids", type=int, nargs="*", help="which devices attack")
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--batch-size", type=int, default=256)
        p.add_argument("--store", help="folder for the update store")
        p.add_argument("--ipfs", help="IPFS API address, such as http://127.0.0.1:5901")
        p.add_argument("--data", help="a .npz laid out like artifacts/demo/demo_data.npz, or data/processed")

    local = sub.add_parser("local", help="every role on this computer")
    run_options(local)
    local.add_argument("--per-device", type=int, default=0, help="virtual devices per real device (0: the nine real devices)")
    local.add_argument("--fogs", type=int, default=None, help="fog nodes for a scaled run (0: none)")
    local.add_argument("--forward", default="updates", choices=FORWARD_MODES)
    local.add_argument("--attack-share", type=float, help="share of devices that attack, in a scaled run")
    local.add_argument("--crowd", type=int, help="put every attacker on the first N fog nodes, in a scaled run")
    local.add_argument("--bad-fogs", nargs="*", help="fog nodes that misbehave (to test the server's checks on them)")
    local.add_argument("--fog-attack", default="pass_all", choices=FOG_ATTACKS, help="how the bad fog nodes misbehave")
    local.add_argument("--spot-checks", type=int, default=SPOT_CHECKS, help="held-back updates per fog node per round the server re-checks")
    local.add_argument("--tls", action="store_true", help="encrypt every link (certificates made for this run)")
    local.add_argument("--secure-agg", action="store_true", help="fog nodes mask their combined updates (needs --forward aggregate)")
    local.add_argument("--round-timeout", type=float, default=ROUND_TIMEOUT, help="seconds before a round goes on without devices or fog nodes that have not reported")
    local.add_argument("--max-rows", type=int, help="training rows per device, at most")
    local.add_argument("--workers", type=int, help="device worker processes (default: one per CPU)")
    local.add_argument("--fog-processes", type=int, help="processes the fog nodes are spread over (default: one per CPU)")
    local.add_argument("--port", type=int, default=0, help="server port, so /metrics can be watched")
    local.add_argument("--stream", type=float, default=0.0, help="live traffic records per second per device, classified at its fog node")
    local.add_argument("--linger", type=float, default=0.0, help="seconds to keep streaming after training, with the final model")
    local.add_argument("--chain", help="RPC address of a chain to record on, such as http://127.0.0.1:8545")
    local.add_argument("--timeout", type=float, default=3600)
    local.add_argument("--json", help="write the result here")

    certs = sub.add_parser("certs", help="make the federation's certificate authority and certificate")
    certs.add_argument("--dir", required=True)
    certs.add_argument("--hosts", nargs="+", required=True, help="every computer's address or host name")
    certs.add_argument("--days", type=int, default=30)

    server = sub.add_parser("server", help="the aggregation server")
    run_options(server)
    server.add_argument("--forward", default="updates", choices=FORWARD_MODES)
    server.add_argument("--secure-agg", action="store_true")
    server.add_argument("--certs", help="folder made by `run certs`")
    server.add_argument("--me", help="this computer's name in `run certs --hosts` (its certificate)")
    server.add_argument("--round-timeout", type=float, default=ROUND_TIMEOUT)
    server.add_argument("--device-keys", help="JSON file: device -> public key; without it, a device's first key is kept")
    server.add_argument("--node-keys", help="JSON file: fog node -> public key; without it, a node's first key is kept")
    server.add_argument("--chain")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=9100)

    fog = sub.add_parser("fog", help="one fog node of the classic federation")
    fog.add_argument("--name", required=True, choices=sorted(FOG_GROUPS))
    fog.add_argument("--server", required=True)
    fog.add_argument("--host", default="127.0.0.1")
    fog.add_argument("--port", type=int, default=9101)
    fog.add_argument("--forward", default="updates", choices=FORWARD_MODES)
    fog.add_argument("--cos-min", type=float, default=SimConfig.cos_min)
    fog.add_argument("--ratio-max", type=float, default=SimConfig.ratio_max)
    fog.add_argument("--store")
    fog.add_argument("--ipfs")
    fog.add_argument("--certs", help="folder made by `run certs`")
    fog.add_argument("--me", help="this computer's name in `run certs --hosts` (its certificate)")
    fog.add_argument("--key-file", help="the node's private key (made if missing); give its public key to the server")
    fog.add_argument("--round-timeout", type=float, default=ROUND_TIMEOUT)

    device = sub.add_parser("device", help="one device of the classic federation")
    run_options(device)
    device.add_argument("--device", type=int, required=True)
    device.add_argument("--server", required=True)
    device.add_argument("--report", help="its fog node's address; the server's if it has none")
    device.add_argument("--certs", help="folder made by `run certs`")
    device.add_argument("--key-file", help="the device's private key (made if missing); give its public key to the server")

    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.role == "local":
        cfg = _config(args)
        topology = None
        if args.per_device:
            n_fog = args.fogs if args.fogs is not None else max(1, args.per_device * 9 // 50)
            topology = scaled(args.per_device, n_fog)
        result = run_federation(cfg, args.data, args.store, args.ipfs, args.chain, args.timeout, topology, args.forward, args.workers, args.max_rows, args.attack_share, args.port, args.stream, args.linger, args.fog_processes, args.crowd, args.bad_fogs, args.fog_attack, args.spot_checks, args.tls, args.secure_agg, args.round_timeout)
        if result["error"]:
            raise SystemExit(f"run failed: {result['error']}")
        _summary(result, args.data)
        if args.json:
            Path(args.json).write_text(json.dumps({k: v for k, v in result.items() if k != "weights"}, indent=1, default=str))
    elif args.role == "certs":
        made = make_certificates(args.dir, args.hosts, args.days)
        print(f"made {made['ca']} and a certificate for each of {', '.join(args.hosts)}.")
        print("Give ca.pem to every computer, and each computer only its own <host>.pem and <host>.key.")
    elif args.role == "server":
        cfg = _config(args)
        cfg.attacker_ids = []
        setup_tls(certificate_paths(args.certs, args.me or args.host))
        device_keys = json.loads(Path(args.device_keys).read_text()) if args.device_keys else None
        node_keys = json.loads(Path(args.node_keys).read_text()) if args.node_keys else None
        srv = AggregationServer(cfg, classic(cfg.defence), make_ledger(args.chain), make_store(args.store, args.ipfs), args.host, args.port, args.forward,
                                secure_agg=args.secure_agg, round_timeout=args.round_timeout, device_keys=device_keys, node_keys=node_keys).start()
        print(f"server listening on {srv.endpoint.url}", flush=True)
        srv.wait(timeout=24 * 3600)
        print(json.dumps({"models": srv.result()["models"], "error": srv.error}, indent=1))
    elif args.role == "fog":
        setup_tls(certificate_paths(args.certs, args.me or args.host))
        node = FogNode(args.name, list(FOG_GROUPS[args.name]), args.server, args.cos_min, args.ratio_max, make_store(args.store, args.ipfs), args.host, args.port, args.forward,
                       node_key=load_or_make_key(args.key_file) if args.key_file else None, round_timeout=args.round_timeout).start()
        print(f"fog node {args.name}'s public key: {node.node_key.public_hex()}", flush=True)
        print(f"fog node {args.name} listening on {node.endpoint.url}, serving devices {node.devices}", flush=True)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            node.close()
    else:
        cfg = _config(args)
        setup_tls(certificate_paths(args.certs, None), serve=False)
        key = load_or_make_key(args.key_file) if args.key_file else None
        rounds = run_device(args.device, load_device(args.device, None, args.data), args.server, args.report or args.server, cfg, key)
        print(f"device {args.device}: trained {rounds} rounds")


if __name__ == "__main__":
    main()
