"""How do the server and the fog tier cope as the federation grows? Measured, not modelled.

Every run is a real federation of separate processes on this computer: virtual devices built from
real N-BaIoT records, fog nodes, and the server, talking over HTTP. For each size it runs three
set-ups, with 10% of devices attacking (sign flip):
- central: no fog tier, every device reports to the server, which gates them all.
- fog_updates: fog nodes gate their devices and forward the updates that passed.
- fog_aggregate: fog nodes gate and send one combined update each (hierarchical aggregation).

Virtual devices share out the same real records, so the total training data stays the same as
devices are added (`records`); what grows is the number of devices, updates and messages.

The first round includes start-up, so per-round figures average the later rounds. Fits are least
squares on the measured points only; anything beyond the largest measured size is a forecast.

    python -m experiments.fog_scale                       # default sizes
    python -m experiments.fog_scale --per-device 1 5 20 50 100 200 --rounds 4

Results go to artifacts/results/fog_scale.json.
"""
from __future__ import annotations

import argparse
import os
import platform
import time

import numpy as np

from bcfl_ids.config import SimConfig
from bcfl_ids.distributed.run import run_federation
from bcfl_ids.distributed.topology import data_label, scaled

from .common import save_json

SETUPS = {"central": ("proposed", "updates", False), "fog_updates": ("fog", "updates", True), "fog_aggregate": ("fog", "aggregate", True)}
DEVICES_PER_FOG = 50


def measure(per_device: int, setup: str, rounds: int, data: str | None, max_rows: int | None, seed: int) -> dict:
    defence, forward, fog_tier = SETUPS[setup]
    n_fog = max(1, per_device * 9 // DEVICES_PER_FOG) if fog_tier else 0
    topology = scaled(per_device, n_fog)
    cfg = SimConfig(defence=defence, attack="sign_flip", rounds=rounds, seed=seed)
    result = run_federation(cfg, data, topology=topology, forward=forward, max_rows=max_rows, attack_share=0.1, timeout=6 * 3600)
    if result["error"]:
        raise RuntimeError(result["error"])
    later = result["timeline"][1:] or result["timeline"]
    devices = len(topology.devices)
    attackers = set(result["attacker_ids"])
    last = result["records"][-devices:]
    fog_rows = [f for t in later for f in t["fog"].values()]
    update_bytes = result["weights"].numel() * 4
    server_cpu = [b["server"]["cpu_seconds"] - a["server"]["cpu_seconds"] for a, b in zip(result["timeline"], result["timeline"][1:])]
    return {
        "setup": setup, "devices": devices, "fogs": n_fog, "fog_tier": fog_tier, "forward": forward,
        "attackers": len(attackers), "rounds": rounds,
        "round_seconds": float(np.mean([t["seconds"] for t in later])),
        "first_round_seconds": result["timeline"][0]["seconds"],
        "server_bytes_in_per_round": float(np.mean([t["server"]["bytes_in"] for t in later])),
        "server_bytes_out_per_round": float(np.mean([t["server"]["bytes_out"] for t in later])),
        "server_requests_per_round": float(np.mean([t["server"]["requests"] for t in later])),
        "server_cpu_s_per_round": float(np.mean(server_cpu)) if server_cpu else None,
        "server_peak_mb": result["timeline"][-1]["server"]["peak_memory_mb"],
        "fog_bytes_in_per_round": float(np.mean([f["bytes_in"] for f in fog_rows])) if fog_rows else None,
        "fog_gate_ms_per_round": float(np.mean([f["gate_ms"] for f in fog_rows])) if fog_rows else None,
        "gate_ms_per_fog": float(np.mean([f["gate_ms"] for f in fog_rows])) if fog_rows else None,
        "records": result["training_rows"],
        "fog_peak_mb": max((f["peak_memory_mb"] or 0) for f in fog_rows) if fog_rows else None,
        "attackers_kept_out": sum(1 for r in last if r["client"] in attackers and not r["included"]),
        "honest_rejected": sum(1 for r in last if r["client"] not in attackers and not r["gate_passed"]),
        "update_bytes": update_bytes,
        "wall_seconds": result["wall_seconds"],
        "processes": result["processes"],
    }


def fit(runs: list[dict], key: str) -> dict:
    """y = a + b * devices, on the measured points."""
    x = np.array([r["devices"] for r in runs], dtype=float)
    y = np.array([r[key] for r in runs], dtype=float)
    if len(x) < 2:
        return {}
    b, a = np.polyfit(x, y, 1)
    predicted = a + b * x
    ss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(((y - predicted) ** 2).sum()) / ss if ss else 1.0
    return {"intercept": float(a), "per_device": float(b), "r2": r2}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-device", type=int, nargs="+", default=[1, 5, 10, 20, 50, 100])
    parser.add_argument("--setups", nargs="+", default=list(SETUPS), choices=list(SETUPS))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--data")
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    out = {
        "what": "Measured load on the server and fog tier as the federation grows. Fits are on measured points only; beyond the largest measured size they are forecasts.",
        "data": data_label(args.data), "attack": "sign_flip, 10% of devices", "rounds": args.rounds, "devices_per_fog": DEVICES_PER_FOG,
        "machine": {"platform": platform.platform(), "cpus": os.cpu_count(), "python": platform.python_version()},
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "runs": [], "fits": {},
    }
    for k in args.per_device:
        for setup in args.setups:
            row = measure(k, setup, args.rounds, args.data, args.max_rows, args.seed)
            out["runs"].append(row)
            print(f"{row['devices']:6d} devices {setup:14s} fogs {row['fogs']:3d}: round {row['round_seconds']:.2f} s, "
                  f"server in {row['server_bytes_in_per_round'] / 1e6:8.2f} MB/round, out {row['server_bytes_out_per_round'] / 1e6:8.2f} MB/round, "
                  f"server cpu {row['server_cpu_s_per_round'] or 0:.2f} s/round, kept out {row['attackers_kept_out']}/{row['attackers']}", flush=True)
            out["fits"] = {
                setup: {key: fit([r for r in out["runs"] if r["setup"] == setup], key) for key in ("server_bytes_in_per_round", "server_bytes_out_per_round", "round_seconds", "server_cpu_s_per_round")}
                for setup in {r["setup"] for r in out["runs"]}
            }
            save_json("fog_scale.json", out)
    print("saved artifacts/results/fog_scale.json")


if __name__ == "__main__":
    main()
