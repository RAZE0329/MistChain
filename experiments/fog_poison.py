"""Poisoning through fog nodes, over the network: every attack, with attackers spread out or crowded
onto one node, under the fog nodes' own gate ("fog") and the cross-node check ("fog_cross").

Every run is a real federation of separate processes talking over HTTP. Crafted attacks run with the
attackers' own channel (bcfl_ids/distributed/collude.py), so the attackers see only their own honest
updates, not everyone's as in the simulator. Three parts:

- attacks: each attack with one attacker per node (1, 4, 7), two on node A (1, 2, 4) and three on
  node A (1, 2, 3); plus a run with no attack, for false alarms.
- bad_fogs: fog node B itself lies (passes everything, or reverses what it sends), with two attackers
  on it, under both forwarding modes. Shows how fast the server's checks catch it.
- scale: virtual devices from real records over nine fog nodes, 10% attacking, all of them crowded
  onto one node, with aggregating fog nodes. Shows the check at scale and what it costs.

    python -m experiments.fog_poison                      # everything
    python -m experiments.fog_poison --parts attacks --rounds 10

Results go to artifacts/results/fog_poison.json. The "data" field says which records were used.
"""
from __future__ import annotations

import argparse
import platform
import tempfile
import time

import numpy as np

from bcfl_ids.config import SimConfig
from bcfl_ids.distributed.run import evaluate, run_federation
from bcfl_ids.distributed.topology import data_label, scaled

from .common import save_json

ATTACKS = ("label_flip", "random_weights", "sign_flip", "scaling", "targeted_evasion", "scaler_poison", "lie", "minmax", "fang_trim", "adaptive_gate")
PLACEMENTS = {"one per node": [1, 4, 7], "two on node A": [1, 2, 4], "three on node A": [1, 2, 3]}
DEFENCES = ("fog", "fog_cross")
METRICS = ("macro_f1", "attack_recall", "benign_recall", "false_positive_rate", "target_family_evasion")


def detection(result: dict) -> dict:
    """Per device-round: how many attacker updates were kept out, and how many honest ones were turned away."""
    attackers = set(result["attacker_ids"])
    bad = [r for r in result["records"] if r["client"] in attackers]
    good = [r for r in result["records"] if r["client"] not in attackers]
    return {
        "attacker_rounds": len(bad),
        "attackers_rejected": sum(not r["gate_passed"] for r in bad) / len(bad) if bad else None,
        "attackers_used": sum(r["included"] for r in bad) / len(bad) if bad else None,
        "honest_rounds": len(good),
        "honest_rejected": sum(not r["gate_passed"] for r in good) / len(good),
        "honest_left_out": sum(not r["included"] for r in good) / len(good),
    }


def one_run(cfg: SimConfig, data: str | None, **kw) -> dict:
    with tempfile.TemporaryDirectory() as store:
        started = time.monotonic()
        result = run_federation(cfg, data, store_dir=store, timeout=1800, **kw)
    if result["error"]:
        raise RuntimeError(result["error"])
    metrics = evaluate(result, data)
    later = result["timeline"][1:] or result["timeline"]
    row = {
        **detection(result), **{m: metrics.get(m) for m in METRICS},
        "round_seconds": float(np.mean([t["seconds"] for t in later])),
        "server_bytes_in_per_round": float(np.mean([t["server"]["bytes_in"] for t in later])),
        "wall_seconds": round(time.monotonic() - started, 1),
    }
    if result.get("fog_reputation"):
        row["fog_reputation"] = result["fog_reputation"]
        row["fog_checks_failed"] = {f: sum(not t["fog_checks"][f]["passed"] for t in result["timeline"]) for f in result["fog_reputation"]}
        row["crowded_rounds"] = {f: sum(t["fog_checks"][f]["crowded"] for t in result["timeline"]) for f in result["fog_reputation"]}
        row["reference_bytes_per_fog_round"] = 2 * result["weights"].numel() * 4  # its median up, the median of medians down
    return row


def attacks_part(rounds: int, data: str | None, seed: int) -> list[dict]:
    rows = []
    jobs = [("none", "no attack", [])] + [(a, p, ids) for a in ATTACKS for p, ids in PLACEMENTS.items()]
    for attack, placement, ids in jobs:
        for defence in DEFENCES:
            cfg = SimConfig(attack=attack, n_attackers=len(ids), attacker_ids=ids, defence=defence, rounds=rounds, seed=seed)
            row = {"attack": attack, "placement": placement, "attackers": ids, "defence": defence, **one_run(cfg, data)}
            rows.append(row)
            print(attack, placement, defence, {k: row[k] if not isinstance(row[k], float) else round(row[k], 3) for k in ("attackers_used", "honest_rejected", "macro_f1")}, flush=True)
    return rows


def bad_fogs_part(rounds: int, data: str | None, seed: int) -> list[dict]:
    rows = []
    for misbehave in ("pass_all", "flip"):
        for forward in ("updates", "aggregate"):
            cfg = SimConfig(attack="sign_flip", n_attackers=2, attacker_ids=[4, 5], defence="fog_cross", rounds=rounds, seed=seed)
            row = {"bad_fog": "B", "misbehave": misbehave, "forward": forward, "attackers": [4, 5], **one_run(cfg, data, forward=forward, bad_fogs=["B"], fog_attack=misbehave)}
            rows.append(row)
            print("bad fog", misbehave, forward, row["fog_reputation"], row["fog_checks_failed"], round(row["attackers_used"], 3), flush=True)
    return rows


def scale_part(rounds: int, data: str | None, seed: int, per_device: int) -> list[dict]:
    rows = []
    topology = scaled(per_device, 9)
    for defence in DEFENCES:
        cfg = SimConfig(attack="sign_flip", defence=defence, rounds=rounds, seed=seed)
        row = {"devices": len(topology.devices), "fogs": 9, "attack": "sign_flip", "attack_share": 0.1, "crowded_on": 1, "forward": "aggregate", "defence": defence,
               **one_run(cfg, data, topology=topology, forward="aggregate", attack_share=0.1, crowd=1)}
        rows.append(row)
        print("scale", defence, {k: row[k] for k in ("attackers_used", "honest_rejected", "round_seconds")}, flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", nargs="*", default=["attacks", "bad_fogs", "scale"])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--per-device", type=int, default=50, help="virtual devices per real device in the scale part")
    parser.add_argument("--data", help="data/processed or a .npz (default: whichever is there)")
    args = parser.parse_args()
    out = {"data": data_label(args.data), "rounds": args.rounds, "seed": args.seed, "machine": platform.platform(), "placements": PLACEMENTS}
    parts = {"attacks": lambda: attacks_part(args.rounds, args.data, args.seed),
             "bad_fogs": lambda: bad_fogs_part(args.rounds, args.data, args.seed),
             "scale": lambda: scale_part(args.rounds, args.data, args.seed, args.per_device)}
    for name in args.parts:
        out[name] = parts[name]()
        save_json("fog_poison.json", out)


if __name__ == "__main__":
    main()
