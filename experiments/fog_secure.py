"""What signing, encryption and secure aggregation cost, measured on real runs.

Every device signs every update in every run (it cannot be switched off), so its cost is timed
directly: signing at the device, checking at the fog node and the server. TLS and secure aggregation
are switched on and off over the same federations:

- plain: HTTP, fog nodes send their combined updates in the clear (aggregate mode)
- tls: every link encrypted
- tls_secure: encrypted, and fog nodes mask their combined updates, so the server sees only the sum

for the nine real devices and for virtual devices built from real records behind nine fog nodes.
Also records how far the secure-aggregation model is from the plain one, and what a fog node that
changes updates is caught as.

    python -m experiments.fog_secure
    python -m experiments.fog_secure --per-device 50 100 --rounds 5

Results go to artifacts/results/fog_secure.json.
"""
from __future__ import annotations

import argparse
import platform
import tempfile
import time

import numpy as np

from bcfl_ids.config import SimConfig
from bcfl_ids.distributed.run import evaluate, run_federation
from bcfl_ids.distributed.security import MaskingKey, SigningKey, mask, verify
from bcfl_ids.distributed.topology import data_label, scaled
from bcfl_ids.model import initial_weights
from bcfl_ids.simulator import weights_hash

from .common import save_json

SETUPS = {"plain": (False, False), "tls": (True, False), "tls_secure": (True, True)}


def micro(repeats: int = 200) -> dict:
    """Per-update cost of signing and checking, and per-round cost of masking for one fog node."""
    update = initial_weights(1) * 0.01
    key = SigningKey()
    started = time.perf_counter()
    for i in range(repeats):
        digest = weights_hash(update)
    hash_ms = 1000 * (time.perf_counter() - started) / repeats
    signature = key.sign(1, 1, 100, digest)
    started = time.perf_counter()
    for i in range(repeats):
        key.sign(1, i, 100, digest)
    sign_ms = 1000 * (time.perf_counter() - started) / repeats
    started = time.perf_counter()
    for _ in range(repeats):
        verify(key.public_hex(), signature, 1, 1, 100, digest)
    verify_ms = 1000 * (time.perf_counter() - started) / repeats
    masks = {}
    for nodes in (3, 9, 36):
        keys = {f"F{i:03d}": MaskingKey() for i in range(nodes)}
        public = {n: k.public_hex() for n, k in keys.items()}
        started = time.perf_counter()
        for r in range(5):
            mask(update.numpy().astype(np.float64), "F000", keys["F000"], public, r)
        masks[nodes] = 1000 * (time.perf_counter() - started) / 5
    return {"update_floats": update.numel(), "hash_ms": hash_ms, "sign_ms": sign_ms, "verify_ms": verify_ms,
            "signature_bytes": len(bytes.fromhex(signature)), "mask_ms_per_fog_round_by_nodes": masks}


def one(cfg: SimConfig, data: str | None, topology, tls: bool, secure: bool) -> dict:
    result = run_federation(cfg, data, timeout=3600, topology=topology, forward="aggregate", tls=tls, secure_agg=secure)
    if result["error"]:
        raise RuntimeError(result["error"])
    later = result["timeline"][1:] or result["timeline"]
    cpu = [t["server"]["cpu_seconds"] for t in result["timeline"]]
    fog_rows = [f for t in later for f in t["fog"].values()]
    return {
        "devices": len(result["topology"]["devices"]), "tls": tls, "secure_agg": secure,
        "round_seconds": float(np.mean([t["seconds"] for t in later])),
        "server_bytes_in_per_round": float(np.mean([t["server"]["bytes_in"] for t in later])),
        "server_bytes_out_per_round": float(np.mean([t["server"]["bytes_out"] for t in later])),
        "server_cpu_s_per_round": (cpu[-1] - cpu[0]) / max(1, len(cpu) - 1),
        "fog_bytes_in_per_round": float(np.mean([f["bytes_in"] for f in fog_rows])),
        "macro_f1": evaluate(result, data)["macro_f1"], "weights": result["weights"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-device", type=int, nargs="*", default=[1, 50])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--data")
    args = parser.parse_args()
    out = {"data": data_label(args.data), "rounds": args.rounds, "machine": platform.platform(), "micro": micro(), "runs": []}
    print(out["micro"], flush=True)
    for k in args.per_device:
        topology = scaled(k, 9) if k > 1 else None
        cfg = SimConfig(defence="fog_cross", attack="sign_flip", attacker_ids=[4, 5] if k == 1 else [], rounds=args.rounds)
        rows = {}
        for name, (tls, secure) in SETUPS.items():
            row = one(cfg, args.data, topology, tls, secure)
            rows[name] = row
            print(k, name, {key: round(v, 4) for key, v in row.items() if isinstance(v, float)}, flush=True)
        for name, row in rows.items():
            row["max_weight_gap_vs_plain"] = float((row.pop("weights") - rows["plain"]["weights"]).abs().max()) if name != "plain" else 0.0
        rows["plain"].pop("weights", None)
        out["runs"].extend({"setup": name, **row} for name, row in rows.items())
        save_json("fog_secure.json", out)

    # A fog node that changes updates on the way: caught by the signatures, and the devices keep their standing.
    with tempfile.TemporaryDirectory() as store:
        cfg = SimConfig(defence="fog_cross", attack="sign_flip", attacker_ids=[4, 5], rounds=args.rounds)
        r = run_federation(cfg, args.data, store_dir=store, timeout=1800, bad_fogs=["B"], fog_attack="flip")
    six = [x for x in r["records"] if x["client"] == 6]
    out["tampering_fog"] = {
        "rounds_caught": sum(bool(t["fog_checks"]["B"]["forged"]) for t in r["timeline"]), "rounds": len(r["timeline"]),
        "fog_reputation": r["fog_reputation"], "honest_device_6_rep_after": [x["rep_after"] for x in six],
        "honest_device_6_used": sum(x["included"] for x in six),
    }
    print(out["tampering_fog"], flush=True)
    save_json("fog_secure.json", out)


if __name__ == "__main__":
    main()
