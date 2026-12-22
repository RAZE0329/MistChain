"""Who is in the federation, where each device's traffic comes from, and which fog node serves it.

The classic federation is the nine N-BaIoT devices. A scaled federation splits each real device's
traffic into many virtual devices, each holding its own share of the real records, so the network,
the fog tier and the server carry real updates from hundreds or thousands of devices. Nothing is
generated: every row a virtual device trains on is a captured N-BaIoT record.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import DEFENCES, DEMO_DIR, DEVICE_IDS, FOG_OF, PROCESSED_DIR
from ..simulator import ClientData

SHARD_BASE = 100_000  # virtual device id = source device * SHARD_BASE + shard number


def virtual_id(source: int, shard: int) -> int:
    return source * SHARD_BASE + shard


@dataclass
class Topology:
    devices: list[int]
    fog_of: dict[int, str | None]  # None: the device reports straight to the server
    source: dict[int, tuple[int, int, int]] = field(default_factory=dict)  # device -> (real device, shard, shards)

    @property
    def fogs(self) -> dict[str, list[int]]:
        groups: dict[str, list[int]] = {}
        for d in self.devices:
            if self.fog_of[d] is not None:
                groups.setdefault(self.fog_of[d], []).append(d)
        return groups

    def to_dict(self) -> dict:
        return {"devices": self.devices, "fog_of": {str(k): v for k, v in self.fog_of.items()}, "source": {str(k): list(v) for k, v in self.source.items()}}

    @classmethod
    def from_dict(cls, d: dict) -> "Topology":
        return cls([int(x) for x in d["devices"]], {int(k): v for k, v in d["fog_of"].items()}, {int(k): tuple(v) for k, v in d["source"].items()})


def classic(defence: str, devices: list[int] | None = None) -> Topology:
    """The nine real devices, behind fog nodes A, B and C if the defence has a fog tier."""
    devices = sorted(devices or DEVICE_IDS)
    fog = DEFENCES[defence].fog
    return Topology(devices, {d: FOG_OF[d] if fog else None for d in devices}, {d: (d, 0, 1) for d in devices})


def scaled(per_source: int, n_fog: int, sources: list[int] | None = None) -> Topology:
    """`per_source` virtual devices from each real device, spread over `n_fog` fog nodes (0: none).

    Devices are interleaved by type before they are split among fog nodes, so each node serves a
    mix of cameras, doorbells and so on, as a neighbourhood gateway would.
    """
    sources = sorted(sources or DEVICE_IDS)
    order = [virtual_id(s, k) for k in range(per_source) for s in sources]
    fog_of: dict[int, str | None] = {}
    if n_fog:
        size = -(-len(order) // n_fog)
        for i, d in enumerate(order):
            fog_of[d] = f"F{i // size:03d}"
    else:
        fog_of = dict.fromkeys(order)
    return Topology(sorted(order), fog_of, {virtual_id(s, k): (s, k, per_source) for s in sources for k in range(per_source)})


def _shard(rows: int, shard: int, shards: int) -> np.ndarray:
    """Every `shards`-th row from `shard` on, so each share keeps the device's mix of traffic in time order.

    The converted files hold one class after another, so a contiguous slice would give a virtual
    device a single kind of traffic; striding gives each one a share of every class.
    """
    return np.arange(shard, rows, shards)


def load_device(device: int, source: tuple[int, int, int] | None = None, data_path: str | Path | None = None, max_rows: int | None = None, seed: int = 0) -> ClientData:
    """A device's records. `data_path` is a .npz laid out like the demo bundle, or the folder written
    by `python -m bcfl_ids.data` (the full dataset). Defaults: the full dataset if it has been
    converted, otherwise the demo bundle, which is a sample of the same real records."""
    real, shard, shards = source or (device, 0, 1)
    path = Path(data_path) if data_path else (PROCESSED_DIR if (PROCESSED_DIR / f"device_{real}" / "X_train.npy").exists() else DEMO_DIR / "demo_data.npz")
    if path.suffix == ".npz":
        data = np.load(path)
        x_tr, y_tr, x_te, y_te = (data[f"{k}_{real}"] for k in ("x_train", "y_train", "x_test", "y_test"))
    else:
        base = path / f"device_{real}"
        x_tr, y_tr = np.load(base / "X_train.npy", mmap_mode="r"), np.load(base / "y_train.npy", mmap_mode="r")
        x_te, y_te = np.load(base / "X_test.npy", mmap_mode="r"), np.load(base / "y_test.npy", mmap_mode="r")
    train = _shard(len(y_tr), shard, shards)
    test = _shard(len(y_te), shard, shards)
    if max_rows and len(train) > max_rows:
        train = np.sort(np.random.default_rng(seed + device).choice(train, size=max_rows, replace=False))
    return ClientData(device, np.asarray(x_tr[train], dtype=np.float32), np.asarray(y_tr[train]), np.asarray(x_te[test], dtype=np.float32), np.asarray(y_te[test]))


def data_label(data_path: str | Path | None) -> str:
    if data_path:
        return str(data_path)
    return "full N-BaIoT (data/processed)" if (PROCESSED_DIR / "device_1" / "X_train.npy").exists() else "demo sample of N-BaIoT (artifacts/demo)"
