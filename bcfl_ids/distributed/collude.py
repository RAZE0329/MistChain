"""The attackers' own back channel, for crafted attacks over the network (simulated, for testing).

Crafted attacks (lie, minmax, fang_trim, adaptive_gate) shape one poisoned update from honest ones. In
the simulator the attackers see every honest update of the round (white-box), which no real attacker
can. Here they see only what they have: each attacker trains honestly, sends its own update to this
endpoint, and gets back the update all attackers will send, crafted from their honest updates alone.
That is the partial-knowledge setting of Fang et al. (2020): weaker than the simulator's, and real.
"""
from __future__ import annotations

import threading

import numpy as np
import torch

from .. import attacks as atk
from ..config import SimConfig
from .wire import Endpoint, WireError

POLL_SECONDS = 20.0


class Colluders:
    def __init__(self, cfg: SimConfig, n_devices: int, host: str = "127.0.0.1", port: int = 0) -> None:
        if cfg.attack not in atk.CRAFTED_ATTACKS:
            raise ValueError(f"{cfg.attack} is not a crafted attack")
        self.cfg = cfg
        self.attackers = sorted(cfg.attacker_ids)
        self.n_devices = n_devices
        self.shared: dict[int, dict[int, tuple[torch.Tensor, torch.Tensor | None]]] = {}  # round -> attacker -> (honest, poison)
        self.crafted: dict[int, np.ndarray] = {}
        self._cv = threading.Condition()
        self.endpoint = Endpoint({"/share": self._share, "/crafted": self._crafted}, host, port)

    def _share(self, header: dict, payload: np.ndarray) -> tuple[dict, None]:
        device, round_no = int(header["device"]), int(header["round"])
        if device not in self.attackers:
            raise WireError(f"device {device} is not one of the attackers")
        vectors = torch.from_numpy(payload.astype(np.float32)).reshape(2 if header.get("poison") else 1, -1)
        with self._cv:
            box = self.shared.setdefault(round_no, {})
            box[device] = (vectors[0], vectors[1] if len(vectors) > 1 else None)
            if len(box) == len(self.attackers):
                self.crafted[round_no] = self._craft(round_no, box).numpy()
                del self.shared[round_no]
                self.crafted.pop(round_no - 2, None)
                self._cv.notify_all()
        return {"ok": True}, None

    def _craft(self, round_no: int, box: dict) -> torch.Tensor:
        honest = torch.stack([box[a][0] for a in self.attackers])
        poisons = [box[a][1] for a in self.attackers if box[a][1] is not None]
        poison = torch.stack(poisons).mean(0) if poisons else honest.mean(0)
        generator = torch.Generator().manual_seed(self.cfg.seed * 7919 + round_no)  # as in the simulator
        return atk.craft_update(self.cfg.attack, honest, len(self.attackers), self.n_devices, poison, self.cfg.cos_min, self.cfg.ratio_max, generator)

    def _crafted(self, header: dict, payload) -> tuple[dict, np.ndarray | None]:
        round_no = int(header["round"])
        with self._cv:
            self._cv.wait_for(lambda: round_no in self.crafted, timeout=POLL_SECONDS)
            if round_no not in self.crafted:
                return {"wait": True}, None
            return {"ready": True}, self.crafted[round_no]

    def start(self) -> "Colluders":
        self.endpoint.start()
        return self

    def close(self) -> None:
        self.endpoint.close()
