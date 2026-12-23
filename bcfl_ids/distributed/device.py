"""Devices: each trains on its own traffic and sends only its update.

Raw records never leave a device. A device sends its feature statistics to the server once, so the
federation can agree a shared scale, then each round fetches the global model from its fog node (or
the server, if it has none), trains one local epoch and sends its update back the same way. Simulated
attackers change their labels, statistics or update here, on the device, as a real one would. For a
crafted attack they also talk to each other over their own channel (see collude.py).

Each device signs every update with its own key (see security.py), so nobody on the way can change it
unnoticed. The public key goes to the server with the device's statistics when it registers.

A worker process can host many devices. Each still has its own data, its own model copy and its
own network requests; sharing a process only saves starting a Python interpreter per device.
"""
from __future__ import annotations

import threading
import time

import numpy as np
import torch

from .. import attacks as atk
from ..config import SimConfig
from ..model import Detector
from ..scaler import Scale, client_stats, poison_stats
from ..simulator import ClientData, local_train, weights_hash
from .security import SigningKey
from .wire import WireError, post

# Attacks one device can carry out alone. Crafted attacks also need the attackers' channel.
DEVICE_ATTACKS = {"none", "label_flip", "random_weights", "sign_flip", "scaling", "targeted_evasion", "scaler_poison"}


class Device:
    def __init__(self, client: ClientData, server_url: str, report_url: str, cfg: SimConfig, colluders_url: str | None = None) -> None:
        self.id = client.device
        self.client = client
        self.server_url = server_url
        self.report_url = report_url  # its fog node, or the server
        self.cfg = cfg
        self.malicious = self.id in cfg.attacker_ids and cfg.attack != "none"
        self.colluders_url = colluders_url
        if self.malicious and cfg.attack not in DEVICE_ATTACKS and not (cfg.attack in atk.CRAFTED_ATTACKS and colluders_url):
            raise ValueError(f"{cfg.attack} cannot run on a single device without the attackers' channel")
        self.x: torch.Tensor | None = None
        self.y: torch.Tensor | None = None
        self.model = Detector()
        self.trained = 0
        self.key = SigningKey()  # made here and never sent anywhere; only its public half is

    def register(self) -> None:
        stats = client_stats(np.asarray(self.client.x_train))
        if self.malicious and self.cfg.attack == "scaler_poison":
            stats = poison_stats(stats)
        post(self.server_url, "/register", {"device": self.id, "n": stats.n, "key": self.key.public_hex()}, np.concatenate([stats.s, stats.q]).astype(np.float64))

    def fetch_scale(self) -> None:
        while True:
            header, payload = post(self.report_url, "/scale", {"device": self.id})
            if header.get("ready"):
                break
            if header.get("done"):
                raise WireError("the run ended before the scale was agreed")
        mean, std = np.split(payload, 2)
        self.x = torch.from_numpy(Scale(mean, std).apply(np.asarray(self.client.x_train)))
        y = torch.from_numpy(np.asarray(self.client.y_train).astype(np.int64))
        self.y = atk.poison_labels(y, self.cfg.attack) if self.malicious and self.cfg.attack in atk.DATA_ATTACKS else y

    def next_round(self, after: int) -> tuple[int, torch.Tensor] | None:
        """Wait for the round after `after`. None once the run is over."""
        while True:
            header, payload = post(self.report_url, "/round", {"after": after, "device": self.id})
            if header.get("done"):
                if header.get("error"):
                    raise WireError(f"the server stopped: {header['error']}")
                return None
            if not header.get("wait"):
                return int(header["round"]), torch.from_numpy(payload.astype(np.float32))

    def train(self, round_no: int, w: torch.Tensor) -> torch.Tensor | None:
        """One local epoch. A crafted attacker shares its honest update with the others and returns None."""
        # The same seeds as the simulator, so both give the same update.
        generator = torch.Generator().manual_seed(self.cfg.seed * 1000 + round_no * 10 + self.id)
        update = local_train(self.model, w, self.x, self.y, self.cfg, generator)
        if not self.malicious:
            return update
        if self.cfg.attack not in atk.CRAFTED_ATTACKS:
            return atk.post_train_update(self.cfg.attack, update, w, torch.Generator().manual_seed(self.cfg.seed * 7919 + round_no))
        shared = [update]
        if self.cfg.attack == "adaptive_gate":  # the poison it blends in: an update trained on flipped labels
            shared.append(local_train(self.model, w, self.x, atk.poison_labels(self.y, "label_flip"), self.cfg, generator))
        post(self.colluders_url, "/share", {"device": self.id, "round": round_no, "poison": len(shared) > 1}, torch.cat(shared).numpy())
        return None

    def send(self, round_no: int, update: torch.Tensor | None) -> None:
        if update is None:  # a crafted attacker: fetch the update the attackers agreed on
            while True:
                reply, payload = post(self.colluders_url, "/crafted", {"round": round_no})
                if reply.get("ready"):
                    update = torch.from_numpy(payload.astype(np.float32))
                    break
        n = len(self.y)
        signature = self.key.sign(self.id, round_no, n, weights_hash(update))
        post(self.report_url, "/update", {"device": self.id, "round": round_no, "n": n, "signature": signature}, update.numpy())
        self.trained += 1

    def train_and_send(self, round_no: int, w: torch.Tensor) -> None:
        self.send(round_no, self.train(round_no, w))


TICK_SECONDS = 0.5


def stream_traffic(devices: list[Device], rate: float, stop: threading.Event) -> dict[int, int]:
    """Replay each device's held-out records to its gateway at `rate` records per second, in time order.

    These are the device's later, real N-BaIoT records, never used in training. The gateway sees
    them as they pass, as a router would; the dataset's labels go along only so the fog node can
    count how many of its verdicts are right. N-BaIoT stores each kind of traffic in its own file
    with no common clock, so records are replayed in a fixed shuffled order, which mixes benign
    traffic and attacks as a live network would.
    """
    sent = {d.id: 0 for d in devices}
    per_tick = max(1, round(rate * TICK_SECONDS))
    position = {d.id: 0 for d in devices}
    order = {d.id: np.random.default_rng(d.id).permutation(len(d.client.y_test)) for d in devices}
    while not stop.is_set():
        tick = time.monotonic()
        for d in devices:
            x, y = d.client.x_test, d.client.y_test
            if not len(y):
                continue
            at = (position[d.id] + np.arange(per_tick)) % len(y)
            position[d.id] = int(at[-1]) + 1
            idx = order[d.id][at]
            try:
                reply, _ = post(d.report_url, "/traffic", {"device": d.id, "labels": np.asarray(y)[idx].astype(int).tolist()}, np.asarray(x)[idx], timeout=10, wait_for=2)
            except WireError:
                return sent  # the gateway has gone: the run is over
            if reply.get("ok"):
                sent[d.id] += per_tick
        stop.wait(max(0.0, TICK_SECONDS - (time.monotonic() - tick)))
    return sent


def run_devices(devices: list[Device], stream_rate: float = 0.0, linger: float = 0.0) -> dict[int, int]:
    """Take part until the server says the run is over. Returns the rounds each device trained.

    With `stream_rate`, each device also replays live traffic to its fog node while it trains, and
    for `linger` seconds after, when the fog node detects with the final model.
    """
    for d in devices:
        d.register()
    for d in devices:
        d.fetch_scale()
    stop = threading.Event()
    streamer = None
    if stream_rate > 0:
        streamer = threading.Thread(target=stream_traffic, args=(devices, stream_rate, stop), daemon=True)
        streamer.start()
    try:
        after = 0
        while True:
            rounds = []
            for d in devices:
                announced = d.next_round(after)
                if announced is None:  # the run is over for everyone, so stop asking
                    if streamer:
                        stop.wait(linger)
                    return {d.id: d.trained for d in devices}
                rounds.append(announced)
            # Train every hosted device before sending, so a crafted attacker waiting for the others
            # never holds up a device in the same process that they are waiting for.
            trained = [d.train(round_no, w) for d, (round_no, w) in zip(devices, rounds)]
            for d, (round_no, _), update in zip(devices, rounds, trained):
                d.send(round_no, update)
            after = rounds[0][0]
    finally:
        stop.set()
        if streamer:
            streamer.join(timeout=5)


def run_device(device: int, client: ClientData, server_url: str, report_url: str, cfg: SimConfig) -> int:
    """One device on its own. Returns the number of rounds it trained."""
    return run_devices([Device(client, server_url, report_url, cfg)])[device]
