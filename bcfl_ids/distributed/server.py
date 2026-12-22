"""The aggregation server as its own process.

It agrees the feature scale from the devices' statistics, announces each round's global model, and
takes in verdicts and updates: batches already gated by fog nodes, and single updates from devices
that report to it directly, which it gates itself. It then applies reputation and aggregation and
writes every decision to the ledger, exactly as the simulator does.

Fog nodes can forward in two ways:
- "updates": every update that passed, unchanged. The server's result equals the simulator's.
- "aggregate": one combined update per fog node, so the server's inbound traffic grows with the
  number of fog nodes, not the number of devices. This is hierarchical aggregation.

The server keeps a per-round timeline of its own load and every fog node's, served at /metrics.
"""
from __future__ import annotations

import dataclasses
import threading
import time

import numpy as np
import torch

from ..config import DEFENCES, REP_PROBATION, SCORE_PASS, SimConfig
from ..defences import GateVerdict, apply_round, is_included, score_updates
from ..ledger import InMemoryLedger, canonical_hash
from ..model import initial_weights
from ..scaler import ClientStats, aggregate_pooled, aggregate_robust
from ..simulator import update_bytes, weights_hash
from .topology import Topology
from .wire import Endpoint, WireError, post, process_stats

POLL_SECONDS = 20.0  # how long a request for the next round may wait before it is asked again
FORWARD_MODES = ("updates", "aggregate")


class AggregationServer:
    def __init__(self, cfg: SimConfig, topology: Topology, ledger=None, store=None, host: str = "127.0.0.1", port: int = 0, forward: str = "updates", data: str = "") -> None:
        if forward not in FORWARD_MODES:
            raise ValueError(f"forward must be one of {FORWARD_MODES}")
        if forward == "aggregate" and any(f is None for f in topology.fog_of.values()):
            raise ValueError("aggregate forwarding needs every device behind a fog node")
        self.cfg = cfg
        self.defence = DEFENCES[cfg.defence]
        self.topology = topology
        self.devices = sorted(topology.devices)
        self.routes_via = topology.fog_of
        self.forward = forward
        self.data = data
        self.ledger = ledger if ledger is not None else InMemoryLedger()
        self.store = store
        self.stats: dict[int, ClientStats] = {}
        self.scale = None
        self.round = 0  # 0 until the scale is agreed; then the round being trained
        self.done = False
        self.error: str | None = None
        self.w = initial_weights(cfg.seed)
        self.inbox: dict[int, dict] = {}  # device -> what arrived this round
        self.fog_sums: dict[str, tuple[torch.Tensor | None, float]] = {}  # aggregate mode: fog -> (aggregate, weight)
        self.probation: list[int] = []
        self.records: list[dict] = []
        self.models: list[dict] = []
        self.fog_traffic: dict[str, dict] = {}
        self.fog_urls: dict[str, str] = {}
        self.timeline: list[dict] = []
        self.started_at = time.time()
        self._round_started = 0.0
        self._last_server = {"bytes_in": 0, "bytes_out": 0, "requests": 0}
        self._last_fog: dict[str, dict] = {}
        self._cv = threading.Condition()
        routes = {"/register": self._register, "/scale": self._scale, "/round": self._next_round, "/update": self._update, "/fog_batch": self._fog_batch, "/metrics": self._metrics}
        self.endpoint = Endpoint(routes, host, port)

    # Routes -----------------------------------------------------------------------------------

    def _register(self, header: dict, payload: np.ndarray | None) -> tuple[dict, None]:
        device = int(header["device"])
        if device not in self.routes_via:
            raise WireError(f"device {device} is not part of this federation")
        s, q = np.split(payload, 2)
        with self._cv:
            if device in self.stats:
                raise WireError(f"device {device} registered twice")
            self.stats[device] = ClientStats(float(header["n"]), s, q)
            if len(self.stats) == len(self.devices):
                self._agree_scale()
        return {"ok": True}, None

    def _agree_scale(self) -> None:
        ordered = [self.stats[d] for d in self.devices]
        trim = self._trim(len(ordered))
        self.scale = aggregate_robust(ordered, trim) if self.defence.robust_scaler else aggregate_pooled(ordered)
        for d in self.devices:
            self.ledger.register(d)
        self.round = 1
        self._round_started = time.perf_counter()
        self._cv.notify_all()

    def _trim(self, n: int) -> int:
        """The configured trim is for nine clients; keep the same share trimmed in larger groups."""
        return max(self.cfg.trim, n * self.cfg.trim // 9)

    def _scale(self, header: dict, payload) -> tuple[dict, np.ndarray | None]:
        self._note_fog(header)
        with self._cv:
            self._cv.wait_for(lambda: self.scale is not None or self.done, timeout=POLL_SECONDS)
            if self.scale is None:
                return {"ready": False, "done": self.done}, None
            return {"ready": True}, np.concatenate([self.scale.mean, self.scale.std]).astype(np.float64)

    def _note_fog(self, header: dict) -> None:
        if header.get("fog") in self.topology.fogs and header.get("url"):
            self.fog_urls[header["fog"]] = header["url"]

    def _next_round(self, header: dict, payload) -> tuple[dict, np.ndarray | None]:
        self._note_fog(header)
        after = int(header.get("after", 0))
        with self._cv:
            self._cv.wait_for(lambda: self.round > after or self.done, timeout=POLL_SECONDS)
            if self.done:  # the final model goes along, so fog nodes can keep detecting with it
                return {"done": True, "error": self.error, "final_round": self.round}, None if self.error else self.w.numpy()
            if self.round <= after:
                return {"wait": True}, None
            return {
                "round": self.round, "rounds": self.cfg.rounds, "defence": self.cfg.defence, "forward": self.forward,
                "trim": self.cfg.trim, "krum_f": self.cfg.krum_f, "probation": self.probation,
            }, self.w.numpy()

    def _update(self, header: dict, payload: np.ndarray) -> tuple[dict, None]:
        """A device that reports directly. The server gates these together, as the central gate."""
        device = int(header["device"])
        if device not in self.routes_via:
            raise WireError(f"device {device} is not part of this federation")
        if self.routes_via[device] is not None:
            raise WireError(f"device {device} must report through fog node {self.routes_via[device]}")
        self._accept(int(header["round"]), {device: {"n": int(header["n"]), "update": torch.from_numpy(payload.astype(np.float32)), "verdict": None, "fog": None}})
        return {"ok": True}, None

    def _fog_batch(self, header: dict, payload: np.ndarray | None) -> tuple[dict, None]:
        """A fog node's verdicts for all its devices, with the updates that passed, or their aggregate."""
        fog = header["fog"]
        mode = header.get("mode", "updates")
        if mode != self.forward:
            raise WireError(f"fog node {fog} forwards {mode}, but this server expects {self.forward}")
        vectors = [] if payload is None else list(torch.from_numpy(payload.astype(np.float32)).reshape(-1, self.w.numel()))
        arrived = {}
        for item in header["items"]:
            device = int(item["device"])
            if self.routes_via.get(device) != fog:
                raise WireError(f"fog node {fog} does not serve device {device}")
            update = None
            if mode == "updates" and item["forwarded"]:
                update = vectors.pop(0)
                if weights_hash(update) != item["update_hash"]:
                    raise WireError(f"device {device}'s update does not match the hash fog node {fog} sent")
            arrived[device] = {"n": int(item["n"]), "update": update, "update_hash": item["update_hash"], "verdict": GateVerdict(**item["verdict"]), "fog": fog, "fog_included": item.get("included")}
        aggregate = None
        if mode == "aggregate":
            aggregate = vectors.pop(0) if vectors else None
        if vectors:
            raise WireError(f"fog node {fog} sent more vectors than it declared")
        with self._cv:
            self.fog_traffic[fog] = {**header.get("traffic", {}), "devices": len(header["items"])}
            if mode == "aggregate":
                self.fog_sums[fog] = (aggregate, float(header.get("weight", 0.0)))
        self._accept(int(header["round"]), arrived)
        return {"ok": True}, None

    def _live_fogs(self) -> dict[str, dict]:
        """Ask every fog node for its counters now, instead of as of its last batch."""
        found: dict[str, dict] = {}

        def ask(name: str, url: str) -> None:
            try:
                found[name] = post(url, "/status", {}, timeout=2, wait_for=0)[0]["traffic"]
            except (WireError, KeyError, OSError):
                pass

        threads = [threading.Thread(target=ask, args=item) for item in list(self.fog_urls.items())]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=3)
        return found

    def _metrics(self, header: dict, payload) -> tuple[dict, None]:
        since = int(header.get("since", 0))
        live = self._live_fogs() if header.get("live") else {}
        with self._cv:
            status = "failed" if self.error else "finished" if self.done else "agreeing scale" if self.round == 0 else "training"
            fogs = self.topology.fogs
            return {
                "t": round(time.time(), 3),
                "run": {
                    "status": status, "error": self.error, "round": self.round, "rounds": self.cfg.rounds, "done": self.done,
                    "devices": len(self.devices), "fogs": len(fogs), "forward": self.forward, "defence": self.cfg.defence,
                    "attackers": len(self.cfg.attacker_ids), "data": self.data, "registered": len(self.stats),
                    "arrived": len(self.inbox), "uptime_s": round(time.time() - self.started_at, 3),
                },
                "server": {**self.endpoint.traffic(), **process_stats()},
                "fogs": [{"name": name, **live.get(name, self.fog_traffic.get(name, {})), "devices": len(members), "live": name in live} for name, members in sorted(fogs.items())],
                "timeline": self.timeline[since:],
            }, None

    # Round logic --------------------------------------------------------------------------------

    def _accept(self, round_no: int, arrived: dict[int, dict]) -> None:
        with self._cv:
            if self.done:
                raise WireError("the run has finished")
            if round_no != self.round:
                raise WireError(f"update for round {round_no}, but round {self.round} is open")
            for device in arrived:
                if device in self.inbox:
                    raise WireError(f"device {device} already sent an update for round {round_no}")
            self.inbox.update(arrived)
            if len(self.inbox) == len(self.devices):
                try:
                    self._close_round()
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
                    self.done = True
                    self._cv.notify_all()
                    raise

    def _close_round(self) -> None:
        round_no = self.round
        direct = [d for d in self.devices if self.inbox[d]["verdict"] is None]
        if direct:
            stack = torch.stack([self.inbox[d]["update"] for d in direct])
            for d, v in zip(direct, score_updates(stack, self.cfg.cos_min, self.cfg.ratio_max)):
                if not self.defence.gate:
                    v = GateVerdict(v.cosine, v.norm_ratio, True, max(v.score, SCORE_PASS), "gate disabled")
                self.inbox[d]["verdict"] = v
                self.inbox[d]["update_hash"] = weights_hash(self.inbox[d]["update"])

        kept, sizes = [], []
        rejected = 0
        for d in self.devices:
            item = self.inbox[d]
            v: GateVerdict = item["verdict"]
            rep_before = self.ledger.reputation(d)
            on_probation = self.defence.reputation and rep_before < REP_PROBATION
            included = is_included(v, self.defence, rep_before)
            if self.forward == "aggregate" and item["fog_included"] != included:
                raise WireError(f"fog node {item['fog']} and the server disagree on including device {d}")
            if self.forward == "updates" and included and item["update"] is None:
                raise WireError(f"device {d} passed, but its update was not forwarded")
            rejected += not v.passed
            record = {
                "round": round_no,
                "client": d,
                "fog": item["fog"],
                "cosine": v.cosine,
                "norm_ratio": v.norm_ratio,
                "score": v.score,
                "gate_passed": v.passed,
                "on_probation": on_probation,
                "included": included,
                "reason": v.reason if not on_probation or not v.passed else "passed the gate, but on probation",
                "update_hash": item["update_hash"],
            }
            record_hash = canonical_hash(record)
            if self.store is not None and item["update"] is not None:
                self.store.put(update_bytes(item["update"]))  # fog nodes store what they do not forward
            entry = self.ledger.submit(round_no, d, v.score, record["update_hash"], record_hash)
            self.records.append({**record, "record_hash": record_hash, "rep_before": entry["rep_before"], "rep_after": entry["rep_after"]})
            if included and self.forward == "updates":
                kept.append(item["update"])
                sizes.append(float(item["n"]))

        accepted = sum(r["included"] for r in self.records[-len(self.devices):])
        if self.forward == "aggregate":
            parts = [(vec, weight) for vec, weight in self.fog_sums.values() if vec is not None and weight > 0]
            if parts:
                mean = dataclasses.replace(self.defence, agg="mean")  # fog nodes already applied the robust rule
                self.w = apply_round(self.w, torch.stack([p[0] for p in parts]), list(range(len(parts))), torch.tensor([p[1] for p in parts]), mean, 0, 0)
        elif kept:
            self.w = apply_round(self.w, torch.stack(kept), list(range(len(kept))), torch.tensor(sizes), self.defence, self._trim(len(kept)) if len(self.devices) > 9 else self.cfg.trim, self.cfg.krum_f)
        model_hash = weights_hash(self.w)
        if self.store is not None:
            self.store.put(update_bytes(self.w))
        self.ledger.anchor_model(round_no, model_hash)
        self.models.append({"round": round_no, "model_hash": model_hash, "accepted": accepted})
        self._log_round(round_no, accepted, rejected)
        self.inbox = {}
        self.fog_sums = {}
        self.probation = [d for d in self.devices if self.defence.reputation and self.ledger.reputation(d) < REP_PROBATION]
        if round_no >= self.cfg.rounds:
            self.done = True
        else:
            self.round += 1
        self._cv.notify_all()

    def _log_round(self, round_no: int, accepted: int, rejected: int) -> None:
        now = time.perf_counter()
        traffic = self.endpoint.traffic()
        server = {k: traffic[k] - self._last_server[k] for k in traffic}
        self._last_server = traffic
        fogs = {}
        for name, t in self.fog_traffic.items():
            last = self._last_fog.get(name, {})
            fogs[name] = {
                "devices": t.get("devices", 0),
                "bytes_in": t.get("bytes_in", 0) - last.get("bytes_in", 0),
                "bytes_out": t.get("bytes_out", 0) - last.get("bytes_out", 0),
                "forwarded_bytes": t.get("forwarded_bytes", 0) - last.get("forwarded_bytes", 0),
                "held_back": t.get("held_back", 0) - last.get("held_back", 0),
                "rejected": t.get("rejected", 0) - last.get("rejected", 0),
                "flows": t.get("detect", {}).get("flows", 0) - last.get("detect", {}).get("flows", 0),
                "alerts": t.get("detect", {}).get("alerts", 0) - last.get("detect", {}).get("alerts", 0),
                "gate_ms": round(1000 * (t.get("gate_seconds", 0) - last.get("gate_seconds", 0)), 3),
                "cpu_seconds": t.get("cpu_seconds"),
                "peak_memory_mb": t.get("peak_memory_mb"),
            }
        self._last_fog = {k: {**v, "detect": dict(v.get("detect", {}))} for k, v in self.fog_traffic.items()}
        self.timeline.append({
            "round": round_no, "at": round(time.time() - self.started_at, 3), "seconds": round(now - self._round_started, 4),
            "accepted": accepted, "rejected": rejected, "devices": len(self.devices),
            "server": {**server, **process_stats()}, "fog": fogs,
        })
        self._round_started = now

    # Running ------------------------------------------------------------------------------------

    def start(self) -> "AggregationServer":
        self.endpoint.start()
        return self

    def wait(self, timeout: float) -> bool:
        with self._cv:
            return self._cv.wait_for(lambda: self.done, timeout=timeout)

    def result(self) -> dict:
        with self._cv:
            return {
                "config": self.cfg.to_dict(),
                "forward": self.forward,
                "topology": self.topology.to_dict(),
                "records": list(self.records),
                "models": list(self.models),
                "reputation": {d: self.ledger.reputation(d) for d in self.devices},
                "weights": self.w.numpy().copy(),
                "round_seconds": [t["seconds"] for t in self.timeline],
                "timeline": list(self.timeline),
                "traffic": {"server": self.endpoint.traffic(), "fog": dict(self.fog_traffic)},
                "error": self.error,
                "ledger_backend": self.ledger.backend,
                "training_rows": int(sum(c.n for c in self.stats.values())),
            }
