"""The aggregation server as its own process.

It agrees the feature scale from the devices' statistics, announces each round's global model, and
takes in verdicts and updates: batches already gated by fog nodes, and single updates from devices
that report to it directly, which it gates itself. It then applies reputation and aggregation and
writes every decision to the ledger, exactly as the simulator does.

Fog nodes can forward in two ways:
- "updates": every update that passed, unchanged. The server's result equals the simulator's.
- "aggregate": one combined update per fog node, so the server's inbound traffic grows with the
  number of fog nodes, not the number of devices. This is hierarchical aggregation.

With the cross-node check ("fog_cross"), each fog node sends the server its devices' median update
before gating, and gets back the median across all fog nodes to gate against. The server then does
not take fog nodes at their word. Each round it re-scores every update a node forwarded, and fetches a
sample of the updates it held back from the update store to re-score those too. A node whose verdicts
do not match, or whose combined update disagrees with the other nodes', loses reputation, as devices
do; one on probation has its combined update left out.

Every update carries its device's signature, checked against the key the device registered. An
update whose signature fails at the server, though the fog node passed it as well signed, was changed by
that node: the node fails the round and the device is not blamed. With secure aggregation, aggregating
fog nodes mask their combined updates, and the server only ever sees their sum.

The server keeps a per-round timeline of its own load and every fog node's, served at /metrics.
"""
from __future__ import annotations

import dataclasses
import random
import threading
import time

import numpy as np
import torch

from ..config import DEFENCES, REP_CAP, REP_FLOOR, REP_GAIN, REP_LOSS, REP_PROBATION, REP_START, SCORE_PASS, SimConfig
from ..defences import GateVerdict, apply_round, cross_reference, is_included, score_against, score_updates
from ..ledger import InMemoryLedger, canonical_hash
from ..model import initial_weights
from ..scaler import ClientStats, aggregate_pooled, aggregate_robust
from ..simulator import update_bytes, weights_hash
from .security import unmask_sum, verify
from .topology import Topology
from .wire import Endpoint, WireError, post, process_stats

POLL_SECONDS = 20.0  # how long a request for the next round may wait before it is asked again
FORWARD_MODES = ("updates", "aggregate")
SPOT_CHECKS = 3  # held-back updates per fog node per round that the server fetches and re-scores
RECHECK_TOLERANCE = 1e-3  # a fog node's cosine and size ratio may differ from the server's by rounding only


class AggregationServer:
    def __init__(self, cfg: SimConfig, topology: Topology, ledger=None, store=None, host: str = "127.0.0.1", port: int = 0, forward: str = "updates", data: str = "", spot_checks: int = SPOT_CHECKS, secure_agg: bool = False) -> None:
        if forward not in FORWARD_MODES:
            raise ValueError(f"forward must be one of {FORWARD_MODES}")
        if forward == "aggregate" and any(f is None for f in topology.fog_of.values()):
            raise ValueError("aggregate forwarding needs every device behind a fog node")
        self.cfg = cfg
        self.defence = DEFENCES[cfg.defence]
        if self.defence.cross_check and any(f is None for f in topology.fog_of.values()):
            raise ValueError("the cross-node check needs every device behind a fog node")
        if secure_agg and forward != "aggregate":
            raise ValueError("secure aggregation masks fog nodes' combined updates, so it needs aggregate forwarding")
        self.secure_agg = secure_agg
        self.keys: dict[int, str] = {}  # device -> its public signing key
        self.mask_keys: dict[str, str] = {}  # fog node -> its public masking key (secure aggregation)
        self.peers: list[str] = sorted(topology.fogs)  # fog nodes in this round's masking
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
        self.spot_checks = spot_checks
        self.references: dict[str, tuple[torch.Tensor, float]] = {}  # this round: fog -> (median, median size)
        self.reference: tuple[torch.Tensor, float] | None = None  # this round's median across fog nodes
        self.fog_reputation = {f: REP_START for f in topology.fogs}
        self.fog_checks: dict[str, dict] = {}  # last round's checks on each fog node
        self.started_at = time.time()
        self._round_started = 0.0
        self._last_server = {"bytes_in": 0, "bytes_out": 0, "requests": 0}
        self._last_fog: dict[str, dict] = {}
        self._cv = threading.Condition()
        routes = {"/register": self._register, "/scale": self._scale, "/round": self._next_round, "/update": self._update, "/fog_batch": self._fog_batch, "/fog_reference": self._fog_reference, "/keys": self._keys, "/fog_keys": self._fog_keys, "/metrics": self._metrics}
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
            if not header.get("key"):
                raise WireError(f"device {device} sent no public key")
            self.keys[device] = header["key"]  # first come: in a deployment, provision keys ahead instead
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

    def _keys(self, header: dict, payload) -> tuple[dict, None]:
        """A fog node asks for its devices' public keys, to check signatures as updates arrive."""
        fog = header.get("fog")
        if fog not in self.topology.fogs:
            raise WireError(f"{fog} is not a fog node of this federation")
        self._note_fog(header)
        with self._cv:
            self._cv.wait_for(lambda: self.scale is not None or self.done, timeout=POLL_SECONDS)
            if self.done:
                return {"done": True}, None
            if self.scale is None:
                return {"ready": False}, None
            return {"ready": True, "keys": {str(d): self.keys[d] for d in self.topology.fogs[fog]}}, None

    def _fog_keys(self, header: dict, payload) -> tuple[dict, None]:
        """Secure aggregation: each fog node's masking key, passed on to every other node."""
        fog = header.get("fog")
        if not self.secure_agg or fog not in self.topology.fogs:
            raise WireError("no secure aggregation in this run, or not a fog node of it")
        with self._cv:
            if fog not in self.mask_keys:
                self.mask_keys[fog] = header["key"]
                self._cv.notify_all()
            self._cv.wait_for(lambda: len(self.mask_keys) == len(self.topology.fogs) or self.done, timeout=POLL_SECONDS)
            if self.done:
                return {"done": True}, None
            if len(self.mask_keys) < len(self.topology.fogs):
                return {"wait": True}, None
            return {"ready": True, "keys": dict(self.mask_keys)}, None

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
                "secure": self.secure_agg, "peers": self.peers,
            }, self.w.numpy()

    def _update(self, header: dict, payload: np.ndarray) -> tuple[dict, None]:
        """A device that reports directly. The server gates these together, as the central gate."""
        device = int(header["device"])
        if device not in self.routes_via:
            raise WireError(f"device {device} is not part of this federation")
        if self.routes_via[device] is not None:
            raise WireError(f"device {device} must report through fog node {self.routes_via[device]}")
        update = torch.from_numpy(payload.astype(np.float32))
        if not verify(self.keys[device], header.get("signature"), device, int(header["round"]), int(header["n"]), weights_hash(update)):
            raise WireError(f"device {device}'s update is not signed with its key")
        self._accept(int(header["round"]), {device: {"n": int(header["n"]), "update": update, "verdict": None, "fog": None}})
        return {"ok": True}, None

    def _fog_batch(self, header: dict, payload: np.ndarray | None) -> tuple[dict, None]:
        """A fog node's verdicts for all its devices, with the updates that passed, or their aggregate."""
        fog = header["fog"]
        mode = header.get("mode", "updates")
        if mode != self.forward:
            raise WireError(f"fog node {fog} forwards {mode}, but this server expects {self.forward}")
        masked = None
        if header.get("masked"):
            if not self.secure_agg or payload is None or payload.dtype != np.uint64:
                raise WireError(f"fog node {fog} sent a masked update, but this run does not use secure aggregation")
            masked, payload = payload, None
        elif self.secure_agg and fog in self.peers:
            raise WireError(f"fog node {fog} must mask its combined update")
        round_no = int(header["round"])
        vectors = [] if payload is None else list(torch.from_numpy(payload.astype(np.float32)).reshape(-1, self.w.numel()))
        arrived = {}
        for item in header["items"]:
            device = int(item["device"])
            if self.routes_via.get(device) != fog:
                raise WireError(f"fog node {fog} does not serve device {device}")
            update = None
            if mode == "updates" and item["forwarded"]:
                update = vectors.pop(0)
            n = int(item["n"])
            signed = verify(self.keys[device], item.get("signature"), device, round_no, n, item["update_hash"])
            matches = update is None or weights_hash(update) == item["update_hash"]
            # The node checked the signature on arrival. If it says the signature was good, any failure now
            # is the node's doing. If it says it was bad, the server can confirm that from the signature.
            forged = (item.get("signature_ok", True) and not signed) or not matches
            false_alarm = not item.get("signature_ok", True) and signed
            arrived[device] = {"n": n, "update": None if forged else update, "update_hash": item["update_hash"], "verdict": GateVerdict(**item["verdict"]), "fog": fog,
                               "fog_included": item.get("included"), "forged": forged, "false_alarm": false_alarm, "signature": item.get("signature")}
        aggregate = None
        if mode == "aggregate":
            aggregate = masked if masked is not None else vectors.pop(0) if vectors else None
        if vectors:
            raise WireError(f"fog node {fog} sent more vectors than it declared")
        with self._cv:
            self.fog_traffic[fog] = {**header.get("traffic", {}), "devices": len(header["items"])}
            if mode == "aggregate":
                self.fog_sums[fog] = (aggregate, float(header.get("weight", 0.0)))
        self._accept(int(header["round"]), arrived)
        return {"ok": True}, None

    def _fog_reference(self, header: dict, payload: np.ndarray) -> tuple[dict, np.ndarray | None]:
        """A fog node's median for this round. Once every node has sent one, each gets the median of them."""
        fog, round_no = header["fog"], int(header["round"])
        if not self.defence.cross_check:
            raise WireError(f"defence {self.cfg.defence} has no cross-node check")
        if fog not in self.fog_reputation:
            raise WireError(f"{fog} is not a fog node of this federation")
        with self._cv:
            if self.done:
                return {"done": True}, None
            if round_no != self.round:
                raise WireError(f"reference for round {round_no}, but round {self.round} is open")
            if fog not in self.references:  # a node asking again, after a wait, sends the same median
                self.references[fog] = (torch.from_numpy(payload.astype(np.float32)), float(header["size"]))
                if len(self.references) == len(self.fog_reputation):
                    names = sorted(self.references)
                    self.reference = cross_reference([self.references[f][0] for f in names], [self.references[f][1] for f in names])
                    self._cv.notify_all()
            self._cv.wait_for(lambda: self.reference is not None or self.done, timeout=POLL_SECONDS)
            if self.done:
                return {"done": True}, None
            if self.reference is None:
                return {"wait": True}, None
            return {"ready": True, "size": self.reference[1]}, self.reference[0].numpy()

    def _fetch_update(self, update_hash: str) -> torch.Tensor | None:
        from ..storage import StoreError, cid_from_hash

        try:
            return torch.from_numpy(np.frombuffer(self.store.get(cid_from_hash(update_hash)), dtype=np.float32).copy())
        except (StoreError, OSError, ValueError):
            return None

    def _check_fogs(self, round_no: int) -> set[str]:
        """Check what each fog node did this round, and update its reputation. Returns the nodes to leave out.

        Under every fog defence: an update the node passed as well signed must still verify here, and a
        signature the node called bad must really be bad. With the cross-node check, the server also
        re-scores every forwarded update, and fetches a few held-back updates per node from the update
        store, chosen at random so a node cannot know which ones will be checked, to re-score those. A
        verdict the server finds wrong is replaced by its own, in the record and on the ledger.
        """
        recheck = self.defence.cross_check and self.reference is not None
        reference, size = self.reference if recheck else (None, 0.0)
        rng = random.Random(self.cfg.seed * 1_000_003 + round_no)
        aggregate_verdicts: dict[str, GateVerdict] = {}
        if recheck and self.forward == "aggregate" and not self.secure_agg:  # masked updates cannot be compared
            parts = {f: v for f, (v, weight) in self.fog_sums.items() if v is not None and weight > 0}
            if len(parts) >= 3:  # with fewer nodes there is no majority to compare against
                names = sorted(parts)
                middle = torch.stack([parts[f] for f in names]).median(dim=0).values
                middle_size = float(torch.stack([parts[f] for f in names]).norm(dim=1).median())
                aggregate_verdicts = dict(zip(names, score_against(torch.stack([parts[f] for f in names]), middle, middle_size, self.cfg.cos_min, self.cfg.ratio_max)))
        left_out: set[str] = set()
        report = {}
        for fog, members in sorted(self.topology.fogs.items()):
            forged = [d for d in members if self.inbox[d]["forged"]]
            false_alarms = [d for d in members if self.inbox[d]["false_alarm"]]
            checked, wrong, missing = 0, [], []
            if recheck:
                held = [d for d in members if self.inbox[d]["update"] is None and not self.inbox[d]["forged"]]
                sample = rng.sample(held, min(self.spot_checks, len(held))) if self.store is not None else []
                for d in [d for d in members if self.inbox[d]["update"] is not None] + sample:
                    item = self.inbox[d]
                    update = item["update"] if item["update"] is not None else self._fetch_update(item["update_hash"])
                    if update is None:
                        missing.append(d)  # a node must store every update it does not forward
                        continue
                    checked += 1
                    own = score_against(update.unsqueeze(0), reference, size, self.cfg.cos_min, self.cfg.ratio_max)[0]
                    if not verify(self.keys[d], item["signature"], d, round_no, item["n"], item["update_hash"]):
                        own = GateVerdict(own.cosine, own.norm_ratio, False, min(own.score, SCORE_PASS - 1), "the update's signature does not verify")
                    claim: GateVerdict = item["verdict"]
                    if own.passed != claim.passed or abs(own.cosine - claim.cosine) > RECHECK_TOLERANCE or abs(own.norm_ratio - claim.norm_ratio) > RECHECK_TOLERANCE * max(1.0, own.norm_ratio):
                        wrong.append(d)
                        said = "pass" if claim.passed else "fail"
                        item["verdict"] = GateVerdict(own.cosine, own.norm_ratio, own.passed, own.score, f"fog node {fog} reported {said} (cosine {claim.cosine:.3f}); the server's re-check: {own.reason}")
                        item["update"] = update if own.passed else item["update"]  # a passing update held back unfairly is used after all
            combined = aggregate_verdicts.get(fog)
            passed = not wrong and not missing and not forged and not false_alarms and (combined is None or combined.passed)
            before = self.fog_reputation[fog]
            self.fog_reputation[fog] = max(REP_FLOOR, min(REP_CAP, before + (REP_GAIN if passed else -REP_LOSS)))
            # Masked updates arrive as one sum, so a node can only be left out from the next round's pairing.
            if self.forward == "aggregate" and not self.secure_agg and (not passed or before < REP_PROBATION):
                left_out.add(fog)
            report[fog] = {
                "checked": checked, "wrong": wrong, "missing": missing, "forged": forged, "false_alarms": false_alarms, "passed": passed,
                "aggregate_cosine": None if combined is None else combined.cosine, "aggregate_passed": None if combined is None else combined.passed,
                "rep_before": before, "reputation": self.fog_reputation[fog], "left_out": fog in left_out,
            }
            if recheck:
                fog_median = self.references[fog][0]
                agreement = float(fog_median @ reference / (fog_median.norm().clamp_min(1e-12) * reference.norm().clamp_min(1e-12)))
                # Below cos_min: most of this node's devices disagree with the other nodes (crowded by attackers?).
                report[fog] |= {"median_cosine": round(agreement, 6), "crowded": agreement < self.cfg.cos_min}
        self.fog_checks = report
        return left_out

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
                "fogs": [{"name": name, **live.get(name, self.fog_traffic.get(name, {})), "devices": len(members), "live": name in live,
                          "reputation": self.fog_reputation.get(name), "check": self.fog_checks.get(name)} for name, members in sorted(fogs.items())],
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
        left_out = self._check_fogs(round_no) if self.topology.fogs else set()

        kept, sizes = [], []
        rejected = 0
        for d in self.devices:
            item = self.inbox[d]
            v: GateVerdict = item["verdict"]
            rep_before = self.ledger.reputation(d)
            on_probation = self.defence.reputation and rep_before < REP_PROBATION
            included = is_included(v, self.defence, rep_before)
            reason = v.reason if not on_probation or not v.passed else "passed the gate, but on probation"
            if item.get("forged"):
                # The device signed something else: fog node changed it. The device keeps its standing.
                included = False
                reason = f"changed after the device signed it, by fog node {item['fog']}; not used, and the device is not blamed"
            elif item["fog"] in left_out:
                included = False
                reason = f"{reason}; fog node {item['fog']}'s combined update was left out (node failed the server's checks or is on probation)"
            elif self.forward == "aggregate" and item["fog_included"] != included:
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
                "reason": reason,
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
        if self.forward == "aggregate" and self.secure_agg:
            self._apply_masked_sum()
        elif self.forward == "aggregate":
            parts = [(vec, weight) for fog, (vec, weight) in sorted(self.fog_sums.items()) if vec is not None and weight > 0 and fog not in left_out]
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
        self.references = {}
        self.reference = None
        self.probation = [d for d in self.devices if self.defence.reputation and self.ledger.reputation(d) < REP_PROBATION]
        self.peers = [f for f in sorted(self.topology.fogs) if self.fog_reputation[f] >= REP_PROBATION]
        if round_no >= self.cfg.rounds:
            self.done = True
        else:
            self.round += 1
        self._cv.notify_all()

    def _apply_masked_sum(self) -> None:
        """Secure aggregation: add up the masked updates; the masks cancel and leave the weighted sum."""
        if not self.peers:
            return  # every fog node is on probation: the model stays as it is
        missing = [f for f in self.peers if self.fog_sums.get(f, (None, 0))[0] is None]
        if missing:
            raise WireError(f"fog nodes {missing} sent no masked update, so the masks cannot cancel")
        total_weight = sum(self.fog_sums[f][1] for f in self.peers)
        if total_weight <= 0:
            return
        step = torch.from_numpy((unmask_sum([self.fog_sums[f][0] for f in self.peers]) / total_weight).astype(np.float32))
        mean = dataclasses.replace(self.defence, agg="mean")
        self.w = apply_round(self.w, step.unsqueeze(0), [0], torch.tensor([1.0]), mean, 0, 0)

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
            **({"fog_checks": self.fog_checks} if self.topology.fogs else {}),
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
                "fog_reputation": dict(self.fog_reputation) if self.topology.fogs else None,
                "secure_agg": self.secure_agg,
            }
