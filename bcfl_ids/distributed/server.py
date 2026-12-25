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

Nothing a device or fog node sends is trusted to be well formed: statistics, updates and batches are
checked for size and for NaN or infinite values, and a bad one is refused or failed on its own.
Device keys and fog node keys can be provisioned ahead (`device_keys`, `node_keys`); otherwise the
first key a device or node presents is the one it must keep using. Every message from a fog node
is signed with its node key, so nobody else can speak for it.

Rounds have a deadline (`round_timeout`). A device or fog node that has not reported by then is
recorded as missing for that round, and the federation carries on without it; one that crashed can
come back with the same key. Without the deadline, one dead device would stop the federation.

The server keeps a per-round timeline of its own load and every fog node's, served at /metrics.
"""
from __future__ import annotations

import dataclasses
import random
import threading
import time

import numpy as np
import torch

from ..config import DEFENCES, NUM_FEATURES, REP_CAP, REP_FLOOR, REP_GAIN, REP_LOSS, REP_PROBATION, REP_START, SCORE_PASS, SimConfig
from ..defences import GateVerdict, apply_round, cross_reference, is_included, score_against, score_updates
from ..ledger import InMemoryLedger, canonical_hash
from ..model import initial_weights
from ..scaler import ClientStats, aggregate_pooled, aggregate_robust
from ..simulator import update_bytes, weights_hash
from .security import mask_fingerprint, unmask_sum, valid_mask_key, valid_public_key, verify
from .topology import Topology
from .wire import Endpoint, WireError, message_signed_by, post, process_stats

POLL_SECONDS = 20.0  # how long a request for the next round may wait before it is asked again
FORWARD_MODES = ("updates", "aggregate")
SPOT_CHECKS = 3  # held-back updates per fog node per round that the server fetches and re-scores
RECHECK_TOLERANCE = 1e-3  # a fog node's cosine and size ratio may differ from the server's by rounding only
ROUND_TIMEOUT = 600.0  # seconds; see the module docstring
LIVE_CACHE_SECONDS = 1.0  # /metrics with live=true asks every fog node at most this often
GRACE_SHARE = 0.05  # of the round timeout: how long to wait for nodes that missed only the last round


def _missing_record(fog) -> dict:
    return {"missing": True, "fog": fog, "update": None, "verdict": None, "forged": False, "false_alarm": False}


class AggregationServer:
    def __init__(self, cfg: SimConfig, topology: Topology, ledger=None, store=None, host: str = "127.0.0.1", port: int = 0, forward: str = "updates", data: str = "", spot_checks: int = SPOT_CHECKS, secure_agg: bool = False,
                 round_timeout: float = ROUND_TIMEOUT, device_keys: dict[int, str] | None = None, node_keys: dict[str, str] | None = None) -> None:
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
        self.round_timeout = round_timeout
        self.provisioned = {int(d): k for d, k in device_keys.items()} if device_keys is not None else None
        self.keys: dict[int, str] = {}  # device -> its public signing key
        self.node_keys = dict(node_keys or {})  # fog node -> its public node key
        self.nodes_provisioned = node_keys is not None
        self.mask_keys: dict[str, str] = {}  # fog node -> its public masking key (secure aggregation)
        self.peers: list[str] = []  # fog nodes in this round's masking
        self.peer_keys: dict[str, str] = {}  # their masking keys, as of the start of the round
        self.reported: set[str] = set()  # fog nodes whose batch arrived this round
        self.fog_problems: dict[str, list[str]] = {}  # this round: what was wrong with each node's batch
        self.missed: set[str] = set()  # fog nodes that did not report last round
        self.missed_streak: dict[str, int] = {}  # rounds in a row each fog node has not reported
        self.late_fogs: set[str] = set()  # fog nodes that sent something after their round closed: alive, but slow
        self.dropped: list[int] = []  # devices that never registered
        self.secure_note: str | None = None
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
        self._first_registration: float | None = None
        self._round_opened = 0.0  # time.monotonic() when the open round began
        self._live: tuple[float, dict] = (0.0, {})
        self._grace: dict[str, float] = {}  # "reference" / "round" -> when to go on without last round's absentees
        self._cv = threading.Condition()
        self._stop = threading.Event()
        routes = {"/register": self._register, "/scale": self._scale, "/round": self._next_round, "/update": self._update, "/fog_batch": self._fog_batch,
                  "/fog_reference": self._fog_reference, "/keys": self._keys, "/fog_hello": self._fog_hello, "/metrics": self._metrics}
        self.endpoint = Endpoint(routes, host, port)

    # Routes -----------------------------------------------------------------------------------

    def _register(self, header: dict, payload: np.ndarray | None) -> tuple[dict, None]:
        device, n, key = _int(header.get("device")), header.get("n"), header.get("key")
        if device not in self.routes_via:
            raise WireError(f"device {device} is not part of this federation")
        if not valid_public_key(key):
            raise WireError(f"device {device} sent no valid public key")
        if payload is None or payload.dtype != np.float64 or payload.size != 2 * NUM_FEATURES or not np.isfinite(payload).all():
            raise WireError(f"device {device}'s statistics must be {2 * NUM_FEATURES} finite float64 values")
        if isinstance(n, bool) or not isinstance(n, (int, float)) or not 0 < n < 1e12:
            raise WireError(f"device {device}'s row count must be a positive number")
        s, q = np.split(payload, 2)
        with self._cv:
            if self.provisioned is not None and self.provisioned.get(device) != key:
                raise WireError(f"device {device}'s key is not the one provisioned for it")
            if device in self.stats:
                if self.keys[device] == key:
                    return {"ok": True, "rejoined": True}, None  # it restarted: same key, same device
                raise WireError(f"device {device} is already registered with another key")
            if self.scale is not None:
                raise WireError(f"registration has closed: the federation agreed its scale without device {device}")
            self.keys[device] = key
            self.stats[device] = ClientStats(float(n), s, q)
            self._first_registration = self._first_registration or time.monotonic()
            if len(self.stats) == len(self.devices):
                self._agree_scale()
        return {"ok": True}, None

    def _agree_scale(self) -> None:
        """With every device registered, or at the deadline with those that did."""
        self.dropped = [d for d in self.devices if d not in self.stats]
        self.devices = [d for d in self.devices if d in self.stats]
        ordered = [self.stats[d] for d in self.devices]
        trim = self._trim(len(ordered))
        self.scale = aggregate_robust(ordered, trim) if self.defence.robust_scaler else aggregate_pooled(ordered)
        for d in self.devices:
            self.ledger.register(d)
        self.active_fogs = sorted({self.routes_via[d] for d in self.devices if self.routes_via[d] is not None})
        self.round = 1
        self._open_round()
        self._cv.notify_all()

    def _grace_seconds(self) -> float:
        return max(0.5, min(5.0, GRACE_SHARE * self.round_timeout))

    def _expected_in(self, have: set[str]) -> bool:
        """Every fog node that reported last round is in `have`: the rest get only a short grace."""
        return set(self.active_fogs) - self.missed <= have

    def _grace_for(self, have: set[str]) -> float:
        """How long to wait for the fog nodes not in `have`. A node that missed only the last round, or that
        answered late, may be back: it gets a short grace. One silent for longer is presumed gone, and the
        round goes on at once; it still takes part whenever it reports in time again."""
        hopeful = [f for f in set(self.active_fogs) - have if self.missed_streak.get(f, 0) <= 1 or f in self.late_fogs]
        return self._grace_seconds() if hopeful else 0.0

    def _open_round(self) -> None:
        self._grace = {}
        self._round_started = time.perf_counter()
        self._round_opened = time.monotonic()
        if self.secure_agg:  # a node joins the masking once its key is in, and leaves it while on probation or absent
            self.peers = [f for f in self.active_fogs if f in self.mask_keys and f not in self.missed and self.fog_reputation[f] >= REP_PROBATION]
            self.peer_keys = {f: self.mask_keys[f] for f in self.peers}

    def _trim(self, n: int) -> int:
        """The configured trim is for nine clients; keep the same share trimmed in larger groups."""
        return max(self.cfg.trim, n * self.cfg.trim // 9)

    def _scale(self, header: dict, payload) -> tuple[dict, np.ndarray | None]:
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
        with self._cv:
            self._cv.wait_for(lambda: self.scale is not None or self.done, timeout=POLL_SECONDS)
            if self.done:
                return {"done": True}, None
            if self.scale is None:
                return {"ready": False}, None
            return {"ready": True, "keys": {str(d): self.keys[d] for d in self.topology.fogs[fog] if d in self.keys}}, None

    def _node(self, header: dict, payload) -> str:
        """The fog node that signed this message, or WireError. Without provisioned node keys, the
        first key a node presents (with a valid signature) is the one it must keep."""
        fog = header.get("_node")
        if fog not in self.topology.fogs or header.get("fog", fog) != fog:
            raise WireError("not signed by a fog node of this federation")
        with self._cv:
            key = self.node_keys.get(fog)
        if key is None and not self.nodes_provisioned and valid_public_key(header.get("node_key")):
            key = header["node_key"]
        if key is None or not message_signed_by(key, header.get("_path", ""), header, payload):
            raise WireError(f"message not signed with fog node {fog}'s key")
        with self._cv:
            if self.node_keys.setdefault(fog, key) != key:
                raise WireError(f"message not signed with fog node {fog}'s key")
        return fog

    def _fog_hello(self, header: dict, payload) -> tuple[dict, None]:
        """A fog node announces itself: its address (for live metrics) and, for secure aggregation, its
        masking key. A new masking key (after a restart) takes effect from the next round's pairing."""
        fog = self._node(header, payload)
        with self._cv:
            if header.get("url"):
                self.fog_urls[fog] = str(header["url"])
            if header.get("mask_key") is not None:
                if not valid_mask_key(header["mask_key"]):
                    raise WireError("not a masking key")
                self.mask_keys[fog] = header["mask_key"]
        return {"ok": True, "secure": self.secure_agg}, None

    def _next_round(self, header: dict, payload) -> tuple[dict, np.ndarray | None]:
        after = _int(header.get("after", 0))
        with self._cv:
            if not header.get("peek"):  # a fog node checking which round is open does not wait
                self._cv.wait_for(lambda: self.round > after or self.done, timeout=POLL_SECONDS)
            if self.done:  # the final model goes along, so fog nodes can keep detecting with it
                return {"done": True, "error": self.error, "final_round": self.round}, None if self.error else self.w.numpy()
            if self.round <= after:
                return {"wait": True, "current": self.round}, None
            return {
                "round": self.round, "rounds": self.cfg.rounds, "defence": self.cfg.defence, "forward": self.forward,
                "trim": self.cfg.trim, "krum_f": self.cfg.krum_f, "probation": self.probation,
                "secure": self.secure_agg, "peers": self.peers, "peer_keys": self.peer_keys, "model_size": self.w.numel(),
            }, self.w.numpy()

    def _update(self, header: dict, payload: np.ndarray) -> tuple[dict, None]:
        """A device that reports directly. The server gates these together, as the central gate."""
        device, round_no, n = _int(header.get("device")), _int(header.get("round")), _int(header.get("n"))
        if device not in self.keys:
            raise WireError(f"device {device} is not registered in this federation")
        if self.routes_via[device] is not None:
            raise WireError(f"device {device} must report through fog node {self.routes_via[device]}")
        if payload is None or payload.dtype != np.float32 or payload.size != self.w.numel() or n is None or n <= 0:
            raise WireError(f"an update is {self.w.numel()} float32 values, with a positive row count")
        update = torch.from_numpy(payload)
        if not verify(self.keys[device], header.get("signature"), device, round_no, n, weights_hash(update)):
            raise WireError(f"device {device}'s update is not signed with its key")
        self._accept(round_no, {device: {"n": n, "update": update, "verdict": None, "fog": None, "forged": False, "false_alarm": False}})
        return {"ok": True}, None

    def _fog_batch(self, header: dict, payload: np.ndarray | None) -> tuple[dict, None]:
        """A fog node's verdicts for its devices, with the updates that passed, or their aggregate.

        Anything malformed is refused outright (the node can send again). Anything well formed but
        wrong (a changed update, a false weight, a NaN aggregate) counts against the node this round.
        """
        fog = self._node(header, payload)
        mode = header.get("mode")
        round_no = _int(header.get("round"))
        if mode != self.forward:
            raise WireError(f"fog node {fog} forwards {mode}, but this server expects {self.forward}")
        size = self.w.numel()
        problems: list[str] = []
        masked = None
        if header.get("masked"):
            if not self.secure_agg or payload is None or payload.dtype != np.uint64 or payload.size != size:
                raise WireError(f"a masked update is {size} uint64 values, in a run with secure aggregation")
            masked, payload = payload, None
        if payload is not None and (payload.dtype != np.float32 or payload.size % size):
            raise WireError(f"updates are float32 vectors of {size} values")
        vectors = [] if payload is None else list(torch.from_numpy(payload).reshape(-1, size))
        items, missing = header.get("items"), header.get("missing", [])
        if not isinstance(items, list) or not isinstance(missing, list):
            raise WireError("a batch needs a list of items and a list of missing devices")
        with self._cv:
            if round_no != self.round or self.done:
                raise WireError(f"batch for round {round_no}, but round {self.round} is open")
            if fog in self.reported:
                raise WireError(f"fog node {fog} already reported round {round_no}")
            members = [d for d in self.devices if self.routes_via[d] == fog]
        named = [_int(i.get("device")) if isinstance(i, dict) else None for i in items] + [_int(d) for d in missing]
        if sorted(x for x in named if x is not None) != sorted(members) or len(named) != len(members):
            raise WireError(f"fog node {fog}'s batch must name each of its devices once: {members}")
        if mode == "updates" and sum(bool(i.get("forwarded")) for i in items) != len(vectors):
            raise WireError(f"fog node {fog} declared {sum(bool(i.get('forwarded')) for i in items)} forwarded updates but sent {len(vectors)}")
        arrived: dict[int, dict] = {_int(d): _missing_record(fog) for d in missing}
        expected_weight = 0.0
        vectors_left = iter(vectors)
        for item in items:
            device, n = _int(item.get("device")), _int(item.get("n"))
            try:
                verdict = GateVerdict(**item["verdict"])
            except (KeyError, TypeError) as exc:
                raise WireError(f"device {device}'s verdict is malformed") from exc
            update = next(vectors_left) if mode == "updates" and item.get("forwarded") else None
            signed = n is not None and verify(self.keys.get(device, ""), item.get("signature"), device, round_no, n, str(item.get("update_hash")))
            matches = update is None or weights_hash(update) == item.get("update_hash")
            # The node checks signatures on arrival and refuses bad ones, so a failure here is its doing.
            forged = (item.get("signature_ok", True) and not signed) or not matches
            false_alarm = not item.get("signature_ok", True) and signed
            if update is not None and not forged and not bool(torch.isfinite(update).all()) and verdict.passed:
                problems.append(f"passed device {device}'s update, which has NaN or infinite values")
                verdict = GateVerdict(0.0, 0.0, False, 0, "the update has NaN or infinite values (fog node passed it)")
            if item.get("included") and not forged:
                expected_weight += float(n or 0)
            arrived[device] = {"n": n or 0, "update": None if forged else update, "update_hash": item.get("update_hash"), "verdict": verdict, "fog": fog,
                               "fog_included": item.get("included"), "forged": forged, "false_alarm": false_alarm, "signature": item.get("signature")}
        aggregate = None
        weight = header.get("weight", 0.0)
        if mode == "aggregate":
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not np.isfinite(weight):
                raise WireError("the weight must be a number")
            if abs(float(weight) - expected_weight) > 1e-6 * max(1.0, expected_weight):
                problems.append(f"declared weight {weight}, but its included devices' signed row counts add up to {expected_weight}")
            if masked is not None:
                with self._cv:
                    if header.get("mask_key") != mask_fingerprint(self.peer_keys.get(fog, "")):
                        problems.append("masked with a key that is not its key for this round")
                aggregate = masked
            elif vectors:
                aggregate = vectors[0]
                if len(vectors) != 1 or not bool(torch.isfinite(aggregate).all()):
                    problems.append("its combined update is not one finite vector")
                    aggregate = None
            if self.secure_agg and masked is None and fog in self.peers and weight > 0:
                problems.append("did not mask its combined update")
        with self._cv:
            if round_no != self.round or fog in self.reported:
                if isinstance(round_no, int) and round_no < self.round:
                    self.late_fogs.add(fog)
                raise WireError(f"batch for round {round_no} arrived after the round closed")
            self.reported.add(fog)
            self.fog_problems[fog] = problems
            self.fog_traffic[fog] = {**(header.get("traffic") if isinstance(header.get("traffic"), dict) else {}), "devices": len(items)}
            if mode == "aggregate":
                self.fog_sums[fog] = (aggregate, float(weight))
        self._accept(round_no, arrived)
        return {"ok": True}, None

    def _fog_reference(self, header: dict, payload: np.ndarray) -> tuple[dict, np.ndarray | None]:
        """A fog node's median for this round. Once every node has sent one, each gets the median of them."""
        fog, round_no = self._node(header, payload), _int(header.get("round"))
        if not self.defence.cross_check:
            raise WireError(f"defence {self.cfg.defence} has no cross-node check")
        size = header.get("size")
        if payload is None or payload.dtype != np.float32 or payload.size != self.w.numel() or not np.isfinite(payload).all():
            raise WireError(f"a reference is {self.w.numel()} finite float32 values")
        if isinstance(size, bool) or not isinstance(size, (int, float)) or not np.isfinite(size) or size < 0:
            raise WireError("the reference size must be a finite number")
        with self._cv:
            if self.done:
                return {"done": True}, None
            if round_no != self.round:
                raise WireError(f"reference for round {round_no}, but round {self.round} is open")
            if fog not in self.references:  # a node asking again, after a wait, sends the same median
                if self.reference is not None:
                    raise WireError("the reference for this round was settled without this node (it was late)")
                self.references[fog] = (torch.from_numpy(payload), float(size))
                if len(self.references) == len(self.active_fogs):
                    self._settle_reference()
                elif self._expected_in(set(self.references)):
                    self._grace.setdefault("reference", time.monotonic() + self._grace_for(set(self.references)))
            self._cv.wait_for(lambda: self.reference is not None or self.done, timeout=POLL_SECONDS)
            if self.done:
                return {"done": True}, None
            if self.reference is None:
                return {"wait": True}, None
            return {"ready": True, "size": self.reference[1]}, self.reference[0].numpy()

    def _settle_reference(self) -> None:
        names = sorted(self.references)
        self.reference = cross_reference([self.references[f][0] for f in names], [self.references[f][1] for f in names])
        self._cv.notify_all()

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
        for fog in self.active_fogs:
            present = [d for d in self.devices if self.routes_via[d] == fog and not self.inbox[d].get("missing")]
            absent = [d for d in self.devices if self.routes_via[d] == fog and self.inbox[d].get("missing")]
            members = present
            silent = fog not in self.reported  # the node sent nothing before the deadline
            problems = list(self.fog_problems.get(fog, []))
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
            passed = not silent and not problems and not wrong and not missing and not forged and not false_alarms and (combined is None or combined.passed)
            before = self.fog_reputation[fog]
            self.fog_reputation[fog] = max(REP_FLOOR, min(REP_CAP, before + (REP_GAIN if passed else -REP_LOSS)))
            # Masked updates arrive as one sum, so a node can only be left out from the next round's pairing.
            if self.forward == "aggregate" and not self.secure_agg and (not passed or before < REP_PROBATION):
                left_out.add(fog)
            report[fog] = {
                "checked": checked, "wrong": wrong, "missing": missing, "forged": forged, "false_alarms": false_alarms, "passed": passed,
                "silent": silent, "problems": problems, "devices_absent": absent, "median_cosine": None, "crowded": False,
                "aggregate_cosine": None if combined is None else combined.cosine, "aggregate_passed": None if combined is None else combined.passed,
                "rep_before": before, "reputation": self.fog_reputation[fog], "left_out": fog in left_out,
            }
            if recheck and fog in self.references:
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
        live = {}
        if header.get("live"):  # cached briefly, so a flood of requests here is not passed on to every node
            at, cached = self._live
            if time.monotonic() - at > LIVE_CACHE_SECONDS:
                cached = self._live_fogs()
                self._live = (time.monotonic(), cached)
            live = cached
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
            self.inbox.update({d: item for d, item in arrived.items() if d in self.stats})
            if len(self.inbox) < len(self.devices) and self.active_fogs and self._expected_in(self.reported):
                self._grace.setdefault("round", time.monotonic() + self._grace_for(self.reported))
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
        direct = [d for d in self.devices if self.inbox[d]["verdict"] is None and not self.inbox[d].get("missing")]
        if direct:
            stack = torch.stack([self.inbox[d]["update"] for d in direct])
            for d, v in zip(direct, score_updates(stack, self.cfg.cos_min, self.cfg.ratio_max)):
                if not self.defence.gate:
                    v = GateVerdict(v.cosine, v.norm_ratio, True, max(v.score, SCORE_PASS), "gate disabled")
                self.inbox[d]["verdict"] = v
                self.inbox[d]["update_hash"] = weights_hash(self.inbox[d]["update"])
        left_out = self._check_fogs(round_no) if self.topology.fogs else set()
        outside_sum: set[str] = set()
        step = None
        if self.secure_agg:  # nodes outside this round's pairing contribute nothing to the masked sum
            outside_sum = {f for f in self.active_fogs if f not in self.peers}
            self.secure_note = self._secure_sum_problem()
            if not self.secure_note:
                step, self.secure_note = self._masked_step()
            if self.secure_note:
                outside_sum = set(self.active_fogs)

        kept, sizes = [], []
        rejected = 0
        absent = []
        for d in self.devices:
            item = self.inbox[d]
            if item.get("missing"):
                absent.append(d)  # no update, no verdict, nothing on the ledger: the device just was not there
                self.records.append({"round": round_no, "client": d, "fog": item["fog"], "missing": True, "cosine": None, "norm_ratio": None, "score": None,
                                     "gate_passed": False, "on_probation": False, "included": False, "reason": "no update arrived before the round's deadline",
                                     "update_hash": None, "record_hash": None, "rep_before": self.ledger.reputation(d), "rep_after": self.ledger.reputation(d)})
                continue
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
            elif included and item["fog"] in outside_sum:
                included = False
                reason = f"passed, but fog node {item['fog']}'s share was not in this round's secure sum ({self.secure_note or 'node outside the pairing'})"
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
            if step is not None:
                mean = dataclasses.replace(self.defence, agg="mean")
                self.w = apply_round(self.w, step.unsqueeze(0), [0], torch.tensor([1.0]), mean, 0, 0)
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
        self._log_round(round_no, accepted, rejected, absent)
        self.missed = {f for f in self.active_fogs if f not in self.reported}
        for f in self.active_fogs:
            self.missed_streak[f] = self.missed_streak.get(f, 0) + 1 if f in self.missed else 0
        self.late_fogs -= self.reported
        self.inbox = {}
        self.fog_sums = {}
        self.references = {}
        self.reference = None
        self.reported = set()
        self.fog_problems = {}
        self.probation = [d for d in self.devices if self.defence.reputation and self.ledger.reputation(d) < REP_PROBATION]
        if round_no >= self.cfg.rounds:
            self.done = True
        else:
            self.round += 1
            self._open_round()
        self._cv.notify_all()

    def _secure_sum_problem(self) -> str | None:
        """Why this round's masked sum cannot be used, if it cannot. Every node in the pairing must have
        sent a share, with the right key and a weight that matches its devices' signed row counts;
        otherwise the masks do not cancel, or a share cannot be trusted, and the round adds nothing."""
        if not self.peers:
            return "no fog node in the pairing"
        missing = [f for f in self.peers if self.fog_sums.get(f, (None, 0))[0] is None and f not in self.reported]
        if missing:
            return f"fog nodes {missing} sent no share, so the masks cannot cancel"
        bad = [f for f in self.peers if self.fog_problems.get(f)]
        if bad:
            return f"fog nodes {bad} sent a share that failed the server's checks"
        unmasked = [f for f in self.peers if self.fog_sums.get(f, (None, 0))[0] is None]
        if unmasked:
            return f"fog nodes {unmasked} sent no masked share"
        return None

    def _masked_step(self) -> tuple[torch.Tensor | None, str | None]:
        """Secure aggregation: add up the masked shares; the masks cancel and leave the weighted sum.
        Returns the step, or why the sum cannot be used."""
        total_weight = sum(self.fog_sums[f][1] for f in self.peers)
        if total_weight <= 0:
            return None, None
        step = unmask_sum([self.fog_sums[f][0] for f in self.peers]) / total_weight
        limit = self.cfg.ratio_max * self.reference[1] if self.reference is not None else None
        if not np.isfinite(step).all() or (limit is not None and float(np.linalg.norm(step)) > limit):
            # A share that was not what its node claimed: the sum shows it, but not whose it was.
            return None, "the unmasked sum was not a plausible update (NaN, or larger than any honest update), so it was not used"
        return torch.from_numpy(step.astype(np.float32)), None

    def _log_round(self, round_no: int, accepted: int, rejected: int, absent: list[int] | None = None) -> None:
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
            "accepted": accepted, "rejected": rejected, "devices": len(self.devices), "absent": absent or [],
            **({"secure_sum": self.secure_note or "used"} if self.secure_agg else {}),
            "server": {**server, **process_stats()}, "fog": fogs,
            **({"fog_checks": self.fog_checks} if self.topology.fogs else {}),
        })
        self._round_started = now

    # Running ------------------------------------------------------------------------------------

    def _watch(self) -> None:
        """Deadlines: registration, the cross-node reference, and the round itself."""
        while not self._stop.wait(0.25):
            with self._cv:
                if self.done:
                    return
                now = time.monotonic()
                try:
                    if self.round == 0:
                        if self._first_registration and self.stats and now - self._first_registration > self.round_timeout:
                            self._agree_scale()
                        continue
                    waited = now - self._round_opened
                    if self.defence.cross_check and self.reference is None and self.references and (waited > self.round_timeout or now > self._grace.get("reference", now + 1)):
                        self._settle_reference()  # go on with the nodes that sent theirs
                    if waited > 1.5 * self.round_timeout or now > self._grace.get("round", now + 1):
                        for d in self.devices:
                            if d not in self.inbox:
                                self.inbox[d] = _missing_record(self.routes_via[d])
                        self._close_round()
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
                    self.done = True
                    self._cv.notify_all()

    def start(self) -> "AggregationServer":
        self.endpoint.start()
        threading.Thread(target=self._watch, daemon=True).start()
        return self

    def close(self) -> None:
        self._stop.set()
        self.endpoint.close()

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
                "dropped": list(self.dropped),
                "secure_agg": self.secure_agg,
            }


def _int(value) -> int | None:
    """An integer from a message, or None. Booleans and fractions are not integers here."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.lstrip("-").isdigit():
        return int(value)
    return None
