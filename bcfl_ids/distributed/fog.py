"""A fog node as its own process: it sits between its devices and the server.

It does three jobs for the server:
- Hands out each round's global model and the feature scale to its devices, fetching each from the
  server once, so the server sends one copy per fog node instead of one per device.
- Gates its devices' updates close to where they came from: against its own group's median, or, with
  the cross-node check ("fog_cross"), against the median of every fog node's median, which it gets
  from the server after sending its own. Attackers who crowd onto one node control that node's
  median, but not the median across nodes.
- Forwards the result as one batch: a verdict for every device plus either the updates that passed
  ("updates") or one combined update ("aggregate"). Updates the server will not receive are put in
  the shared update store from here, so an auditor can still fetch every update by its hash.

Every update arrives signed by its device. The node checks the signature on arrival (an update that
fails is rejected, and the server can confirm that), and passes the signature on, so the server can
tell whether anything changed the update after the device sent it. With secure aggregation, the node
masks its combined update so that the server learns only the sum across nodes (see security.py).

The node is careful with what devices send: an update must be for the open round, the right size,
and carry its device's valid signature, or it is refused at the door (so a stranger cannot use up a
device's slot). A round closes when every device has reported, or `round_timeout / 2` seconds after
the first one did, without the devices that did not. Everything the node sends the server is signed
with the node's own key.

It is also the intrusion detector at the edge. As its devices' gateway it sees their traffic, so it
classifies each record that reaches /traffic with the latest global model, as it arrives, and keeps
live counts of flows, alerts and attack families.
"""
from __future__ import annotations

import sys
import threading
import time
import traceback

import numpy as np
import torch

from ..config import BENIGN, CLASSES, DEFENCES, SCORE_PASS
from ..defences import GateVerdict, aggregate, group_reference, is_included, score_against, score_updates
from ..model import Detector, load_flat
from ..simulator import update_bytes, weights_hash
from .security import MaskingKey, SigningKey, mask, mask_fingerprint, verify
from .wire import Endpoint, WireError, post, process_stats

ROUND_TIMEOUT = 600.0
ROUND_WAIT_SECONDS = 25.0  # how long a device's request for the next round waits here before it asks again

# A dishonest fog node, to test the server's checks on fog nodes. Nothing here is used unless asked for.
#   pass_all: reports every update as passing, so attackers' updates go on as if they were clean.
#   flip:     reverses and amplifies what it sends on (its median, the updates or the aggregate).
FOG_ATTACKS = ("pass_all", "flip")


class FogNode:
    def __init__(self, name: str, devices: list[int], server_url: str, cos_min: float, ratio_max: float, store=None, host: str = "127.0.0.1", port: int = 0, forward: str = "updates", misbehave: str | None = None,
                 node_key: SigningKey | None = None, round_timeout: float = ROUND_TIMEOUT) -> None:
        if misbehave is not None and misbehave not in FOG_ATTACKS:
            raise ValueError(f"misbehave must be one of {FOG_ATTACKS}")
        self.name = name
        self.misbehave = misbehave
        self.devices = sorted(devices)
        self.server_url = server_url
        self.cos_min = cos_min
        self.ratio_max = ratio_max
        self.store = store
        self.forward = forward
        self.pending: dict[int, dict[int, dict]] = {}  # round -> device -> update (only the open round)
        self.closed_through = 0  # rounds up to this one are closed here
        self.absent_last: set[int] = set()  # devices that did not report in the last round closed here
        self.absent_streak: dict[int, int] = {}  # rounds in a row each device has not reported
        self.tried_late: set[int] = set()  # devices that sent an update after its round closed: alive, but slow
        self.round_timeout = round_timeout
        self.node_key = node_key or SigningKey()
        self._signer = (name, self.node_key)
        self.refused = 0  # updates refused at the door
        self.forwarded_bytes = 0
        self.fetched_bytes = 0  # models and scale fetched from the server
        self.held_back = 0  # updates not sent on to the server: rejected ones, or all of them when aggregating
        self.rejected = 0  # updates that failed this node's gate
        self.gate_seconds = 0.0
        self.reference_seconds = 0.0  # waiting for the other fog nodes' medians (cross-node check)
        self.rounds_done = 0
        self.error: str | None = None
        self.detect = {"flows": 0, "alerts": 0, "labelled": 0, "correct": 0, "by_class": [0] * len(CLASSES), "infer_seconds": 0.0, "model_round": 0}
        self._model = Detector()
        self._model_round = 0
        self._detect_lock = threading.Lock()
        self._round: tuple[dict, np.ndarray] | None = None  # latest round announcement, cached
        self._detect_with: tuple[int, np.ndarray] | None = None  # (model version, weights) for detection
        self._done: dict | None = None  # the server's word that the run is over
        self._scale: tuple[dict, np.ndarray] | None = None
        self._device_keys: dict[int, str] | None = None  # the public keys its devices registered
        self._mask_key = MaskingKey()
        self.bad_signatures = 0
        self.mask_seconds = 0.0
        self._lock = threading.Lock()
        self._fetch_lock = threading.Lock()
        self._round_cv = threading.Condition()  # devices waiting for the next round wait on this together
        self._round_fetching = False  # one request at a time goes to the server for the next round
        self._send_lock = threading.Lock()
        routes = {"/update": self._update, "/round": self._next_round, "/scale": self._get_scale, "/status": self._status, "/traffic": self._traffic}
        self.endpoint = Endpoint(routes, host, port)

    # Model distribution ------------------------------------------------------------------------

    def _fetch(self, path: str, header: dict) -> tuple[dict, np.ndarray | None]:
        reply, payload = post(self.server_url, path, header)
        self.fetched_bytes += 0 if payload is None else payload.nbytes
        return reply, payload

    def _next_round(self, header: dict, payload) -> tuple[dict, np.ndarray | None]:
        """A device asks for the round after `after`. Only one request per round reaches the server."""
        after = header.get("after", 0)
        if isinstance(after, bool) or not isinstance(after, int):
            raise WireError("after must be a round number")
        cached = self._round
        if cached and cached[0].get("round", 0) > after:
            return cached
        if self._done is not None:
            return self._done, None
        if after > (cached[0]["round"] if cached else 0):
            # Asking past the round this node knows: check without waiting, so a device asking for a
            # far-off round cannot hold up every other device's request behind its own.
            reply, _ = self._fetch("/round", {"after": after, "fog": self.name, "peek": True})
            if reply.get("wait") and after > reply.get("current", after):
                return {"wait": True}, None
        # One request goes to the server; every other device waits for its answer here. Each device
        # asking the server in turn would queue them for up to POLL_SECONDS each, and the last in line
        # would time out and reconnect, again and again.
        deadline = time.monotonic() + ROUND_WAIT_SECONDS
        with self._round_cv:
            while True:
                cached = self._round
                if cached and cached[0].get("round", 0) > after:
                    return cached
                if self._done is not None:
                    return self._done, None
                if not self._round_fetching:
                    self._round_fetching = True
                    break
                left = deadline - time.monotonic()
                if left <= 0:
                    return {"wait": True}, None  # the device asks again
                self._round_cv.wait(left)
        try:
            reply, weights = self._fetch("/round", {"after": after, "fog": self.name})
        finally:
            with self._round_cv:
                self._round_fetching = False
                self._round_cv.notify_all()
        with self._round_cv:
            if "round" in reply:
                self._round = (reply, weights)
                self._detect_with = (int(reply["round"]), weights)
            elif reply.get("done"):
                self._done = reply  # every later request gets this, without asking the server again
                if weights is not None:
                    self._detect_with = (int(reply["final_round"]) + 1, weights)  # the trained model
                weights = None
            self._round_cv.notify_all()
        return reply, weights

    def _fetch_final(self, last_round: int) -> None:
        try:
            self._next_round({"after": last_round}, None)
        except WireError:
            pass  # the server has already gone; detection keeps the last announced model

    def _get_scale(self, header: dict, payload) -> tuple[dict, np.ndarray | None]:
        if self._scale:
            return self._scale
        with self._fetch_lock:
            if self._scale:
                return self._scale
            reply, data = self._fetch("/scale", {"fog": self.name})
            if data is not None and (data.dtype != np.float64 or not np.isfinite(data).all()):
                raise WireError("the server sent a scale that is not finite float64 values")
            if reply.get("ready"):
                self._scale = (reply, data)
            return reply, data

    # Gating --------------------------------------------------------------------------------------

    def _status(self, header: dict, payload) -> tuple[dict, None]:
        return {"fog": self.name, "devices": len(self.devices), "forward": self.forward, "error": self.error, "refused": self.refused, "traffic": self.traffic()}, None

    def traffic(self) -> dict:
        with self._detect_lock:
            detect = {**self.detect, "by_class": list(self.detect["by_class"]), "infer_seconds": round(self.detect["infer_seconds"], 6)}
        return {
            **self.endpoint.traffic(), "forwarded_bytes": self.forwarded_bytes, "fetched_bytes": self.fetched_bytes,
            "held_back": self.held_back, "rejected": self.rejected, "gate_seconds": round(self.gate_seconds, 6),
            "reference_seconds": round(self.reference_seconds, 6), "rounds": self.rounds_done,
            "bad_signatures": self.bad_signatures, "mask_seconds": round(self.mask_seconds, 6),
            "detect": detect, **process_stats(),
        }

    # Detection ---------------------------------------------------------------------------------

    def _traffic(self, header: dict, payload: np.ndarray) -> tuple[dict, None]:
        """Records of traffic passing through this gateway, classified on arrival with the latest model.

        Labels, when sent, come from the dataset and are used only to count correct verdicts.
        """
        device = header.get("device")
        if device not in self.devices:
            raise WireError(f"fog node {self.name} does not serve device {device}")
        current, scale = self._detect_with, self._scale
        if current is None or scale is None:
            return {"ready": False}, None
        width = len(scale[1]) // 2
        if payload is None or payload.size % width or payload.size == 0:
            raise WireError(f"traffic records are rows of {width} values")
        x = np.nan_to_num(payload.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0).reshape(-1, width)
        labels = header.get("labels")
        if labels is not None and (not isinstance(labels, list) or len(labels) != len(x)):
            raise WireError("labels, if sent, must be one per record")
        mean, std = np.split(scale[1], 2)
        started = time.perf_counter()
        with self._detect_lock:
            round_no = current[0]
            if round_no != self._model_round:
                load_flat(self._model, torch.from_numpy(current[1].astype(np.float32)))
                self._model_round = round_no
            with torch.no_grad():
                pred = self._model(torch.from_numpy(np.clip((x - mean) / std, -10, 10).astype(np.float32))).argmax(1).numpy()
            d = self.detect
            d["flows"] += len(pred)
            d["alerts"] += int((pred != BENIGN).sum())
            for cls, count in zip(*np.unique(pred, return_counts=True)):
                d["by_class"][int(cls)] += int(count)
            if labels is not None:
                d["labelled"] += len(labels)
                d["correct"] += int(((np.asarray(labels) != BENIGN) == (pred != BENIGN)).sum())
            d["infer_seconds"] += time.perf_counter() - started
            d["model_round"] = round_no
        return {"ok": True, "alerts": int((pred != BENIGN).sum()), "model_round": round_no}, None

    def _keys(self) -> dict[int, str]:
        """The public keys of this node's devices, from the server, once all have registered."""
        if self._device_keys is None:
            with self._fetch_lock:
                while self._device_keys is None:
                    reply, _ = self._fetch("/keys", {"fog": self.name})
                    if reply.get("done"):
                        raise WireError("the run ended before the devices registered")
                    if reply.get("ready"):
                        self._device_keys = {int(d): k for d, k in reply["keys"].items()}
        return self._device_keys

    def _refuse(self, reason: str) -> None:
        self.refused += 1
        raise WireError(reason)

    def _open_round(self) -> int:
        """The round open now, asking the server (without waiting) if this node has not heard of it."""
        known = self._round[0]["round"] if self._round else 0
        if known > self.closed_through:
            return known
        reply, weights = self._fetch("/round", {"after": self.closed_through, "fog": self.name, "peek": True})
        if "round" not in reply:
            return 0
        with self._fetch_lock:
            if not self._round or self._round[0]["round"] < reply["round"]:
                self._round = (reply, weights)
                self._detect_with = (int(reply["round"]), weights)
        return int(reply["round"])

    def _update(self, header: dict, payload: np.ndarray) -> tuple[dict, None]:
        device, round_no, n = header.get("device"), header.get("round"), header.get("n")
        if device not in self.devices:
            self._refuse(f"fog node {self.name} does not serve device {device}")
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (round_no, n)) or n <= 0:
            self._refuse("round and row count must be whole numbers")
        if round_no <= self.closed_through or round_no != self._open_round():
            if round_no <= self.closed_through:
                with self._lock:
                    self.tried_late.add(device)
            self._refuse(f"round {round_no} is not open")
        size = len(self._round[1])
        if payload is None or payload.dtype != np.float32 or payload.size != size:
            self._refuse(f"an update is {size} float32 values")
        update = torch.from_numpy(payload)
        if not verify(self._keys().get(device, ""), header.get("signature"), device, round_no, n, weights_hash(update)):
            # Refused at the door and not stored, so whoever sent it cannot use up the device's slot.
            self.bad_signatures += 1
            self._refuse(f"the update is not signed with device {device}'s key")
        with self._lock:
            if round_no <= self.closed_through:
                self._refuse(f"round {round_no} closed while the update was checked")
            first = round_no not in self.pending
            box = self.pending.setdefault(round_no, {})
            if device in box:
                self._refuse(f"device {device} already sent an update for round {round_no}")
            box[device] = {"n": n, "update": update, "signature": header.get("signature"), "signed": True}
            ready = len(box) == len(self.devices)
            # Everyone who reported last round is in: the absentees get a short grace, not the full wait.
            grace = not ready and set(self.devices) - self.absent_last <= set(box) and device not in self.absent_last
            if grace:
                # A device that missed only the last round, or that answered late, may be back; one silent
                # for longer is presumed gone, and the round closes at once. It rejoins whenever it is in time.
                hopeful = [d for d in self.devices if d not in box and (self.absent_streak.get(d, 0) <= 1 or d in self.tried_late)]
                grace_seconds = max(0.5, min(5.0, 0.05 * self.round_timeout)) if hopeful else 0.0
            if ready:
                self._take(round_no)
        if first and not ready:
            self._timer(self.round_timeout / 2, round_no)
        if grace:
            self._timer(grace_seconds, round_no)
        if ready:
            # In the background, so the device is not held up while this node waits for the others.
            threading.Thread(target=self._close_round, args=(round_no, box), daemon=True).start()
        return {"ok": True, "fog": self.name}, None

    def _timer(self, seconds: float, round_no: int) -> None:
        timer = threading.Timer(seconds, self._deadline, args=(round_no,))
        timer.daemon = True
        timer.start()

    def _take(self, round_no: int) -> dict:
        """Close the round here (call with the lock held). Later updates for it are refused."""
        self.closed_through = max(self.closed_through, round_no)
        box = self.pending.pop(round_no, {})
        self.absent_last = set(self.devices) - set(box)
        for d in self.devices:
            self.absent_streak[d] = self.absent_streak.get(d, 0) + 1 if d in self.absent_last else 0
        self.tried_late -= set(box)
        return box

    def _deadline(self, round_no: int) -> None:
        """Some devices did not report in time: go on with those that did."""
        with self._lock:
            if round_no not in self.pending:
                return
            box = self._take(round_no)
        self._close_round(round_no, box)

    def _close_round(self, round_no: int, box: dict[int, dict]) -> None:
        try:
            self._gate_and_forward(round_no, box)
        except Exception as exc:  # the server notices the missing batch; this says why
            self.error = f"round {round_no}: {type(exc).__name__}: {exc}"
            traceback.print_exc(file=sys.stderr)

    def _agree_reference(self, round_no: int, median: torch.Tensor, size: float) -> tuple[torch.Tensor, float]:
        """Send this node's median to the server and get back the median across all fog nodes."""
        started = time.perf_counter()
        sent = median.numpy()
        while True:
            reply, payload = post(self.server_url, "/fog_reference", {"fog": self.name, "round": round_no, "size": size}, sent, signer=self._signer)
            self.forwarded_bytes += sent.nbytes
            if reply.get("ready"):
                self.fetched_bytes += payload.nbytes
                self.reference_seconds += time.perf_counter() - started
                return torch.from_numpy(payload.astype(np.float32)), float(reply["size"])
            if reply.get("done"):
                raise WireError("the run ended before the fog nodes agreed a reference")

    def _gate_and_forward(self, round_no: int, box: dict[int, dict]) -> None:
        started = time.perf_counter()
        present = [d for d in self.devices if d in box]  # after a deadline, only the devices that reported
        missing = [d for d in self.devices if d not in box]
        stack = torch.stack([box[d]["update"] for d in present])
        announcement = self._round[0] if self._round and self._round[0].get("round") == round_no else {}
        if not announcement:  # no device asked this node for the round (it asked elsewhere): ask the server
            reply, _ = self._next_round({"after": round_no - 1}, None)
            announcement = reply if reply.get("round") == round_no else {}
        if self.forward == "aggregate" and not announcement:
            raise WireError(f"fog node {self.name} has no announcement for round {round_no}")
        probation = set(announcement.get("probation", []))
        defence = DEFENCES[announcement["defence"]] if announcement else None
        flip = self.misbehave == "flip"
        if defence is not None and defence.cross_check:
            median, size = group_reference(stack)
            waited = self.reference_seconds
            reference, reference_size = self._agree_reference(round_no, -3.0 * median if flip else median, size)
            started += self.reference_seconds - waited  # time spent waiting is not gating time
            verdicts = score_against(stack, reference, reference_size, self.cos_min, self.ratio_max)
        else:
            verdicts = score_updates(stack, self.cos_min, self.ratio_max)
        if self.misbehave == "pass_all":
            verdicts = [v if v.passed else GateVerdict(v.cosine, v.norm_ratio, True, SCORE_PASS, "within limits") for v in verdicts]
        for i, d in enumerate(present):
            if not box[d]["signed"]:  # not from the device it claims to be from, or changed on the way here
                self.bad_signatures += 1
                verdicts[i] = GateVerdict(verdicts[i].cosine, verdicts[i].norm_ratio, False, min(verdicts[i].score, SCORE_PASS - 1), "the update's signature does not verify")

        items, passing, included_rows = [], [], []
        for i, (d, v) in enumerate(zip(present, verdicts)):
            update = box[d]["update"]
            if flip and self.forward == "updates":
                update = -3.0 * update
            self.rejected += not v.passed
            item = {"device": d, "n": box[d]["n"], "verdict": v.to_dict(), "update_hash": weights_hash(update), "forwarded": False,
                    "signature": box[d]["signature"], "signature_ok": box[d]["signed"]}
            if self.forward == "updates":
                item["forwarded"] = v.passed
                if v.passed:
                    passing.append(update.numpy())
            else:
                rep_before = 0 if d in probation else 100  # only whether the device is on probation matters
                item["included"] = is_included(v, defence, rep_before)
                if item["included"]:
                    included_rows.append(i)
            if not item["forwarded"]:
                self.held_back += 1
                if self.store is not None:
                    self.store.put(update_bytes(update))
            items.append(item)

        header = {"fog": self.name, "round": round_no, "mode": self.forward, "items": items, "missing": missing}
        if self.forward == "updates":
            payload = np.concatenate(passing) if passing else None
        else:
            payload, weight = None, 0.0
            if included_rows:
                sizes = torch.tensor([float(box[present[i]]["n"]) for i in included_rows])
                n = len(included_rows)
                trim = max(int(announcement["trim"]), n * int(announcement["trim"]) // 9)
                combined = aggregate(stack[included_rows], sizes, defence.agg, trim, int(announcement["krum_f"]))
                payload = (-3.0 * combined if flip else combined).numpy()
                weight = float(sizes.sum())
            header["weight"] = weight
            if announcement.get("secure"):
                payload = self._masked(round_no, announcement["peers"], announcement.get("peer_keys", {}), payload, weight, stack.shape[1])
                header["masked"] = payload is not None
                header["mask_key"] = mask_fingerprint(self._mask_key.public_hex())
        self.gate_seconds += time.perf_counter() - started
        self.rounds_done += 1
        self.forwarded_bytes += 0 if payload is None else payload.nbytes
        header["traffic"] = self.traffic()
        with self._send_lock:  # one batch at a time, in round order
            post(self.server_url, "/fog_batch", header, payload, signer=self._signer)
        if announcement and round_no >= int(announcement.get("rounds", 0)):
            # After the last round, fetch the trained model for detection, whatever the devices do.
            threading.Thread(target=self._fetch_final, args=(round_no,), daemon=True).start()

    def _masked(self, round_no: int, peers: list[str], peer_keys: dict[str, str], combined: np.ndarray | None, weight: float, size: int) -> np.ndarray | None:
        """Secure aggregation: weight x combined update, plus this node's pairwise masks.

        A node in the pairing sends its share even with nothing to add (all zeros), or the masks of
        the others would not cancel. A node left out of the pairing sends nothing.
        """
        if self.name not in peers:
            return None
        started = time.perf_counter()
        if peer_keys.get(self.name) != self._mask_key.public_hex():
            return None  # the pairing for this round has an older key of ours (we restarted): sit this one out
        values = np.zeros(size) if combined is None else weight * combined.astype(np.float64)
        masked = mask(values, self.name, self._mask_key, {p: peer_keys[p] for p in peers}, round_no)
        self.mask_seconds += time.perf_counter() - started
        return masked

    def _hello(self) -> None:
        """Tell the server this node's address and masking key, signed with its node key."""
        try:
            header = {"fog": self.name, "url": self.endpoint.url, "mask_key": self._mask_key.public_hex(), "node_key": self.node_key.public_hex()}
            post(self.server_url, "/fog_hello", header, signer=self._signer, wait_for=120)
        except WireError as exc:
            self.error = f"could not introduce itself to the server: {exc}"

    def start(self) -> "FogNode":
        self.endpoint.start()
        threading.Thread(target=self._hello, daemon=True).start()
        return self

    def close(self) -> None:
        self.endpoint.close()
