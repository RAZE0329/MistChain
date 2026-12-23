"""Server-side trust gate and aggregation rules, all operating on flat update vectors."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from .config import FOG_OF, REP_PROBATION, SCORE_PASS, Defence


@dataclass
class GateVerdict:
    cosine: float
    norm_ratio: float
    passed: bool
    score: int
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def quality_score(cos: float, ratio: float, cos_min: float, ratio_max: float) -> tuple[int, bool, str]:
    """Map the two checks to 0-100: a pass is always at or above SCORE_PASS, a fail always below it."""
    cos_ok = cos >= cos_min
    ratio_ok = ratio <= ratio_max
    if cos_ok and ratio_ok:
        cos_margin = (cos - cos_min) / max(1e-9, 1.0 - cos_min)
        ratio_margin = (ratio_max - ratio) / max(1e-9, ratio_max)
        margin = max(0.0, min(1.0, cos_margin, ratio_margin))
        return SCORE_PASS + int(round(margin * (100 - SCORE_PASS))), True, "within limits"
    reasons = []
    if not cos_ok:
        reasons.append(f"direction disagrees with the majority (cosine {cos:.3f} < {cos_min})")
    if not ratio_ok:
        reasons.append(f"update too large (norm ratio {ratio:.2f} > {ratio_max})")
    cos_miss = max(0.0, (cos_min - cos) / max(1e-9, 1.0 + cos_min))
    ratio_miss = max(0.0, (ratio - ratio_max) / max(1e-9, ratio_max))
    miss = min(1.0, max(cos_miss, ratio_miss))
    return int(round((SCORE_PASS - 1) * (1.0 - miss))), False, "; ".join(reasons)


def _verdicts(cosines: torch.Tensor, ratios: torch.Tensor, cos_min: float, ratio_max: float) -> list[GateVerdict]:
    verdicts = []
    for cos, ratio in zip(cosines.tolist(), ratios.tolist()):
        score, passed, reason = quality_score(cos, ratio, cos_min, ratio_max)
        verdicts.append(GateVerdict(round(cos, 6), round(ratio, 6), passed, score, reason))
    return verdicts


BROKEN = "the update has NaN or infinite values"


def _finite_only(updates: torch.Tensor, score) -> list[GateVerdict] | None:
    """If any update has NaN or infinite values, fail it on its own and score the rest without it.

    One such update would otherwise turn the median, and so every other device's check, into NaN.
    Returns None when every update is finite, so the usual path runs unchanged.
    """
    finite = torch.isfinite(updates).all(dim=1)
    if bool(finite.all()):
        return None
    good = finite.nonzero().flatten().tolist()
    scored = iter(score(updates[good]) if good else [])
    return [next(scored) if ok else GateVerdict(0.0, 0.0, False, 0, BROKEN) for ok in finite.tolist()]


def score_updates(updates: torch.Tensor, cos_min: float, ratio_max: float) -> list[GateVerdict]:
    """Check each update's direction against the median update, and its size against the median size."""
    broken = _finite_only(updates, lambda u: score_updates(u, cos_min, ratio_max))
    if broken is not None:
        return broken
    median = updates.median(dim=0).values
    norms = updates.norm(dim=1).clamp_min(1e-12)
    cosines = (updates @ median) / (norms * median.norm().clamp_min(1e-12))
    # Relative to the typical update size. Using the norm of the median vector instead lets
    # colluding attackers shrink that vector, which makes honest updates look too large.
    ratios = norms / norms.median().clamp_min(1e-12)
    return _verdicts(cosines, ratios, cos_min, ratio_max)


def group_reference(updates: torch.Tensor) -> tuple[torch.Tensor, float]:
    """What one fog node shares for the cross-node check: its devices' median update and median size."""
    finite = torch.isfinite(updates).all(dim=1)
    if not bool(finite.all()):
        updates = updates[finite] if bool(finite.any()) else torch.zeros_like(updates[:1])
    return updates.median(dim=0).values, float(updates.norm(dim=1).median())


def cross_reference(medians: list[torch.Tensor], sizes: list[float]) -> tuple[torch.Tensor, float]:
    """The median of the fog nodes' medians, and of their median sizes.

    A node whose devices are mostly attackers has a poisoned median, but it is one node out of several,
    so it cannot move the median of the nodes' medians while most nodes have an honest majority.
    """
    return torch.stack(medians).median(dim=0).values, float(torch.tensor(sizes, dtype=torch.float64).median())


def score_against(updates: torch.Tensor, reference: torch.Tensor, reference_size: float, cos_min: float, ratio_max: float) -> list[GateVerdict]:
    """The same two checks as score_updates, against a reference agreed across fog nodes."""
    broken = _finite_only(updates, lambda u: score_against(u, reference, reference_size, cos_min, ratio_max))
    if broken is not None:
        return broken
    norms = updates.norm(dim=1).clamp_min(1e-12)
    cosines = (updates @ reference) / (norms * reference.norm().clamp_min(1e-12))
    ratios = norms / max(reference_size, 1e-12)
    return _verdicts(cosines, ratios, cos_min, ratio_max)


def gate_round(updates: torch.Tensor, devices: list[int], defence: Defence, cos_min: float, ratio_max: float, fog_of: dict[int, str] | None = None) -> list[GateVerdict]:
    """One round's verdicts, in device order. The simulator and the auditor both decide with this."""
    if defence.fog:
        fog_of = fog_of or FOG_OF
        groups = {fog: [i for i, d in enumerate(devices) if fog_of[d] == fog] for fog in sorted({fog_of[d] for d in devices})}
        verdicts: dict[int, GateVerdict] = {}
        if defence.cross_check:
            refs = [group_reference(updates[members]) for members in groups.values()]
            reference, size = cross_reference([r[0] for r in refs], [r[1] for r in refs])
            for members in groups.values():
                verdicts.update(zip(members, score_against(updates[members], reference, size, cos_min, ratio_max)))
        else:
            for members in groups.values():
                verdicts.update(zip(members, score_updates(updates[members], cos_min, ratio_max)))
        ordered = [verdicts[i] for i in range(len(devices))]
    else:
        ordered = score_updates(updates, cos_min, ratio_max)
    if not defence.gate:
        # Without a gate the verdicts are still logged, but nothing is rejected.
        return [GateVerdict(v.cosine, v.norm_ratio, True, max(v.score, SCORE_PASS), "gate disabled") for v in ordered]
    return ordered


def is_included(verdict: GateVerdict, defence: Defence, rep_before: int) -> bool:
    return verdict.passed and not (defence.reputation and rep_before < REP_PROBATION)


def apply_round(w: torch.Tensor, updates: torch.Tensor, keep: list[int], sizes: torch.Tensor, defence: Defence, trim: int, krum_f: int) -> torch.Tensor:
    """The next global model. If every update failed, the model stays where it is."""
    step = aggregate(updates[keep], sizes[keep], defence.agg, trim, krum_f) if keep else torch.zeros_like(w)
    w = w + step
    if not torch.isfinite(w).all():  # A diverged model is a failed defence, not a crash.
        w = torch.nan_to_num(w, nan=0.0, posinf=1e6, neginf=-1e6).clamp(-1e6, 1e6)
    return w


def weighted_mean(updates: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (updates * (weights / weights.sum()).unsqueeze(1)).sum(0)


def trimmed_mean(updates: torch.Tensor, trim: int) -> torch.Tensor:
    """Drop `trim` values from each end per coordinate. Trim shrinks if few updates were accepted."""
    n = len(updates)
    k = min(trim, (n - 1) // 2)
    ordered = updates.sort(dim=0).values
    return ordered[k : n - k].mean(0)


def coordinate_median(updates: torch.Tensor) -> torch.Tensor:
    return updates.median(dim=0).values


def multi_krum(updates: torch.Tensor, f: int) -> torch.Tensor:
    """Multi-Krum (Blanchard et al., 2017): average the updates closest to their neighbours."""
    n = len(updates)
    f = min(f, max(0, (n - 3) // 2))
    neighbours = max(1, n - f - 2)
    dist = torch.cdist(updates, updates) ** 2
    dist.fill_diagonal_(float("inf"))
    scores = dist.sort(dim=1).values[:, :neighbours].sum(1)
    keep = scores.argsort()[: max(1, n - f)]
    return updates[keep].mean(0)


def aggregate(updates: torch.Tensor, weights: torch.Tensor, agg: str, trim: int, krum_f: int) -> torch.Tensor:
    if agg == "mean":
        return weighted_mean(updates, weights)
    if agg == "median":
        return coordinate_median(updates)
    if agg == "trimmed":
        return trimmed_mean(updates, trim)
    if agg == "multikrum":
        return multi_krum(updates, krum_f)
    raise ValueError(f"unknown aggregator {agg}")
