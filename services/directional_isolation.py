"""Controllable isolation of entry directions from measured expectancy.

A branch of a strategy can be structurally wrong while the other still works:
the long leg can be buying into a market that keeps paying the short leg.  The
cheapest correct response is to stop opening the losing branch instead of
retuning the whole model, but that decision must be evidence-backed and
reversible, never a hand-tuned guess.

Two things live here:

``isolated_entry_sides`` parses the operator switch so a deployment can pin the
blocked directions explicitly.

``measured_side_expectancy`` and ``sides_isolated_by_evidence`` derive the same
set from closed trades with fee-after returns, so a side is only isolated once
its own realised expectancy is negative with enough samples.  Absent evidence
nothing is isolated and the strategy keeps trading both directions.
"""

from __future__ import annotations

from math import sqrt
from typing import Any, Iterable

DIRECTIONAL_ISOLATION_VERSION = "2026-11-29.directional-isolation.v1"

VALID_ENTRY_SIDES = ("long", "short")

# Below this many closed trades a side's mean return is noise, not evidence.
MIN_SIDE_EXPECTANCY_OBSERVATIONS = 30

# Reported for transparency: the lower confidence bound of the fee-after mean.
# With a negative mean that bound is necessarily negative too, so the isolation
# predicate reduces to "enough samples and a negative fee-after mean".
SIDE_EXPECTANCY_Z = 1.96


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number == number else default


def _normalized_side(value: Any) -> str:
    text = str(value or "").strip().lower()
    return text if text in VALID_ENTRY_SIDES else ""


def isolated_entry_sides(raw: Any) -> set[str]:
    """Parse a configured blocked-side list.

    Accepts a comma or space separated string, or any iterable of names.
    Unknown names are dropped rather than trusted, so a typo cannot silently
    block an unintended direction.
    """

    if raw is None:
        return set()
    if isinstance(raw, str):
        parts: Iterable[Any] = raw.replace(";", ",").replace(" ", ",").split(",")
    elif isinstance(raw, (list, tuple, set, frozenset)):
        parts = raw
    else:
        return set()
    sides = {_normalized_side(part) for part in parts}
    sides.discard("")
    return sides


def measured_side_expectancy(
    observations: Any,
    *,
    min_observations: int = MIN_SIDE_EXPECTANCY_OBSERVATIONS,
) -> dict[str, dict[str, Any]]:
    """Fee-after expectancy per side from closed trade observations.

    ``observations`` entries carry ``side`` and ``fee_after_return_pct``.  Each
    returned side reports its sample count, mean, lower confidence bound and
    whether the sample is large enough to act on.
    """

    samples: dict[str, list[float]] = {side: [] for side in VALID_ENTRY_SIDES}
    for item in observations or ():
        if not isinstance(item, dict):
            continue
        side = _normalized_side(item.get("side"))
        if not side:
            continue
        samples[side].append(_safe_float(item.get("fee_after_return_pct"), 0.0))

    required = max(int(_safe_float(min_observations, MIN_SIDE_EXPECTANCY_OBSERVATIONS)), 1)
    result: dict[str, dict[str, Any]] = {}
    for side, values in samples.items():
        count = len(values)
        if count == 0:
            result[side] = {
                "side": side,
                "sample_count": 0,
                "mean_pct": 0.0,
                "lcb_pct": 0.0,
                "sufficient": False,
                "negative_expectancy": False,
                "required_observations": required,
            }
            continue
        mean = sum(values) / count
        if count > 1:
            variance = sum((value - mean) ** 2 for value in values) / (count - 1)
            stderr = sqrt(variance / count)
        else:
            stderr = 0.0
        lcb = mean - SIDE_EXPECTANCY_Z * stderr
        sufficient = count >= required
        result[side] = {
            "side": side,
            "sample_count": count,
            "mean_pct": round(mean, 8),
            "lcb_pct": round(lcb, 8),
            "sufficient": sufficient,
            "negative_expectancy": bool(sufficient and mean < 0.0),
            "required_observations": required,
        }
    return result


def sides_isolated_by_evidence(
    observations: Any,
    *,
    min_observations: int = MIN_SIDE_EXPECTANCY_OBSERVATIONS,
) -> dict[str, Any]:
    """Return the sides whose measured fee-after expectancy is proven negative."""

    per_side = measured_side_expectancy(
        observations, min_observations=min_observations
    )
    blocked = sorted(
        side for side, stats in per_side.items() if stats["negative_expectancy"]
    )
    return {
        "version": DIRECTIONAL_ISOLATION_VERSION,
        "blocked_sides": blocked,
        "per_side": per_side,
    }


def effective_isolated_sides(
    raw: Any,
    observations: Any,
    *,
    min_observations: int = MIN_SIDE_EXPECTANCY_OBSERVATIONS,
) -> dict[str, Any]:
    """Combine the operator switch with measured evidence.

    The switch is always honoured.  Measured evidence only adds a side; it can
    never unblock one the operator pinned, so a manual halt cannot be silently
    reversed by a favourable sample.
    """

    configured = isolated_entry_sides(raw)
    evidence = sides_isolated_by_evidence(
        observations, min_observations=min_observations
    )
    combined = sorted(configured | set(evidence["blocked_sides"]))
    return {
        "version": DIRECTIONAL_ISOLATION_VERSION,
        "blocked_sides": combined,
        "configured_sides": sorted(configured),
        "evidence_sides": evidence["blocked_sides"],
        "per_side": evidence["per_side"],
    }
