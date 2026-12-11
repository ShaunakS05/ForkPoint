"""Serializable auto rules and calibration from forced-plan medians."""

from dataclasses import asdict, dataclass
from itertools import pairwise
import json
import math
from pathlib import Path


ACTIVATIONS = ("relu", "tanh")
PLANS = ("store", "recompute")


@dataclass(frozen=True)
class Rule:
    small: str
    threshold_elements: int | None = None
    large: str | None = None

    def __post_init__(self):
        if self.small not in PLANS:
            raise ValueError(f"Unknown plan {self.small!r}")
        if self.threshold_elements is None and self.large is None:
            return
        if (type(self.threshold_elements) is not int or self.threshold_elements < 1
                or self.large not in PLANS or self.small == self.large):
            raise ValueError("A threshold requires a positive size and two distinct plans")

    def choose(self, elements):
        if self.threshold_elements is None or elements <= self.threshold_elements:
            return self.small
        return self.large


# The built-in starting rule can be replaced with the results of a local calibration.
DEFAULT_RULES = {"relu": Rule("recompute"), "tanh": Rule("store")}


def save_rules(path, rules):
    Path(path).write_text(
        json.dumps({activation: asdict(rule) for activation, rule in rules.items()}, indent=2) + "\n",
        encoding="utf-8",
    )


def load_rules(path):
    rules = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(rules) != set(ACTIVATIONS):
        raise ValueError("Policy file must provide one rule for each of relu and tanh")
    return {activation: Rule(**rule) for activation, rule in rules.items()}


def choose_plan(policy, activation, shape, rules=None):
    if policy in PLANS:
        return policy, f"forced {policy} policy"
    if policy != "auto":
        raise ValueError(f"Unknown policy {policy!r}")
    if rules is None:
        plan = DEFAULT_RULES[activation].small
        reason = {
            "relu": "ReLU is cheap to recompute and avoids writing and rereading z",
            "tanh": "saving z avoids evaluating tanh a second time",
        }[activation]
        return plan, f"built-in heuristic: {reason}"
    elements = math.prod(shape)
    rule = rules[activation]
    if rule.threshold_elements is None:
        return rule.small, f"calibration selected a constant {rule.small} rule for {activation}"
    comparison = "<=" if elements <= rule.threshold_elements else ">"
    return rule.choose(elements), f"calibrated threshold: {elements:,} {comparison} {rule.threshold_elements:,} elements"


def calibrate(samples, minimum_improvement=0.02):
    """Fit a constant or a single threshold from (elements, store_us, recompute_us)."""
    samples = list(samples)
    if not samples or any(
        elements < 1 or any(not math.isfinite(time) or time <= 0 for time in (store, recompute))
        for elements, store, recompute in samples
    ):
        raise ValueError("Calibration requires positive sizes and finite, positive medians")
    if not 0 <= minimum_improvement < 1:
        raise ValueError("Minimum improvement must be in [0, 1)")

    def score(rule):
        # Mean log slowdown weights shapes equally, regardless of absolute latency.
        return sum(
            math.log((store if rule.choose(elements) == "store" else recompute) / min(store, recompute))
            for elements, store, recompute in samples
        ) / len(samples)

    constant = min((Rule(plan) for plan in PLANS), key=score)
    sizes = sorted({elements for elements, _, _ in samples})
    candidates = (
        Rule(small, (left + right) // 2, large)
        for left, right in pairwise(sizes)
        for small, large in (PLANS, PLANS[::-1])
    )
    threshold = min(candidates, key=score, default=constant)
    improvement = 1 - math.exp(score(threshold) - score(constant))
    return threshold if improvement > minimum_improvement else constant
