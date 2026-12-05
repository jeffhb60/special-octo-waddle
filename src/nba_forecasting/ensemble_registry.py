"""Predeclared ensemble research policy; original frozen models are separate."""

from . import challenger_registry as reference
from . import specialist_registry as specialists
from . import tabular_registry as tabular

VERSION = "ensemble-registry-v1"
BASE_MODELS = (*reference.CANDIDATES, *specialists.SPECIALISTS, *tabular.CANDIDATES)
WINNERS = tuple(c.name for c in BASE_MODELS if c.task == "winner")
MARGINS = tuple(c.name for c in BASE_MODELS if c.task == "margin")
METHODS = ("equal", "blend", "stack")
NAMES = tuple(f"{method}_{task}" for task in ("winner", "margin") for method in METHODS)
EPSILON = 1e-6
BLEND_PENALTY = 0.02
MARGIN_LOSS_SCALE = 100.0
STACK_C = 0.1
STACK_ALPHA = 100.0


def describe():
    return {
        "version": VERSION,
        "winner_inputs": list(WINNERS),
        "margin_inputs": list(MARGINS),
        "candidates": list(NAMES),
        "probability_clip": EPSILON,
        "blend": {
            "constraints": "nonnegative weights sum to one",
            "penalty_toward_equal": BLEND_PENALTY,
            "winner_loss": "binary log loss",
            "margin_loss": "mean squared error divided by 100",
            "margin_loss_scale": MARGIN_LOSS_SCALE,
            "solver": "SLSQP; analytic gradient; fail on nonconvergence",
        },
        "stack": {
            "winner": "standardized clipped logits; logistic lbfgs",
            "margin": "standardized raw margins; ridge svd",
            "C": STACK_C,
            "alpha": STACK_ALPHA,
        },
        "frozen_benchmarks": {
            "models": ["elo", "logistic", "ridge"],
            "policy": "retain original archives; future matched prospective comparison only",
            "included_in_development_ensemble": False,
        },
    }
