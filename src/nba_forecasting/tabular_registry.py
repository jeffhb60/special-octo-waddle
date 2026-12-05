"""Fixed nonlinear comprehensive research candidates; no activation or tuning."""

from dataclasses import dataclass

from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)

from .matchup_features import MATCHUP_NUMERIC

VERSION = "tabular-registry-v1"
SEED = 42


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    task: str

    @property
    def columns(self):
        return MATCHUP_NUMERIC


CANDIDATES = tuple(
    Candidate(f"{family}_{task}", family, task)
    for family in ("hist_gradient_boosting", "random_forest", "extra_trees")
    for task in ("winner", "margin")
)


def create(candidate):
    """Fresh deterministic CPU estimator, with no validation-based stopping."""
    if candidate not in CANDIDATES:
        raise ValueError("Unregistered tabular candidate")
    winner = candidate.task == "winner"
    if candidate.family == "hist_gradient_boosting":
        cls = HistGradientBoostingClassifier if winner else HistGradientBoostingRegressor
        return cls(
            learning_rate=0.05,
            max_iter=80,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=SEED,
        )
    if candidate.family == "random_forest":
        cls = RandomForestClassifier if winner else RandomForestRegressor
    else:
        cls = ExtraTreesClassifier if winner else ExtraTreesRegressor
    return cls(
        n_estimators=96,
        max_depth=8,
        min_samples_leaf=10,
        max_features=0.5,
        bootstrap=candidate.family == "random_forest",
        random_state=SEED,
        n_jobs=1,
    )


def describe():
    return {
        "version": VERSION,
        "feature_order": list(MATCHUP_NUMERIC),
        "preprocessing": "none; finite accepted features only",
        "candidates": [
            {
                "name": c.name,
                "family": c.family,
                "task": c.task,
                "parameters": create(c).get_params(deep=False),
            }
            for c in CANDIDATES
        ],
    }
