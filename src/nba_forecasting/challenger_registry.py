"""Fixed, versioned Phase 6D reference candidates; no model activation."""

from dataclasses import asdict, dataclass

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .accept_advanced_features import BASELINE_NUMERIC
from .matchup_features import MATCHUP_NUMERIC

VERSION = "challenger-registry-v1"


@dataclass(frozen=True)
class Candidate:
    name: str
    feature_set: str
    task: str
    estimator: str
    regularization: float

    @property
    def columns(self):
        return BASELINE_NUMERIC if self.feature_set == "baseline" else MATCHUP_NUMERIC


CANDIDATES = (
    Candidate("baseline_logistic", "baseline", "winner", "logistic", 0.1),
    Candidate("challenger_logistic", "challenger", "winner", "logistic", 0.1),
    Candidate("baseline_ridge", "baseline", "margin", "ridge", 100.0),
    Candidate("challenger_ridge", "challenger", "margin", "ridge", 100.0),
)


def describe():
    return {
        "version": VERSION,
        "scaling": "StandardScaler fitted within each training fold",
        "candidates": [dict(asdict(c), feature_order=list(c.columns)) for c in CANDIDATES],
    }


def create(candidate):
    """Fresh estimator for every fold; reject unregistered configurations."""
    if candidate not in CANDIDATES:
        raise ValueError("Unregistered candidate")
    if candidate.estimator == "logistic":
        estimator = LogisticRegression(C=candidate.regularization, solver="lbfgs", max_iter=2000)
    else:
        estimator = Ridge(alpha=candidate.regularization, solver="svd")
    return Pipeline([("scale", StandardScaler()), ("model", estimator)])
