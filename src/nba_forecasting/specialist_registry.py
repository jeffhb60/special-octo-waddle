"""Predeclared Phase 6E specialist subsets of the accepted matchup contract."""

from dataclasses import dataclass, asdict

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .matchup_features import MATCHUP_NUMERIC

VERSION = "specialist-registry-v1"
WINDOWS = ("last5", "last10", "last20", "season")
FACTORS = ("efg_rate", "turnover_rate", "offensive_rebound_rate", "free_throw_rate")


def _sides(names):
    return tuple(f"{side}_{name}" for side in ("home", "away", "diff") for name in names)


def _windows(windows, names):
    return tuple(f"{window}_{name}" for window in windows for name in names)


def _ordered(*groups):
    selected = {name for group in groups for name in group}
    if not selected or not selected <= set(MATCHUP_NUMERIC):
        raise ValueError("Specialist feature subset outside the matchup contract")
    return tuple(name for name in MATCHUP_NUMERIC if name in selected)


@dataclass(frozen=True)
class Specialist:
    name: str
    task: str
    estimator: str
    regularization: float
    columns: tuple[str, ...]


STRENGTH = _ordered(
    _sides(
        (
            "season_offensive_rating",
            "season_defensive_rating",
            "season_net_rating",
            "season_win_rate",
            "season_mean_margin",
            "opponent_offensive_rating",
            "opponent_defensive_rating",
            "schedule_strength_net_rating",
            "adjusted_offensive_rating",
            "adjusted_defensive_rating",
            "adjusted_net_rating",
        )
    ),
    ("league_offensive_rating",),
)
FORM = _ordered(
    _sides(
        _windows(
            WINDOWS[:3],
            (
                "offensive_rating",
                "defensive_rating",
                "net_rating",
                "win_rate",
                "mean_margin",
            ),
        )
    )
)
OFFENSE = _ordered(
    _sides(_windows(WINDOWS, (*FACTORS, "offensive_rating"))),
    ("home_attack_index", "away_attack_index", "attack_index_diff"),
)
DEFENSE = _ordered(
    _sides(
        _windows(
            WINDOWS,
            (
                *(f"opponent_{name}" for name in FACTORS),
                "defensive_rating",
            ),
        )
    )
)
SCHEDULE = _ordered(
    _sides(
        (
            "observed_rest_days",
            "observed_back_to_back",
            "observed_games_last7",
        )
    )
)
MARGIN = _ordered(
    STRENGTH,
    SCHEDULE,
    _sides(
        _windows(
            WINDOWS,
            (
                "net_rating",
                "mean_margin",
                "estimated_game_possessions_per_game",
            ),
        )
    ),
    ("home_attack_index", "away_attack_index", "attack_index_diff"),
)
SPECIALISTS = (
    Specialist("strength_logistic", "winner", "logistic", 0.1, STRENGTH),
    Specialist("form_logistic", "winner", "logistic", 0.1, FORM),
    Specialist("offense_logistic", "winner", "logistic", 0.1, OFFENSE),
    Specialist("defense_logistic", "winner", "logistic", 0.1, DEFENSE),
    Specialist("schedule_logistic", "winner", "logistic", 0.1, SCHEDULE),
    Specialist("margin_ridge", "margin", "ridge", 100.0, MARGIN),
)


def describe():
    return {
        "version": VERSION,
        "feature_contract": "matchup-features-v1",
        "scaling": "StandardScaler fitted on each training fold only",
        "specialists": [{**asdict(s), "columns": list(s.columns)} for s in SPECIALISTS],
    }


def create(spec):
    if spec not in SPECIALISTS:
        raise ValueError("Unregistered specialist")
    if spec.estimator == "logistic":
        model = LogisticRegression(C=spec.regularization, solver="lbfgs", max_iter=2000)
    else:
        model = Ridge(alpha=spec.regularization, solver="svd")
    return Pipeline([("scale", StandardScaler()), ("model", model)])
