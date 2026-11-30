"""Walk-forward development experiments. Selection never sees the locked seasons."""

from collections import defaultdict, deque
from dataclasses import asdict
from itertools import product

import numpy as np
import pandas as pd

from . import models, model_protocol as protocol
from .elo import EloPolicy, replay
from .feature_engineering import FEATURE_COLUMNS


def validate_development(features, games):
    expected = {protocol.season_id(y) for y in range(1986, 2024)}
    for frame in (features, games):
        if set(frame.season_id) != expected or frame.game_id.duplicated().any():
            raise ValueError("Unexpected development season inventory or duplicate game ID")
        years = frame.season_id.str[1:].astype(int)
        dates = pd.to_datetime(frame.game_date)
        if not ((dates.dt.year == years) | (dates.dt.year == years + 1)).all():
            raise ValueError("Game date inconsistent with season")
    if (
        not features.home_win.isin([0, 1]).all()
        or not (features.home_win == (features.mov > 0)).all()
    ):
        raise ValueError("Invalid feature labels")
    if not np.isfinite(features.mov).all() or features.mov.eq(0).any():
        raise ValueError("Invalid margin")
    models.predictors(features)
    if not features.is_eligible.all() or features.known_neutral.any():
        raise ValueError("Ineligible or known-neutral feature target")
    if not (features.feature_cutoff_date == features.game_date).all():
        raise ValueError("Invalid feature cutoff")
    aligned = games.set_index("game_id").reindex(features.game_id)
    if aligned.team_a.isna().any() or aligned.known_neutral.any():
        raise ValueError("Missing or neutral eligible game in Elo history")
    for col, target in (
        ("team_a", "home_team_id"),
        ("team_b", "away_team_id"),
        ("a_win", "home_win"),
        ("season_id", "season_id"),
        ("game_date", "game_date"),
    ):
        if not np.array_equal(aligned[col].to_numpy(), features[target].to_numpy()):
            raise ValueError(f"Feature/Elo history mismatch: {col}")


def _candidate(kind, start, **settings):
    return {"kind": kind, "start_year": start, **settings}


def _summarize(candidate, frames, kind):
    joined = pd.concat(frames, ignore_index=True)
    if joined.game_id.duplicated().any():
        raise ValueError("Repeated validation game")
    metric = models.classification_metrics if kind == "classification" else models.margin_metrics
    label = "home_win" if kind == "classification" else "mov"
    return {
        "candidate": candidate,
        "pooled": metric(joined[label], joined.prediction),
        "by_season": {
            str(s): metric(g[label], g.prediction) for s, g in joined.groupby("season_id")
        },
    }


def _prediction(frame, p):
    return frame[["game_id", "season_id", "game_date", "home_win", "mov"]].assign(prediction=p)


def _best(results, metric):
    # Candidate generation order is the declared deterministic tie-break.
    return min(results, key=lambda r: r["pooled"][metric])


def develop(features, games, seed: int):
    """Return development metrics and final frozen objects; not holdout predictions."""
    validate_development(features, games)
    classifiers, margins, elos, baselines = [], [], [], []
    for start in (protocol.FIRST_YEAR, protocol.MODERN_YEAR):
        folds = [protocol.partition(features, start, fold) for fold in protocol.FOLDS]
        home_rates, mean_margins, median_margins, always_home = [], [], [], []
        for train, _, val in folds:
            home_rates.append(_prediction(val, float(train.home_win.mean())))
            mean_margins.append(_prediction(val, float(train.mov.mean())))
            median_margins.append(_prediction(val, float(train.mov.median())))
            always_home.append(_prediction(val, 1.0))
        for name, rows, kind in (
            ("constant_home_rate", home_rates, "classification"),
            ("constant_mean_margin", mean_margins, "margin"),
            ("constant_median_margin", median_margins, "margin"),
        ):
            baselines.append(_summarize(_candidate(name, start), rows, kind))
        home = pd.concat(always_home)
        baselines.append(
            {
                "candidate": _candidate("always_home", start),
                "pooled": {"n": len(home), "accuracy": float(home.home_win.mean())},
                "by_season": {
                    s: {"n": len(g), "accuracy": float(g.home_win.mean())}
                    for s, g in home.groupby("season_id")
                },
            }
        )
        for c in protocol.LOGISTIC_C:
            raw, calibrated = [], []
            for train, cal, val in folds:
                model = models.fit_classifier(train, c, seed)
                sigmoid = models.fit_calibrator(model, cal, seed)
                raw.append(_prediction(val, models.win_probability(model, val)))
                calibrated.append(_prediction(val, models.win_probability(model, val, sigmoid)))
            for flag, rows in ((False, raw), (True, calibrated)):
                classifiers.append(
                    _summarize(
                        _candidate("logistic", start, c=c, calibrated=flag), rows, "classification"
                    )
                )
        for alpha in protocol.RIDGE_ALPHA:
            rows = []
            for train, _, val in folds:
                model = models.fit_margin(train, alpha)
                rows.append(_prediction(val, model.predict(models.predictors(val))))
            margins.append(_summarize(_candidate("ridge", start, alpha=alpha), rows, "margin"))
        for k, h, retention in product(protocol.ELO_K, protocol.ELO_HOME, protocol.ELO_RETENTION):
            policy = EloPolicy(k, h, retention)
            predictions, _, _ = replay(games, policy, start)
            rows = []
            for _, _, val in folds:
                p = predictions.reindex(val.game_id).to_numpy()
                rows.append(_prediction(val, p))
            elos.append(
                _summarize(_candidate("elo", start, **asdict(policy)), rows, "classification")
            )
    chosen = {
        "logistic": _best(classifiers, "log_loss"),
        "ridge": _best(margins, "mae"),
        "elo": _best(elos, "log_loss"),
    }
    lc, rc, ec = (chosen[k]["candidate"] for k in ("logistic", "ridge", "elo"))
    train, cal, _ = protocol.partition(features, lc["start_year"], protocol.FINAL_FIT)
    classifier = models.fit_classifier(train, lc["c"], seed)
    calibrator = models.fit_calibrator(classifier, cal, seed) if lc["calibrated"] else None
    train, _, _ = protocol.partition(features, rc["start_year"], protocol.FINAL_FIT)
    regressor = models.fit_margin(train, rc["alpha"])
    policy = EloPolicy(ec["k"], ec["home_advantage"], ec["retention"], ec["initial"])
    _, ratings, last_day = replay(games, policy, ec["start_year"])
    baseline_state = {}
    for start in (protocol.FIRST_YEAR, protocol.MODERN_YEAR):
        training, _, _ = protocol.partition(features, start, protocol.FINAL_FIT)
        baseline_state[str(start)] = {
            "home_rate": float(training.home_win.mean()),
            "mean_margin": float(training.mov.mean()),
            "median_margin": float(training.mov.median()),
        }
    # All models compared on the same eligible validation games in each season.
    # Broader Elo coverage is reported separately, never mixed into matched metrics.
    broad = games[games.season_id.isin([protocol.season_id(f.validation) for f in protocol.FOLDS])]
    broad = broad[~broad.known_neutral]
    p, _, _ = replay(games, policy, ec["start_year"])
    metrics = {
        "scope": "development only",
        "classifiers": classifiers,
        "margins": margins,
        "elo": elos,
        "baselines": baselines,
        "selected": chosen,
        "elo_broader_nominal_home_coverage": models.classification_metrics(
            broad.a_win, p.reindex(broad.game_id).to_numpy()
        ),
        "holdout_scored": False,
    }
    frozen = {
        "classifier": classifier,
        "calibrator": calibrator,
        "regressor": regressor,
        "elo": {
            "policy": asdict(policy),
            "start_year": ec["start_year"],
            "ratings": ratings,
            "last_season": 2023,
            "last_game_date": str(last_day)[:10],
        },
        "baselines": baseline_state,
        "feature_order": list(FEATURE_COLUMNS),
    }
    return metrics, frozen


def contaminated_win_rates(games):
    """Intentionally WRONG current-inclusive 3-game averages, development-only."""
    if games.season_id.str[1:].astype(int).max() > protocol.LAST_DEVELOPMENT_YEAR:
        raise ValueError("Reserved season in leakage probe")
    histories = defaultdict(lambda: deque(maxlen=3))
    result = {}
    for g in games.sort_values(["game_date", "game_id"]).itertuples(index=False):
        a = histories[(g.season_id, g.team_a)]
        b = histories[(g.season_id, g.team_b)]
        a.append(g.a_win)
        b.append(1 - g.a_win)
        if len(a) == len(b) == 3:
            result[g.game_id] = (sum(a) / 3, sum(b) / 3)
    return pd.DataFrame.from_dict(
        result, orient="index", columns=["home_win_rate_3", "away_win_rate_3"]
    )


def leakage_probe(features, games, seed):
    """One isolated, fixed-C diagnostic; never used for model selection or persistence."""
    clean = features.copy(deep=True)
    contaminated = features.copy(deep=True)
    wrong = contaminated_win_rates(games).reindex(contaminated.game_id)
    if wrong.isna().any().any():
        raise ValueError("Missing deliberately contaminated history")
    contaminated.loc[:, ["home_win_rate_3", "away_win_rate_3"]] = wrong.to_numpy()
    result = {}
    for label, frame in (("clean", clean), ("intentionally_contaminated", contaminated)):
        train, _, val = protocol.partition(frame, protocol.MODERN_YEAR, protocol.FOLDS[-1])
        model = models.fit_classifier(train, 1.0, seed)
        result[label] = models.classification_metrics(
            val.home_win, models.win_probability(model, val)
        )
    pd.testing.assert_frame_equal(features, clean)
    return {
        "scope": "isolated development-only diagnostic; never a candidate",
        "validation_season": "22023",
        "metrics": result,
        "clean_unchanged": True,
    }
