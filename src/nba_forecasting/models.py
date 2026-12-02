"""Explicit predictor selection, training-only preprocessing, and metrics."""

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .feature_engineering import FEATURE_COLUMNS
from .model_protocol import CALIBRATION_C

EPSILON = 1e-15


def predictors(frame):
    x = frame.loc[:, list(FEATURE_COLUMNS)]
    if not np.isfinite(x.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite predictors")
    return x


def fit_classifier(train, c: float, seed: int):
    if set(train.home_win.unique()) != {0, 1}:
        raise ValueError("Training requires both outcome classes")
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=c, max_iter=2000, random_state=seed)
    )
    return model.fit(predictors(train), train.home_win)


def fit_calibrator(model, cal, seed: int):
    if set(cal.home_win.unique()) != {0, 1}:
        raise ValueError("Calibration requires both outcome classes")
    score = model.decision_function(predictors(cal)).reshape(-1, 1)
    return LogisticRegression(C=CALIBRATION_C, max_iter=2000, random_state=seed).fit(
        score, cal.home_win
    )


def win_probability(model, frame, calibrator=None):
    x = predictors(frame)
    if calibrator is None:
        return model.predict_proba(x)[:, 1]
    return calibrator.predict_proba(model.decision_function(x).reshape(-1, 1))[:, 1]


def fit_margin(train, alpha: float):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(predictors(train), train.mov)


def log_losses(y, p):
    """Per-game clipped log loss; callers validate the prediction cohort."""
    p = np.clip(np.asarray(p, dtype=float), EPSILON, 1.0 - EPSILON)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def classification_metrics(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or not len(y):
        raise ValueError("Mismatched or empty classification arrays")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid outcome or probability")
    bins = []
    for i in range(10):
        lo, hi = i / 10, (i + 1) / 10
        mask = (p >= lo) & ((p < hi) if i < 9 else (p <= hi))
        bins.append(
            {
                "lower": lo,
                "upper": hi,
                "count": int(mask.sum()),
                "mean_probability": float(p[mask].mean()) if mask.any() else None,
                "observed_rate": float(y[mask].mean()) if mask.any() else None,
            }
        )
    return {
        "n": len(y),
        "log_loss": float(log_losses(y, p).mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "accuracy": float(np.mean((p >= 0.5) == y)),
        "calibration_bins": bins,
    }


def margin_metrics(y, prediction):
    y, prediction = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    if y.ndim != 1 or y.shape != prediction.shape or not len(y):
        raise ValueError("Mismatched or empty margin arrays")
    if not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError("Nonfinite margins")
    error = prediction - y
    return {
        "n": len(y),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "signed_bias": float(error.mean()),
    }
