"""Fixed Phase 4 experiment design; no final-test fitting or evaluation."""

from dataclasses import dataclass

FIRST_YEAR = 1986
MODERN_YEAR = 2012
LAST_DEVELOPMENT_YEAR = 2023
HOLDOUT_YEARS = (2024, 2025)
LOGISTIC_C = (0.01, 0.1, 1.0, 10.0)
RIDGE_ALPHA = (0.1, 1.0, 10.0, 100.0)
ELO_K = (16.0, 24.0)
ELO_HOME = (60.0, 100.0)
ELO_RETENTION = (0.75, 1.0)
CALIBRATION_C = 1.0  # fixed, regularized sigmoid on logit scores
PROTOCOL_VERSION = "1"


@dataclass(frozen=True)
class Fold:
    train_end: int
    calibration: int
    validation: int | None


FOLDS = tuple(Fold(year - 2, year - 1, year) for year in range(2020, 2024))
FINAL_FIT = Fold(2022, 2023, None)


def season_id(year: int) -> str:
    return f"2{year}"


def partition(frame, start: int, fold: Fold):
    """Select by season, never random rows. Reject holdout input even if unused."""
    years = frame["season_id"].str[1:].astype(int)
    if years.max() > LAST_DEVELOPMENT_YEAR or years.min() < FIRST_YEAR:
        raise ValueError("Development input contains a season outside the permitted range")
    if not FIRST_YEAR <= start <= fold.train_end < fold.calibration <= LAST_DEVELOPMENT_YEAR:
        raise ValueError("Invalid training/calibration boundary")
    if (
        fold.validation is not None
        and not fold.calibration < fold.validation <= LAST_DEVELOPMENT_YEAR
    ):
        raise ValueError("Invalid development validation boundary")
    train = frame[years.between(start, fold.train_end)]
    cal = frame[years.eq(fold.calibration)]
    val = None if fold.validation is None else frame[years.eq(fold.validation)]
    if set(train.season_id) != {season_id(y) for y in range(start, fold.train_end + 1)}:
        raise ValueError("Missing training season")
    if cal.empty or (val is not None and val.empty):
        raise ValueError("Empty calibration or validation partition")
    if train.game_date.max() >= cal.game_date.min() or (
        val is not None and cal.game_date.max() >= val.game_date.min()
    ):
        raise ValueError("Nonchronological partition dates")
    return train, cal, val
