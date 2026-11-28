import re
from nba_forecasting.run_metadata import new_run_id


def test_run_id():
    first, second = new_run_id(), new_run_id()
    assert re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{12}", first)
    assert first != second
