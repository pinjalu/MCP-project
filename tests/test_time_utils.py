from datetime import datetime, timedelta

from mcp_project.time_utils import IST


def test_ist_is_utc_plus_5_30():
    assert IST.utcoffset(datetime(2026, 1, 1)) == timedelta(hours=5, minutes=30)


def test_ist_zone_name():
    assert str(IST) == "Asia/Kolkata"
