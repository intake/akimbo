import datetime
import os

import pyarrow as pa
import pytest

import akimbo.pandas  # noqa

pd = pytest.importorskip("pandas")
WIN = os.name == "nt"


def test_cast():
    s = pd.Series([[0, 1], [1, 0], [2]])
    out = s.ak.cast("timestamp[s]")
    assert str(out.dtype) == "list<item: timestamp[s]>[pyarrow]"
    assert out.to_list() == [
        [datetime.datetime(1970, 1, 1, 0, 0), datetime.datetime(1970, 1, 1, 0, 0, 1)],
        [datetime.datetime(1970, 1, 1, 0, 0, 1), datetime.datetime(1970, 1, 1, 0, 0)],
        [datetime.datetime(1970, 1, 1, 0, 0, 2)],
    ]


def test_unary_unit():
    s = pd.Series([[0, 1], [1, 0], [2]])
    ts = s.ak.cast("timestamp[s]")
    s2 = ts.ak.dt.second()
    assert s.to_list() == s2.to_list()


def test_bad_type():
    # consider more specific exception rather than hitting arrow's one
    s = pd.Series([[0, 1], [1, 0], [2]])
    out = s.ak.dt.second()
    assert s.to_list() == out.to_list()


def test_binary():
    s = pd.Series([[0, 1], [1, 0], [2]])
    s2 = s.ak + 1
    ts1 = s.ak.cast("timestamp[s]")
    ts2 = s2.ak.cast("timestamp[s]")

    out = ts1.ak.dt.nanoseconds_between(ts2)
    assert out.tolist() == [
        [1000000000, 1000000000],
        [1000000000, 1000000000],
        [1000000000],
    ]
    assert str(out.dtype) == "list<item: int64>[pyarrow]"


def test_binary_with_kwargs():
    s = pd.Series([[0, 1], [1, 0], [2]])
    s2 = s.ak + int(24 * 3600 * 7 * 2.5)
    ts1 = s.ak.cast("timestamp[s]")
    ts2 = s2.ak.cast("timestamp[s]")

    out = ts1.ak.dt.weeks_between(ts2, count_from_zero=False, week_start=2)
    assert out.tolist() == [[2, 2], [2, 2], [2]]
    out = ts1.ak.dt.weeks_between(ts2, count_from_zero=False, week_start=5)
    assert out.tolist() == [[3, 3], [3, 3], [3]]


def test_mixed_record():
    data = [{"a": [0, 1], "b": "ha"}, {"a": [1, 0], "b": "ha"}, {"a": [2], "b": "ha"}]
    s = pd.Series(data)

    # explicit select of where to apply transform
    ts = s.ak.cast("timestamp[s]", where="a")

    # implicit selection of timestamps
    s2 = ts.ak.dt.second()
    assert s2.to_list() == data


@pytest.mark.skipif(WIN, reason="arrow on windows needs a timezone database")
def test_text_conversion():
    s = pd.Series([["2024-08-01T01:00:00", None, "2024-08-01T01:01:00"]])
    s2 = s.ak.str.strptime()
    s3 = s2.ak.dt.strftime("%FT%T")
    # remove trailing zeros - depends on system defaults
    out = [None if _ is None else _.split(".")[0] for _ in s3.tolist()[0]]
    assert out == ["2024-08-01T01:00:00", None, "2024-08-01T01:01:00"]


def test_strptime_invalid_nested():
    s = pd.Series(
        [["1970-01-01T00:00:00", "bad", None], [], None, ["bad"]],
        index=pd.Index([71, 19, 23, 11], name="event"),
    )
    parsed = s.ak.str.strptime()
    pd.testing.assert_index_equal(parsed.index, s.index)
    assert parsed.ak.count(axis=1).ak.tolist() == [1, 0, None, 0]
    assert parsed.ak.tolist() == [
        [datetime.datetime(1970, 1, 1), None, None], [], None, [None]
    ]


def test_strptime_invalid_flat():
    s = pd.Series(["bad", "20240229", None])
    parsed = s.ak.str.strptime(format="%Y%m%d", unit="s", error_is_null=True)
    assert parsed.ak.tolist() == [None, datetime.datetime(2024, 2, 29), None]


def test_strptime_strict():
    with pytest.raises(pa.ArrowInvalid):
        pd.Series([["bad"]]).ak.str.strptime(error_is_null=False)
