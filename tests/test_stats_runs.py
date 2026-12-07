"""``ui.stats_runs``: the page's group comparisons, remembered and run in parallel.

The tests are ``group_stats.compare_frame`` unchanged; these check that running
them through the cache, in worker processes or one after another, gives the
same results, and that a result is reused rather than recomputed.
"""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from clockwork.app.ui import stats_runs
from clockwork.core import games_howell_split
from clockwork.core import group_stats as gs

COLUMNS = ["All Day", "Day Only", "Night Only"]


class _Bar:
    def __init__(self, log):
        self.log = log

    def progress(self, value, text=None):
        self.log.append(value)

    def empty(self):
        self.log.append("empty")


@pytest.fixture
def fake_st(monkeypatch):
    log = []

    @contextmanager
    def spinner(*args, **kwargs):
        yield

    fake = SimpleNamespace(
        session_state={},
        progress=lambda value, text=None: (log.append(value), _Bar(log))[1],
        spinner=spinner,
        log=log,
    )
    monkeypatch.setattr(stats_runs, "st", fake)
    return fake


def _per_fly(k=6, n=8, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(k):
        shift = g * 0.6
        for i in range(n):
            rows.append(
                {
                    "ID": f"g{g}-{i}",
                    "Group": f"G{g:02d}",
                    **{c: rng.normal(10 + shift + j, 1 + g * 0.2) for j, c in enumerate(COLUMNS)},
                }
            )
    return pd.DataFrame(rows)


def _direct(per_fly, family, order):
    return [gs.compare_frame(per_fly, c, "Group", family, order=order, measure=c) for c in COLUMNS]


def _same(a, b):
    assert (a is None) == (b is None)
    if a is None:
        return
    assert (a.test, a.groups, a.letters) == (b.test, b.groups, b.letters)
    # Equal, NaN included (a test against a control has no single statistic).
    np.testing.assert_array_equal([a.statistic, a.pvalue], [b.statistic, b.pvalue])
    assert [p[:2] for p in a.pairs] == [p[:2] for p in b.pairs]
    np.testing.assert_array_equal([p[2] for p in a.pairs], [p[2] for p in b.pairs])


@pytest.mark.parametrize("family", [gs.WELCH, gs.RANK])
def test_matches_compare_frame(fake_st, family):
    pf = _per_fly()
    order = sorted(pf["Group"].unique())
    got = stats_runs.compare_columns(pf, COLUMNS, "Group", family, order=order, measures=COLUMNS)
    for a, b in zip(got, _direct(pf, family, order)):
        _same(a, b)
    assert fake_st.log == []  # small: no progress bar


def test_results_are_reused(fake_st, monkeypatch):
    pf = _per_fly()
    order = sorted(pf["Group"].unique())
    calls = []
    real = stats_runs._run
    monkeypatch.setattr(stats_runs, "_run", lambda *a: (calls.append(a[1]), real(*a))[1])

    stats_runs.compare_columns(pf, COLUMNS, "Group", gs.WELCH, order=order, measures=COLUMNS)
    assert calls == COLUMNS
    stats_runs.compare_columns(pf, COLUMNS, "Group", gs.WELCH, order=order, measures=COLUMNS)
    assert calls == COLUMNS  # nothing recomputed

    # New values (a narrower group selection, another bin size) are tested afresh.
    changed = pf.assign(**{"All Day": pf["All Day"] + 1.0})
    stats_runs.compare_columns(changed, COLUMNS, "Group", gs.WELCH, order=order, measures=COLUMNS)
    assert calls == COLUMNS + ["All Day"]


@pytest.mark.skipif(
    not games_howell_split.matches_installed(),
    reason="the pairs are split only with the scikit-posthocs release the split is copied from",
)
def test_worker_processes_give_the_same_results_with_progress(fake_st, monkeypatch):
    monkeypatch.setattr(stats_runs, "SLOW_PAIRS", 1)

    def no_fallback(*a, **k):
        raise AssertionError("the worker processes failed and scipy ran in this process")

    monkeypatch.setattr(stats_runs, "_sf_here", no_fallback)
    pf = _per_fly(k=7)
    order = sorted(pf["Group"].unique())
    got = stats_runs.compare_columns(pf, COLUMNS, "Group", gs.WELCH, order=order, measures=COLUMNS)
    assert any(r is not None and r.pairs for r in got)  # Games-Howell actually ran
    for a, b in zip(got, _direct(pf, gs.WELCH, order)):
        _same(a, b)
    progress = [v for v in fake_st.log if v != "empty"]
    assert progress[0] == 0.0 and progress[-1] == 1.0 and fake_st.log[-1] == "empty"
    # The bar moves as chunks of pairs come back, not only between tests.
    assert len({v for v in progress if 0 < v < 1}) > len(COLUMNS)


def test_falls_back_to_one_at_a_time_without_workers(fake_st, monkeypatch):
    monkeypatch.setattr(stats_runs, "SLOW_PAIRS", 1)

    class _NoPool:
        def __init__(self, *a, **k):
            raise OSError("no processes here")

    monkeypatch.setattr(stats_runs, "ProcessPoolExecutor", _NoPool)
    pf = _per_fly(k=5)
    order = sorted(pf["Group"].unique())
    got = stats_runs.compare_columns(pf, COLUMNS, "Group", gs.WELCH, order=order, measures=COLUMNS)
    for a, b in zip(got, _direct(pf, gs.WELCH, order)):
        _same(a, b)
    assert fake_st.log[-2] == 1.0 and fake_st.log[-1] == "empty"


def test_a_result_is_shared_across_labels(fake_st, monkeypatch):
    """The page's "Total" and the workbook's "Activity All Day (LD)", on a renamed
    column, are one test: run once, shown under each caller's own labels."""
    pf = _per_fly()
    order = sorted(pf["Group"].unique())
    calls = []
    real = stats_runs._run
    monkeypatch.setattr(stats_runs, "_run", lambda *a: (calls.append(a[1]), real(*a))[1])

    [page] = stats_runs.compare_columns(pf, ["All Day"], "Group", gs.WELCH, order=order, measures=["Total"])
    renamed = pf.rename(columns={"All Day": "Activity All Day"})
    export = stats_runs.compare_frame(
        renamed, "Activity All Day", "Group", gs.WELCH, order=order, measure="Activity All Day (LD)"
    )
    assert calls == ["All Day"]
    assert (page.measure, export.measure) == ("Total", "Activity All Day (LD)")
    _same(export, gs.compare_frame(renamed, "Activity All Day", "Group", gs.WELCH, order=order))

    # Another test option (a control, say) is another test.
    stats_runs.compare_frame(pf, "All Day", "Group", gs.WELCH, order=order, measure="x", panel="p")
    assert calls == ["All Day"]


@pytest.mark.parametrize("key", ["activity", "sleep"])
def test_a_workbook_built_with_it_is_the_same_workbook(fake_st, master_ds, key):
    from clockwork.pipeline import workbooks as wb

    options = wb.ExportOptions(custom_window=(0.0, 6.0))
    plain = wb.build_workbook(master_ds, key, options)
    cached = wb.build_workbook(master_ds, key, options, compare_frame=stats_runs.compare_frame)
    assert [n for n, _ in plain] == [n for n, _ in cached]
    for (name, a), (_, b) in zip(plain, cached):
        if name == wb.PARAMETERS_SHEET:  # records the time it was built
            a, b = (s[~s.astype(str).apply(lambda c: c.str.match(r"\d{4}-\d\d-\d\dT")).any(axis=1)] for s in (a, b))
        pd.testing.assert_frame_equal(a, b, obj=name)
    assert fake_st.session_state[stats_runs._CACHE_KEY]  # the tests went through the cache


def test_control_comparisons_pass_through_and_skip_the_progress_bar(fake_st, monkeypatch):
    monkeypatch.setattr(stats_runs, "SLOW_PAIRS", 1)
    pf = _per_fly(k=5)
    order = sorted(pf["Group"].unique())
    control = dict.fromkeys(order[1:], order[0])
    got = stats_runs.compare_columns(
        pf, COLUMNS, "Group", gs.WELCH, order=order, measures=COLUMNS,
        control=control, control_label="G00",
    )
    for col, a in zip(COLUMNS, got):
        _same(a, gs.compare_frame(pf, col, "Group", gs.WELCH, order=order, measure=col,
                                  control=control, control_label="G00"))
    assert fake_st.log == []
    # The same values without a control are a different test, not a cache hit.
    plain = stats_runs.compare_columns(pf, ["All Day"], "Group", gs.WELCH, order=order)
    _same(plain[0], gs.compare_frame(pf, "All Day", "Group", gs.WELCH, order=order))
