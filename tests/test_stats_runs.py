"""``ui.stats_runs``: every group test in the app, remembered and run in parallel.

The app wraps each page in ``stats_runs.route()``, which routes group_stats'
tests (``compare_groups``, ``compare_to_control``, ``compare_proportions``,
``vs_control``, ``compare_to_zero``, ``compare_paired``, ``rayleigh``, and so
``compare_frame`` and ``per_panel``) through a session cache, a progress bar and
Games-Howell split over worker processes. These check that the route gives the
same results as group_stats on its own, reuses a result rather than recomputing
it, runs nothing new until "Calculate statistics" is pressed, and leaves
group_stats alone outside a run.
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
#: How close a p-value must be to group_stats' own (absolute).
P_TOL = 1e-3


class _Bar:
    def __init__(self, log):
        self.log = log

    def progress(self, value, text=None):
        self.log.append(value)

    def empty(self):
        self.log.append("empty")


@pytest.fixture
def fake_st(monkeypatch):
    log, spins = [], []

    @contextmanager
    def spinner(text, **kwargs):
        spins.append(text)
        yield

    fake = SimpleNamespace(
        # As on the rerun the "Calculate statistics" button starts; the tests of
        # the gate itself switch it off.
        session_state={stats_runs.CALCULATE_KEY: True},
        progress=lambda value, text=None: (log.append(value), _Bar(log))[1],
        spinner=spinner,
        log=log,
        spins=spins,
    )
    monkeypatch.setattr(stats_runs, "st", fake)
    return fake


@pytest.fixture
def routed(fake_st):
    with stats_runs.route():
        yield fake_st


@pytest.fixture
def computed(monkeypatch):
    """The groups each all-pairs or two-group test actually computed."""
    calls = []
    real = gs._compare_samples
    monkeypatch.setattr(gs, "_compare_samples", lambda s, f: (calls.append(tuple(s)), real(s, f))[1])
    return calls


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


def _frames(per_fly, family, order, **options):
    return [gs.compare_frame(per_fly, c, "Group", family, order=order, measure=c, **options) for c in COLUMNS]


@contextmanager
def _unrouted():
    """group_stats on its own, as the CLI runs it."""
    token = gs.RUNNER.set(None)
    try:
        yield
    finally:
        gs.RUNNER.reset(token)


def _direct(per_fly, family, order, **options):
    """The same calls with no route set."""
    with _unrouted():
        return _frames(per_fly, family, order, **options)


def _one(per_fly, col, family, order, **options):
    with _unrouted():
        return gs.compare_frame(per_fly, col, "Group", family, order=order, **options)


def _same(a, b):
    assert (a is None) == (b is None)
    if a is None:
        return
    assert (a.test, a.groups, a.letters, a.measure, a.panel) == (b.test, b.groups, b.letters, b.measure, b.panel)
    assert (a.control_of, a.control_label, a.unit, a.key) == (b.control_of, b.control_label, b.unit, b.key)
    # Equal, NaN included (a test against a control has no single statistic).
    np.testing.assert_array_equal([a.statistic], [b.statistic])
    # p-values within P_TOL: Games-Howell's copy (worker processes) and
    # scikit-posthocs differ in the last bits at the oldest supported versions.
    np.testing.assert_allclose(a.pvalue, b.pvalue, rtol=0, atol=P_TOL, equal_nan=True)
    assert [p[:2] for p in a.pairs] == [p[:2] for p in b.pairs]
    np.testing.assert_allclose(
        [p[2] for p in a.pairs], [p[2] for p in b.pairs], rtol=0, atol=P_TOL, equal_nan=True
    )
    assert a.pair_details == b.pair_details


def _cached(fake_st):
    return fake_st.session_state.get(stats_runs._CACHE_KEY, {})


@pytest.mark.parametrize("family", [gs.WELCH, gs.RANK])
def test_matches_group_stats(routed, family):
    pf = _per_fly()
    order = sorted(pf["Group"].unique())
    for a, b in zip(_frames(pf, family, order), _direct(pf, family, order)):
        _same(a, b)
    assert len(_cached(routed)) == len(COLUMNS)  # they went through the cache
    assert routed.log == []  # small: no progress bar


def test_without_the_route_group_stats_computes_directly(fake_st, computed):
    pf = _per_fly()
    order = sorted(pf["Group"].unique())
    _frames(pf, gs.WELCH, order)
    _frames(pf, gs.WELCH, order)
    assert len(computed) == 2 * len(COLUMNS)
    assert stats_runs._CACHE_KEY not in fake_st.session_state


def test_the_route_ends_with_the_run(fake_st):
    with stats_runs.route():
        assert gs.RUNNER.get() is not None
    assert gs.RUNNER.get() is None


def test_results_are_reused(routed, computed):
    pf = _per_fly()
    order = sorted(pf["Group"].unique())
    want = _direct(pf, gs.WELCH, order)
    computed.clear()
    _frames(pf, gs.WELCH, order)
    assert len(computed) == len(COLUMNS)
    again = _frames(pf, gs.WELCH, order)
    assert len(computed) == len(COLUMNS)  # nothing recomputed
    for a, b in zip(again, want):
        _same(a, b)

    # New values (a narrower group selection, another bin size) are tested afresh.
    changed = pf.assign(**{"All Day": pf["All Day"] + 1.0})
    gs.compare_frame(changed, "All Day", "Group", gs.WELCH, order=order)
    assert len(computed) == len(COLUMNS) + 1
    # So is another group order, and another family.
    gs.compare_frame(pf, "All Day", "Group", gs.WELCH, order=order[::-1])
    gs.compare_frame(pf, "All Day", "Group", gs.RANK, order=order)
    assert len(computed) == len(COLUMNS) + 3


def test_results_are_kept_across_runs(fake_st, computed):
    """Each rerun is a new route; the session's results carry over."""
    pf = _per_fly()
    order = sorted(pf["Group"].unique())
    for _ in range(2):
        with stats_runs.route():
            _frames(pf, gs.WELCH, order)
    assert len(computed) == len(COLUMNS)


def test_a_caller_changing_its_result_leaves_the_cache_alone(routed):
    pf = _per_fly()
    order = sorted(pf["Group"].unique())
    first = gs.compare_frame(pf, "All Day", "Group", gs.WELCH, order=order)
    first.pvalue = 1.0
    first.pairs.append(("x", "y", 1.0))
    _same(
        gs.compare_frame(pf, "All Day", "Group", gs.WELCH, order=order),
        _one(pf, "All Day", gs.WELCH, order),
    )


def test_the_least_recently_used_result_goes_first(routed, monkeypatch, computed):
    monkeypatch.setattr(stats_runs, "_MAX_ENTRIES", 2)
    pf = _per_fly()
    order = sorted(pf["Group"].unique())
    for col in COLUMNS:
        gs.compare_frame(pf, col, "Group", gs.RANK, order=order)
    assert len(computed) == 3 and len(_cached(routed)) == 2
    gs.compare_frame(pf, COLUMNS[1], "Group", gs.RANK, order=order)  # kept
    assert len(computed) == 3
    gs.compare_frame(pf, COLUMNS[0], "Group", gs.RANK, order=order)  # dropped: again
    assert len(computed) == 4


@pytest.mark.skipif(
    not games_howell_split.matches_installed(),
    reason="the pairs are split only with the scikit-posthocs release the split is copied from",
)
def test_worker_processes_give_the_same_results_with_progress(routed, monkeypatch):
    monkeypatch.setattr(stats_runs, "SLOW_PAIRS", 1)

    def no_fallback(*a, **k):
        raise AssertionError("the worker processes failed and scipy ran in this process")

    monkeypatch.setattr(stats_runs, "_sf_here", no_fallback)
    pf = _per_fly(k=7)
    order = sorted(pf["Group"].unique())
    got = _frames(pf, gs.WELCH, order)
    assert any(r is not None and r.pairs for r in got)  # Games-Howell actually ran
    for a, b in zip(got, _direct(pf, gs.WELCH, order)):
        _same(a, b)
    progress = [v for v in routed.log if v != "empty"]
    assert progress[0] == 0.0 and progress[-1] == 1.0 and routed.log[-1] == "empty"
    # The bar moves as chunks of pairs come back, not only between tests.
    assert len({v for v in progress if 0 < v < 1}) > 1


def test_one_pool_per_run_closed_at_its_end(fake_st, monkeypatch):
    monkeypatch.setattr(stats_runs, "SLOW_PAIRS", 1)
    monkeypatch.setattr(games_howell_split, "matches_installed", lambda: True)
    made = []

    class _Pool:
        def __init__(self, *a, **k):
            made.append(self)
            self.closed = False

        def submit(self, fn, *args):
            raise OSError("no work done here")  # falls back to scipy in-process

        def shutdown(self, **k):
            self.closed = True

    monkeypatch.setattr(stats_runs, "ProcessPoolExecutor", _Pool)
    pf = _per_fly(k=5)
    order = sorted(pf["Group"].unique())
    with stats_runs.route():
        got = _frames(pf, gs.WELCH, order)
        assert len(made) == 1 and not made[0].closed
    assert made[0].closed
    for a, b in zip(got, _direct(pf, gs.WELCH, order)):
        _same(a, b)


def test_falls_back_to_one_at_a_time_without_workers(routed, monkeypatch):
    monkeypatch.setattr(stats_runs, "SLOW_PAIRS", 1)

    class _NoPool:
        def __init__(self, *a, **k):
            raise OSError("no processes here")

    monkeypatch.setattr(stats_runs, "ProcessPoolExecutor", _NoPool)
    pf = _per_fly(k=5)
    order = sorted(pf["Group"].unique())
    for a, b in zip(_frames(pf, gs.WELCH, order), _direct(pf, gs.WELCH, order)):
        _same(a, b)
    # Nothing could move a pair count, so there is none: the spinner alone.
    assert routed.log == [] and any("one core" in t for t in routed.spins)


def test_another_scikit_posthocs_release_shows_the_spinner_not_a_stuck_bar(routed, monkeypatch):
    """With a scikit-posthocs release the split was not copied from, Games-Howell
    runs in one call, so a bar counting pairs would sit at 0 until the end (what
    0.2.0 did with 0.17.1 installed, which looked hung)."""
    monkeypatch.setattr(stats_runs, "SLOW_PAIRS", 1)
    monkeypatch.setattr(games_howell_split, "matches_installed", lambda: False)
    monkeypatch.setattr(
        stats_runs, "ProcessPoolExecutor", lambda *a, **k: pytest.fail("no workers needed")
    )
    pf = _per_fly(k=7)
    order = sorted(pf["Group"].unique())
    got = _frames(pf, gs.WELCH, order)
    assert any(r is not None and r.pairs for r in got)
    assert routed.log == [] and any("one core" in t for t in routed.spins)


def test_a_result_is_shared_across_labels(routed, computed):
    """The page's "Total" and the workbook's "Activity All Day (LD)", on a renamed
    column, are one test: run once, shown under each caller's own labels."""
    pf = _per_fly()
    order = sorted(pf["Group"].unique())
    page = gs.compare_frame(pf, "All Day", "Group", gs.WELCH, order=order, measure="Total")
    renamed = pf.rename(columns={"All Day": "Activity All Day", "Group": "group"})
    export = gs.compare_frame(
        renamed, "Activity All Day", "group", gs.WELCH, order=order, measure="Activity All Day (LD)",
        panel="p",
    )
    assert len(computed) == 1
    assert (page.measure, page.panel) == ("Total", None)
    assert (export.measure, export.panel) == ("Activity All Day (LD)", "p")


@pytest.mark.parametrize("key", ["activity", "sleep"])
def test_a_workbook_built_on_the_route_is_the_same_workbook(fake_st, key):
    from clockwork.pipeline import workbooks as wb
    from conftest import _build

    ds = _build(n_per_group=6)  # three flies per group: enough to test
    options = wb.ExportOptions(custom_window=(0.0, 6.0))
    plain = wb.build_workbook(ds, key, options)
    with stats_runs.route():
        cached = wb.build_workbook(ds, key, options)
    assert [n for n, _ in plain] == [n for n, _ in cached]
    for (name, a), (_, b) in zip(plain, cached):
        if name == wb.PARAMETERS_SHEET:  # records the time it was built
            a, b = (s[~s.astype(str).apply(lambda c: c.str.match(r"\d{4}-\d\d-\d\dT")).any(axis=1)] for s in (a, b))
        pd.testing.assert_frame_equal(a, b, obj=name)
    assert _cached(fake_st)  # the tests went through the cache


def test_control_comparisons_are_cached_without_a_progress_bar(routed, monkeypatch, computed):
    monkeypatch.setattr(stats_runs, "SLOW_PAIRS", 1)
    pf = _per_fly(k=5)
    order = sorted(pf["Group"].unique())
    control = dict.fromkeys(order[1:], order[0])
    got = _frames(pf, gs.WELCH, order, control=control, control_label="G00")
    for a, b in zip(got, _direct(pf, gs.WELCH, order, control=control, control_label="G00")):
        _same(a, b)
    assert routed.log == [] and routed.spins == []
    n = len(computed)
    _frames(pf, gs.WELCH, order, control=control, control_label="renamed")
    assert len(computed) == n  # one entry per figure, reused
    # The same values without a control are a different test, not a cache hit.
    plain = gs.compare_frame(pf, "All Day", "Group", gs.WELCH, order=order)
    assert len(computed) > n
    _same(plain, _one(pf, "All Day", gs.WELCH, order))


class _Panel:
    def __init__(self, title, labels):
        self.title, self._labels = title, labels
        self.levels = sorted(set(labels.values()))

    def labels(self):
        return self._labels


@pytest.mark.parametrize("control", [None, "L0"])
def test_facet_panels_go_through_the_cache(routed, computed, control):
    pf = _per_fly(k=6)
    # Two panels of three levels each, from the six groups.
    panels = [
        _Panel(f"P{p}", {i: f"L{int(g[1:]) % 3}" for i, g in zip(pf["ID"], pf["Group"]) if int(g[1:]) // 3 == p})
        for p in range(2)
    ]
    got = gs.per_panel(pf, "All Day", panels, gs.WELCH, measure="m", control=control)
    n = len(computed)
    assert n > 0 and len(_cached(routed)) == 2
    with _unrouted():
        want = gs.per_panel(pf, "All Day", panels, gs.WELCH, measure="m", control=control)
    for a, b in zip(got, want):
        _same(a, b)
    computed.clear()
    gs.per_panel(pf, "All Day", panels, gs.WELCH, measure="m", control=control)
    assert computed == []


@pytest.mark.parametrize("control", [None, {"g1": "g0", "g2": "g0", "g3": "g0", "g4": "g0"}])
def test_proportions_match_and_are_cached(routed, monkeypatch, control):
    counts = {f"g{i}": (2 + 3 * i, 20) for i in range(5)}
    calls = []
    for name in ("_compare_table", "_table_to_control"):
        real = getattr(gs, name)
        monkeypatch.setattr(gs, name, lambda *a, _r=real: (calls.append(1), _r(*a))[1])
    got = gs.compare_proportions(counts, measure="Rhythmic flies (AC)", control=control, control_label="g0")
    with _unrouted():
        want = gs.compare_proportions(counts, measure="Rhythmic flies (AC)", control=control, control_label="g0")
    _same(got, want)
    assert len(calls) == 2  # once routed, once direct
    _same(gs.compare_proportions(counts, measure="Rhythmic flies (AC)", control=control, control_label="g0"), want)
    assert len(calls) == 2  # reused
    # The all-groups test can take seconds (its Monte Carlo omnibus): a spinner.
    assert len(routed.spins) == (1 if control is None else 0)
    assert routed.log == []


def _pulses(seed=3):
    rng = np.random.default_rng(seed)
    rows = [
        {"group": f"pulse{zt}-{s}", "control_group": f"dark-{s}", "zt": zt, "series": s,
         "response_hours": rng.normal(zt / 10, 1)}
        for s in ("a", "b") for zt in (2, 14, 20) for _ in range(6)
    ]
    rows += [
        {"group": f"dark-{s}", "control_group": None, "zt": np.nan, "series": s,
         "response_hours": rng.normal(0, 1)}
        for s in ("a", "b") for _ in range(6)
    ]
    return pd.DataFrame(rows)


def test_vs_control_matches_and_is_cached(routed, computed):
    per_fly = _pulses()
    args = (per_fly, "response_hours", gs.WELCH)
    got = gs.vs_control(*args, series_cols=("series",))
    with _unrouted():
        want = gs.vs_control(*args, series_cols=("series",))
    assert len(got) == len(want) == 6
    for a, b in zip(got, want):
        _same(a, b)
    n = len(computed)
    gs.vs_control(*args, series_cols=("series",))
    assert len(computed) == n
    # Holm across the pulse times of each series, so the series matter.
    gs.vs_control(*args)
    assert len(computed) > n
    assert routed.log == [] and routed.spins == []


def _with_periods(ds):
    """``ds`` with a stored AC period per fly, differing by temperature."""
    temps = np.asarray([str(t) for t in ds["temperature"].values])
    period = np.where(temps == "29C", 26.0, 24.0) + np.linspace(0, 0.5, ds.sizes["id"])
    ds = ds.assign(ac_period=("id", period), ac_power=("id", np.full(ds.sizes["id"], 0.5)))
    return ds.assign_coords(ac_rhythmic=("id", np.ones(ds.sizes["id"], dtype=bool)))


@pytest.mark.parametrize("facet", [None, "temperature"])
def test_the_period_length_tab_goes_through_the_cache(app, computed, facet):
    """Not only the Activity page: the Period length violins (and their facet
    panels) are tested when "Calculate statistics" is pressed, and reused on the
    next rerun."""
    from conftest import _build

    ds = _with_periods(_build(n_per_group=6))  # four groups of three flies
    state = {"period_rhythm_tab": "Period length"}
    if facet:
        state["facet_compare"] = facet
    at = app(ds=ds, page="period_rhythmicity", **state)
    assert not at.exception, at.exception
    assert computed == []  # opening the page tests nothing
    at.button(key=stats_runs.CALCULATE_KEY).click().run()
    assert not at.exception, at.exception
    kinds = [kind for kind, _ in at.session_state[stats_runs._CACHE_KEY]]
    assert "groups" in kinds
    n = len(computed)
    assert n > 0
    at.session_state["period_rhythm_tab"] = "Period length"
    at.run()
    assert not at.exception, at.exception
    assert len(computed) == n  # the rerun reused every result


# --- "Calculate statistics": tests run only when asked -----------------------


def _press(fake_st, pressed):
    fake_st.session_state[stats_runs.CALCULATE_KEY] = pressed


def test_nothing_is_tested_until_calculate_is_pressed(fake_st, computed):
    pf = _per_fly()
    order = sorted(pf["Group"].unique())
    _press(fake_st, False)
    with stats_runs.route():
        assert _frames(pf, gs.WELCH, order) == [None] * len(COLUMNS)
    assert computed == []
    assert not _cached(fake_st)

    _press(fake_st, True)
    with stats_runs.route():
        pressed = _frames(pf, gs.WELCH, order)
    for a, b in zip(pressed, _direct(pf, gs.WELCH, order)):
        _same(a, b)


def test_calculated_results_stay_without_pressing_again(fake_st, computed):
    """A redraw, or going back to settings already calculated, keeps the results;
    new inputs (a group removed) are not tested until the button is pressed."""
    pf = _per_fly()
    order = sorted(pf["Group"].unique())
    with stats_runs.route():
        want = _frames(pf, gs.WELCH, order)
    n = len(computed)

    _press(fake_st, False)
    with stats_runs.route():
        for a, b in zip(_frames(pf, gs.WELCH, order), want):
            _same(a, b)
        fewer = pf[pf["Group"] != order[-1]]
        assert gs.compare_frame(fewer, "All Day", "Group", gs.WELCH, order=order[:-1]) is None
    assert len(computed) == n


def test_not_tested_keeps_each_tests_own_empty_value(fake_st):
    """None for one result, an empty list for vs_control, which returns a list."""
    _press(fake_st, False)
    rng = np.random.default_rng(1)
    per_fly = pd.DataFrame(
        {
            "group": ["ctrl"] * 6 + ["pulse"] * 6,
            "control_group": [None] * 6 + ["ctrl"] * 6,
            "zt": [0] * 12,
            "shift": rng.normal(size=12),
        }
    )
    vals = rng.normal(1, 1, size=8)
    with stats_runs.route():
        assert gs.vs_control(per_fly, "shift", gs.WELCH) == []
        assert gs.compare_to_zero(vals, gs.WELCH) is None
        assert gs.rayleigh(vals) is None
        before = pd.Series(vals, index=[f"f{i}" for i in range(8)])
        assert gs.compare_paired(before, before + 1, gs.WELCH) is None
        assert gs.compare_proportions({"a": (3, 8), "b": (6, 8)}) is None


def test_single_group_tests_match_group_stats_when_routed(routed):
    rng = np.random.default_rng(2)
    vals = rng.normal(1, 1, size=10)
    before = pd.Series(rng.normal(size=10), index=[f"f{i}" for i in range(10)])
    after = before + rng.normal(0.5, 1, size=10)
    calls = [
        lambda: gs.compare_to_zero(vals, gs.RANK, group="G", measure="m"),
        lambda: gs.compare_paired(before, after, gs.WELCH, labels=("pre", "post"), measure="m"),
        lambda: gs.rayleigh(vals, group="G", measure="m"),
    ]
    for call in calls:
        with _unrouted():
            want = call()
        _same(call(), want)
        _same(call(), want)  # the remembered copy, too
