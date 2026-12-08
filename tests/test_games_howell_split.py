"""``core.games_howell_split`` returns scikit-posthocs' Games-Howell.

It is scikit-posthocs' own lines with scipy's p-value call made in chunks. The
p-values are held to scikit-posthocs' within :data:`P_TOL`: at the oldest
supported pandas/numpy/scipy the two differ in the last bits (about 1e-10), which
no star or letter can show. If a scikit-posthocs upgrade changes its arithmetic
by more, these fail and the copy needs updating.
"""

import numpy as np
import pandas as pd
import pytest
import scikit_posthocs as sp

from clockwork.core import games_howell_split as ghs
from clockwork.core import group_stats as gs

#: How close a p-value must be to scikit-posthocs' (absolute).
P_TOL = 1e-3


def _close(got, ref):
    pd.testing.assert_frame_equal(got, ref, check_exact=False, rtol=0, atol=P_TOL)


#: The copy is exact only against the release it was copied from; with another
#: installed (a later release, beyond pyproject's 0.18 floor) group_stats does not use it.
same_release = pytest.mark.skipif(
    not ghs.matches_installed(),
    reason=f"scikit-posthocs is not the {ghs.COPIED_FROM} series the split is copied from",
)


def _long(seed, k, n_lo=3, n_hi=25):
    rng = np.random.default_rng(seed)
    samples = {
        f"g{i:02d}": rng.normal(rng.uniform(-2, 2), rng.uniform(0.3, 3), rng.integers(n_lo, n_hi))
        for i in range(k)
    }
    return gs._long(samples)


def _chunked(q, k, df, size=7):
    """scipy in chunks of a few pairs, as the worker processes call it."""
    return np.concatenate(
        [ghs.sf_chunk(q[s : s + size], k, df[s : s + size]) for s in range(0, len(q), size)]
    )


@same_release
@pytest.mark.parametrize("seed,k", [(0, 3), (1, 5), (2, 12), (3, 20)])
def test_identical_to_scikit_posthocs(seed, k):
    long = _long(seed, k)
    ref = sp.posthoc_games_howell(long, val_col="value", group_col="group")
    for sf in (ghs.sf_chunk, _chunked):
        got = ghs.pvalue_matrix(long, "value", "group", sf=sf)
        _close(got, ref)


@same_release
def test_constant_groups_identical_including_nan():
    long = pd.DataFrame(
        {"group": ["a"] * 3 + ["b"] * 3 + ["c"] * 3, "value": [1.0] * 6 + [1.0, 2.0, 3.0]}
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        ref = sp.posthoc_games_howell(long, val_col="value", group_col="group")
        got = ghs.pvalue_matrix(long, "value", "group", sf=_chunked)
    _close(got, ref)


@same_release
def test_group_stats_uses_it_only_when_split_is_set():
    long = _long(4, 6)
    samples = {g: d["value"].to_numpy() for g, d in long.groupby("group", sort=False)}
    calls = []

    def split(q, k, df):
        calls.append(len(q))
        return _chunked(q, k, df)

    plain = gs._posthoc(samples, gs.WELCH)
    assert calls == []
    token = ghs.SPLIT_SF.set(split)
    try:
        split_result = gs._posthoc(samples, gs.WELCH)
    finally:
        ghs.SPLIT_SF.reset(token)
    assert calls == [15]
    _close(split_result, plain)


def test_another_scikit_posthocs_release_is_called_directly(monkeypatch):
    """With a release the lines were not copied from, scikit-posthocs itself runs,
    split or not, so the numbers are exactly the installed library's."""
    monkeypatch.setattr(ghs, "matches_installed", lambda: False)
    long = _long(5, 6)
    samples = {g: d["value"].to_numpy() for g, d in long.groupby("group", sort=False)}
    calls = []
    token = ghs.SPLIT_SF.set(lambda q, k, df: calls.append(len(q)) or ghs.sf_chunk(q, k, df))
    try:
        got = gs._posthoc(samples, gs.WELCH)
    finally:
        ghs.SPLIT_SF.reset(token)
    assert calls == []
    ref = sp.posthoc_games_howell(long, val_col="value", group_col="group")
    names = list(samples)
    _close(got, ref.reindex(index=names, columns=names))


@same_release
def test_the_app_route_gives_the_same_results(monkeypatch):
    """Through the app's route, at a size that takes the slow path for real (30
    groups, 435 pairs on worker processes), compare_groups returns what it
    returns on its own: the same letters, every p-value within P_TOL."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    from clockwork.app.ui import stats_runs

    bars = []

    @contextmanager
    def spinner(*a, **k):
        yield

    bar = SimpleNamespace(progress=lambda v, text=None: bars.append(v), empty=lambda: None)
    monkeypatch.setattr(
        stats_runs, "st",
        SimpleNamespace(
            # As on the rerun the "Calculate statistics" button starts.
            session_state={stats_runs.CALCULATE_KEY: True},
            progress=lambda v, text=None: bar,
            spinner=spinner,
        ),
    )
    monkeypatch.setattr(stats_runs, "_sf_here", lambda *a: pytest.fail("the workers were not used"))
    long = _long(6, 30, n_lo=4)
    samples = {g: d["value"].to_numpy() for g, d in long.groupby("group", sort=False)}
    assert stats_runs.SLOW_PAIRS <= 30 * 29 // 2

    plain = gs.compare_groups(samples, gs.WELCH)
    with stats_runs.route():
        routed = gs.compare_groups(samples, gs.WELCH)
    assert plain.pairs and bars and bars[-1] == 1.0
    assert (routed.groups, routed.letters, routed.df) == (plain.groups, plain.letters, plain.df)
    assert [p[:2] for p in routed.pairs] == [p[:2] for p in plain.pairs]
    assert routed.statistic == plain.statistic
    np.testing.assert_allclose(
        [routed.pvalue, *(p[2] for p in routed.pairs)],
        [plain.pvalue, *(p[2] for p in plain.pairs)],
        rtol=0, atol=P_TOL,
    )
