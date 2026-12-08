"""Games-Howell with its p-values computed in chunks, so they can run on many cores.

``scikit_posthocs.posthoc_games_howell`` works out every pair's statistic and
Welch degrees of freedom, then makes ONE call to
``scipy.stats.studentized_range.sf`` for all the pairs. That call evaluates each
pair separately with an adaptive integral of its own (about 20 ms a pair), so it
is the whole cost: 84 groups is 3,486 pairs, about a minute, on one core, and
there is no way to hand scikit-posthocs a share of the pairs.

This module is :func:`pvalue_matrix`: the lines of ``posthoc_games_howell``
(scikit-posthocs 0.18.0) copied as they are, with that one scipy call made
through ``sf``, which the app splits into chunks of pairs for worker processes
(:mod:`clockwork.app.ui.stats_runs`). The p-values are still scipy's, one pair at
a time, so they are those scikit-posthocs returns: bit-for-bit at current
pandas/numpy/scipy, and within about 1e-10 at the oldest supported versions
(``tests/test_games_howell_split.py`` holds them to within 0.001).

:mod:`group_stats` uses it only while :data:`SPLIT_SF` is set AND the installed
scikit-posthocs is the release these lines were copied from
(:func:`matches_installed`); everywhere else it calls scikit-posthocs itself.
Releases differ in this arithmetic (0.17.1 disagrees with 0.18.0 around 1e-10,
relative), so with any other version the copy would no longer give exactly the
installed library's numbers.
"""

from __future__ import annotations

import contextvars
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

import numpy as np
from pandas import DataFrame
from scipy import stats as ss

#: The scikit-posthocs release series :func:`pvalue_matrix` is copied from.
COPIED_FROM = "0.18"


@lru_cache(maxsize=1)
def matches_installed():
    """True when the installed scikit-posthocs is the :data:`COPIED_FROM` series.
    Otherwise the split is not used: slower, but exactly the library's numbers."""
    try:
        installed = version("scikit-posthocs")
    except PackageNotFoundError:
        return False
    return installed == COPIED_FROM or installed.startswith(COPIED_FROM + ".")

#: ``sf(q, k, df) -> p`` for arrays q and df, standing in for
#: ``scipy.stats.studentized_range.sf`` (computing it with that function). Set by
#: the app for the duration of a slow comparison; None means "use scikit-posthocs".
SPLIT_SF = contextvars.ContextVar("games_howell_split_sf", default=None)


def sf_chunk(q, k, df):
    """scipy's survival function for one chunk of pairs. Module-level, so a worker
    process can import it."""
    return ss.studentized_range.sf(q, k, df)


def _numeric_array(values):
    # scikit_posthocs._posthocs.__numeric_array
    dtype = getattr(values.dtype, "numpy_dtype", None)
    if dtype is None:
        return values.to_numpy()
    if dtype.kind in "biu" and values.hasnans:
        dtype = float
    return values.to_numpy(dtype=dtype, na_value=np.nan)


def pvalue_matrix(a, val_col, group_col, sf=sf_chunk):
    """``scikit_posthocs.posthoc_games_howell(a, val_col, group_col)`` with the
    p-values from ``sf`` (default: scipy in one call, exactly as scikit-posthocs).

    ``a`` is the long frame, one row per fly, as ``group_stats`` passes it.
    """
    # __convert_to_df, DataFrame branch
    x = a.loc[:, [val_col, group_col]].copy()
    x = x.dropna(subset=[group_col])
    # posthoc_games_howell(sort=True), unchanged from here to the return
    x = x.sort_values(by=[group_col], ascending=True)

    groups = x[group_col].unique()
    k = groups.size
    x_grouped = x.groupby(group_col, observed=True)[val_col]
    ni = x_grouped.count()
    xi = x_grouped.mean()
    si = x_grouped.var()

    vs = np.zeros((k, k), dtype=float)
    tri_upper = np.triu_indices(vs.shape[0], 1)
    tri_lower = np.tril_indices(vs.shape[0], -1)
    vs[:, :] = 0

    counts = _numeric_array(ni.reindex(groups))
    means = _numeric_array(xi.reindex(groups))
    variances = _numeric_array(si.reindex(groups))
    i, j = tri_upper
    A = variances[i] / counts[i] + variances[j] / counts[j]
    q_values = (means[i] - means[j]) / np.sqrt(A) * np.sqrt(2.0)
    df = A**2.0 / (
        variances[i] ** 2.0 / (counts[i] ** 2.0 * (counts[i] - 1.0))
        + variances[j] ** 2.0 / (counts[j] ** 2.0 * (counts[j] - 1.0))
    )
    vs[tri_upper] = sf(np.abs(q_values), k, df)

    vs[tri_lower] = np.transpose(vs)[tri_lower]
    np.fill_diagonal(vs, 1)
    return DataFrame(vs, index=groups, columns=groups)
