"""Run the app's group comparisons once, remember them, and show progress.

The tests themselves are :func:`clockwork.core.group_stats.compare_frame`, which
calls statsmodels, scipy and scikit-posthocs unchanged. This module only decides
WHEN they run.

Why it exists: Games-Howell gets each pair's p-value from
``scipy.stats.studentized_range``, which runs its own numerical integral for
every pair, about 20 ms each. A figure of k groups has k(k-1)/2 pairs, so 84
groups is 3,486 integrals, roughly a minute for one figure. Before this module a
page ran those tests again on every rerun (a widget change, a tab switch), its
save-workbook button ran them all a second time, and nothing showed while it
waited.

So:

* **Remembered.** A result is kept for the session, keyed on what was tested:
  the group labels and values, the group order, the test family and any other
  test option (a control, say). Not on the labels the result is shown under, so
  a page's figure and its workbook share one test even though the workbook calls
  the measure "Activity All Day (LD)" and the figure "Total". Changing the group
  selection or the bin size changes the values, so those rerun.
* **On every core.** A slow test's pairs are split into chunks and their
  p-values computed in worker processes, one per core but one
  (:mod:`clockwork.core.games_howell_split`: scikit-posthocs' own lines, the
  same scipy call per pair, bit-for-bit the same result). Threads would not help:
  scipy holds the interpreter lock while it integrates.
* **Visible.** When the work is slow, a progress bar counts the pairs compared
  and a spinner shows the time elapsed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import sys
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager

import numpy as np
import pandas as pd
import streamlit as st

from clockwork.core import games_howell_split
from clockwork.core import group_stats as gs

_CACHE_KEY = "_group_stats_results"
#: Results kept per session; the oldest is dropped beyond this.
_MAX_ENTRIES = 64
#: From this many pairs a Games-Howell post-hoc takes seconds (about 20 ms a
#: pair), which is when the work goes to worker processes and progress is shown.
#: Dunn's test (the rank family) is fast at any size.
SLOW_PAIRS = 300


def _frozen(value):
    """A stable, hashable stand-in for a test option (dicts in any order)."""
    if isinstance(value, dict):
        return tuple(sorted(((str(k), _frozen(v)) for k, v in value.items())))
    if isinstance(value, (list, tuple)):
        return tuple(_frozen(v) for v in value)
    return value if isinstance(value, (str, int, float, bool, type(None))) else repr(value)


def _key(df, col, group_col, family, order, options):
    # The values only: hash_pandas_object leaves the column names out.
    values = pd.util.hash_pandas_object(
        df[[group_col, col]].assign(**{group_col: df[group_col].astype(str)}), index=False
    )
    digest = hashlib.sha1(values.to_numpy().tobytes()).hexdigest()
    return (digest, family, tuple(order) if order is not None else None, _frozen(options))


def _n_groups(df, group_col, order):
    return len(order) if order is not None else df[group_col].astype(str).nunique()


def _is_slow(df, group_col, family, order, options):
    # Against a control there is no Games-Howell: one test per group, fast.
    if options.get("control") is not None:
        return False
    k = _n_groups(df, group_col, order)
    return family == gs.WELCH and k * (k - 1) // 2 >= SLOW_PAIRS


def _labelled(result, measure, panel):
    """The cached result under this caller's own labels."""
    if result is None:
        return None
    return dataclasses.replace(result, measure=measure, panel=panel)


@contextmanager
def _workers_skip_page():
    """Start worker processes without them re-running the page.

    A new process on Windows (and macOS) re-imports the parent's ``__main__``
    module before doing anything else, and Streamlit runs each page AS
    ``__main__``. Left alone, every worker re-ran the page, failed without a
    session (no dataset) and took the pool down with it. Workers start inside
    ``submit``, so for that moment ``__main__`` is an empty module and they
    import only what ``_run`` needs.
    """
    page = sys.modules.get("__main__")
    sys.modules["__main__"] = types.ModuleType("__main__")
    try:
        yield
    finally:
        sys.modules["__main__"] = page


def _run(frame, col, group_col, family, order, options):
    """One comparison. Module-level so a worker process can import it."""
    return gs.compare_frame(frame, col, group_col, family, order=order, **options)


def compare_columns(per_fly, columns, group_col, family, *, order=None, measures=None, **options):
    """:func:`group_stats.compare_frame` for each of ``columns`` of ``per_fly``,
    one result per column in the same order, each labelled with its entry of
    ``measures``. ``options`` go to ``compare_frame`` as they are.

    Results already computed this session are reused. The rest run together,
    with a progress bar when they are slow enough to need one.
    """
    measures = list(measures) if measures is not None else list(columns)
    panel = options.pop("panel", None)
    cache = st.session_state.setdefault(_CACHE_KEY, {})
    keys = [_key(per_fly, c, group_col, family, order, options) for c in columns]
    jobs, queued = [], set()
    for i, (c, key) in enumerate(zip(columns, keys)):
        if key not in cache and key not in queued:
            queued.add(key)
            jobs.append((i, per_fly[[group_col, c]], c))

    if jobs and not _is_slow(per_fly, group_col, family, order, options):
        for i, frame, col in jobs:
            cache[keys[i]] = _run(frame, col, group_col, family, order, options)
    elif jobs:
        _run_with_progress(jobs, keys, cache, per_fly, group_col, family, order, options)

    out = [_labelled(cache[k], m, panel) for k, m in zip(keys, measures)]
    while len(cache) > _MAX_ENTRIES:
        cache.pop(next(iter(cache)))
    return out


def compare_frame(df, value_col, group_col, family, *, order=None, measure=None, **options):
    """:func:`group_stats.compare_frame`, remembered: the same arguments and the
    same result, reusing a test this session has already run on the same values.

    Handed to :func:`clockwork.pipeline.workbooks.build_workbook` by the pages'
    save buttons, so a workbook reuses the tests its page has just drawn.
    """
    if df is None or df.empty or value_col not in df.columns:
        return None
    return compare_columns(
        df, [value_col], group_col, family, order=order, measures=[measure], **options
    )[0]


def _run_with_progress(jobs, keys, cache, per_fly, group_col, family, order, options):
    """The slow tests, one after another, each with its pairs spread over worker
    processes; the bar counts pairs."""
    k = _n_groups(per_fly, group_col, order)
    n_pairs = max(k * (k - 1) // 2, 1)
    total = len(jobs)
    state = {"test": 0, "pairs": 0}

    def show():
        test = f"test {state['test'] + 1} of {total}, " if total > 1 else ""
        bar.progress(
            min((state["test"] + state["pairs"] / n_pairs) / total, 1.0),
            text=f"Statistics: {test}{k} groups — {state['pairs']:,} of {n_pairs:,} "
            "pairs compared",
        )

    bar = st.progress(0.0)
    show()
    with st.spinner(
        "Running Welch ANOVA + Games-Howell. With this many groups it takes a while; "
        "the results are kept, so this runs once for these settings.",
        show_time=True,
    ):
        workers = max(1, (os.cpu_count() or 2) - 1)
        try:
            pool = ProcessPoolExecutor(max_workers=workers)
        except Exception:
            pool = None  # no worker processes to be had: scipy in this process
        try:
            for n, (i, frame, col) in enumerate(jobs):
                state.update(test=n, pairs=0)
                show()
                split = _split_sf(pool, workers, state, show) if pool is not None else None
                token = games_howell_split.SPLIT_SF.set(split)
                try:
                    cache[keys[i]] = _run(frame, col, group_col, family, order, options)
                finally:
                    games_howell_split.SPLIT_SF.reset(token)
                state["pairs"] = n_pairs  # done, whether or not a post-hoc ran
                show()
        finally:
            if pool is not None:
                pool.shutdown(cancel_futures=True)
    bar.empty()


#: Chunks of pairs per worker. Several each keep every core busy to the end and
#: move the progress bar often (84 groups, 15 workers: 60 chunks of ~58 pairs).
_CHUNKS_PER_WORKER = 4


def _split_sf(pool, workers, state, show):
    """``scipy.stats.studentized_range.sf`` over chunks of pairs in ``pool``."""

    def sf(q, k, df):
        out = np.empty(len(q))
        chunks = [c for c in np.array_split(np.arange(len(q)), workers * _CHUNKS_PER_WORKER) if len(c)]
        try:
            with _workers_skip_page():
                futures = {
                    pool.submit(games_howell_split.sf_chunk, q[c], k, df[c]): c for c in chunks
                }
            for fut in as_completed(futures):
                c = futures[fut]
                out[c] = fut.result()
                state["pairs"] += len(c)
                show()
        except Exception:
            # The pool broke (a worker killed, say): the same call here, all at once.
            out[:] = _sf_here(q, k, df)
            state["pairs"] = len(q)
            show()
        return out

    return sf


def _sf_here(q, k, df):
    return games_howell_split.sf_chunk(q, k, df)
