"""Run the app's group comparisons once, remember them, and show progress.

The tests are :mod:`clockwork.core.group_stats`, which calls statsmodels, scipy
and scikit-posthocs unchanged. This module only decides WHEN they run. The app's
entry point (``ClockWork.py``) wraps every page in :func:`route`, which sets
:data:`group_stats.RUNNER <clockwork.core.group_stats.RUNNER>` for the run, so
every page's tests come through here: the figures, the facet panels and the
save-workbook buttons alike. Without it (the CLI, the pipeline) group_stats
computes directly.

Why it exists: Games-Howell gets each pair's p-value from
``scipy.stats.studentized_range``, which runs its own numerical integral for
every pair, about 20 ms each. A figure of k groups has k(k-1)/2 pairs, so 84
groups is 3,486 integrals, roughly a minute for one figure. Without this a page
ran those tests again on every rerun (a widget change, a tab switch), its
save-workbook button ran them all a second time, and nothing showed while it
waited.

So:

* **Remembered.** A result is kept for the session, keyed on what was tested:
  the values in each group, the group order, the test family and any other test
  option (the controls, say). Not on the labels the result is shown under, so a
  page's figure and its workbook share one test even though the workbook calls
  the measure "Activity All Day (LD)" and the figure "Total". Changing the group
  selection or the bin size changes the values, so those rerun.
* **On every core.** A slow test's pairs are split into chunks and their
  p-values computed in worker processes, one per core but one
  (:mod:`clockwork.core.games_howell_split`: scikit-posthocs' own lines, the
  same scipy call per pair, bit-for-bit the same result). Threads would not help:
  scipy holds the interpreter lock while it integrates. The workers start with
  the run's first slow test and stop when the run ends.
* **On request.** A test runs only on the rerun the sidebar's *Calculate
  statistics* button starts (:data:`CALCULATE_KEY`). Any other rerun gets the
  result remembered for the same inputs, or "not tested" (None, or ``[]`` for
  ``vs_control``): removing a group or redrawing a figure no longer starts the
  tests again, and the figure is drawn without statistics until the button is
  pressed. The save-workbook buttons write the results already calculated.
* **Visible.** When the work is slow, a progress bar counts the pairs compared
  and a spinner shows the time elapsed. A share-of-flies test (its Monte Carlo
  omnibus takes seconds with many groups) shows the spinner alone. Tests
  against a control are one quick test per group: they show nothing.
"""

from __future__ import annotations

import copy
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
#: Results kept per session; the least recently used is dropped beyond this.
_MAX_ENTRIES = 64
#: From this many pairs a Games-Howell post-hoc takes seconds (about 20 ms a
#: pair), which is when the work goes to worker processes and progress is shown.
#: Dunn's test (the rank family) is fast at any size.
SLOW_PAIRS = 300
#: group_stats' ``kind`` for an all-groups share-of-flies test.
_PROPORTIONS = "proportions"
#: Session key of the sidebar's "Calculate statistics" button (``ui/stats.py``):
#: True for the one rerun its click starts.
CALCULATE_KEY = "calculate_statistics"
#: What a test returns when it has not been calculated: None, but a list for
#: the kinds that return one.
_NOT_TESTED = {"vs_control": []}


def calculate_requested():
    """True on the rerun started by the "Calculate statistics" button."""
    return bool(st.session_state.get(CALCULATE_KEY, False))


@contextmanager
def route():
    """Send every group_stats test of this script run through :func:`_Run`."""
    run = _Run()
    token = gs.RUNNER.set(run)
    try:
        yield run
    finally:
        gs.RUNNER.reset(token)
        run.close()


def _feed(h, value):
    """Hash ``value`` (group_stats' ``inputs``) into ``h``, type by type."""
    if isinstance(value, np.ndarray):
        h.update(f"a{value.dtype.str}{value.shape}".encode())
        h.update(np.ascontiguousarray(value).tobytes())
    elif isinstance(value, pd.DataFrame):
        h.update(f"f{list(map(str, value.columns))}{list(map(str, value.dtypes))}".encode())
        h.update(pd.util.hash_pandas_object(value, index=False).to_numpy().tobytes())
    elif isinstance(value, (tuple, list)):
        h.update(f"t{len(value)}(".encode())
        for v in value:
            _feed(h, v)
        h.update(b")")
    else:
        h.update(f"{type(value).__name__}:{value!r};".encode())


def _digest(inputs):
    h = hashlib.sha1()
    _feed(h, inputs)
    return h.hexdigest()


class _Run:
    """group_stats' runner for one script run: the session's results, and worker
    processes for the slow tests, started on the first and closed by
    :meth:`close`."""

    def __init__(self):
        self._pool = None
        self._workers = max(1, (os.cpu_count() or 2) - 1)
        self._no_pool = False

    def __call__(self, kind, inputs, compute, n_pairs):
        cache = st.session_state.setdefault(_CACHE_KEY, {})
        key = (kind, _digest(inputs))
        if key in cache:
            cache[key] = cache.pop(key)  # the most recently used, last
        elif not calculate_requested():
            return copy.deepcopy(_NOT_TESTED.get(kind))
        else:
            if n_pairs >= SLOW_PAIRS:
                result = self._with_progress(compute, n_pairs)
            elif kind == _PROPORTIONS:
                # Spinners appear only after half a second: none for a quick one.
                with st.spinner("Comparing the share of flies across groups…", show_time=True):
                    result = compute()
            else:
                result = compute()
            cache[key] = copy.deepcopy(result)
            while len(cache) > _MAX_ENTRIES:
                cache.pop(next(iter(cache)))
        # A copy: a caller may change what it is given (Holm adjusts in place).
        return copy.deepcopy(cache[key])

    def _pool_or_none(self):
        if self._pool is None and not self._no_pool:
            try:
                self._pool = ProcessPoolExecutor(max_workers=self._workers)
            except Exception:
                self._no_pool = True  # no worker processes to be had: scipy here
        return self._pool

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)
            self._pool = None

    def _with_progress(self, compute, n_pairs):
        """One slow test, its pairs spread over worker processes; the bar counts
        pairs. Where the pairs cannot be split (another scikit-posthocs release,
        or no worker processes) nothing would move the bar, so the test runs here
        under the spinner alone, its elapsed time showing it is still working."""
        if not games_howell_split.matches_installed() or self._pool_or_none() is None:
            with st.spinner(
                "Running Welch ANOVA + Games-Howell on one core. With this many "
                "groups it takes a while; the results are kept, so this runs once "
                "for these settings.",
                show_time=True,
            ):
                return compute()
        k = int(round((1 + (1 + 8 * n_pairs) ** 0.5) / 2))
        state = {"pairs": 0}

        def show():
            bar.progress(
                min(state["pairs"] / n_pairs, 1.0),
                text=f"Statistics: {k} groups — {state['pairs']:,} of {n_pairs:,} pairs compared",
            )

        bar = st.progress(0.0)
        show()
        with st.spinner(
            "Running Welch ANOVA + Games-Howell. With this many groups it takes a while; "
            "the results are kept, so this runs once for these settings.",
            show_time=True,
        ):
            split = _split_sf(self._pool, self._workers, state, show)
            token = games_howell_split.SPLIT_SF.set(split)
            try:
                result = compute()
            finally:
                games_howell_split.SPLIT_SF.reset(token)
            state["pairs"] = n_pairs  # done, whether or not a post-hoc ran
            show()
        bar.empty()
        return result


@contextmanager
def _workers_skip_page():
    """Start worker processes without them re-running the page.

    A new process on Windows (and macOS) re-imports the parent's ``__main__``
    module before doing anything else, and Streamlit runs each page AS
    ``__main__``. Left alone, every worker re-ran the page, failed without a
    session (no dataset) and took the pool down with it. Workers start inside
    ``submit``, so for that moment ``__main__`` is an empty module and they
    import only what ``sf_chunk`` needs.
    """
    page = sys.modules.get("__main__")
    sys.modules["__main__"] = types.ModuleType("__main__")
    try:
        yield
    finally:
        sys.modules["__main__"] = page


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
