"""Shared export helpers: the 'Save to working folder' buttons, and the one
canonical layout for the wide ZT summary table.

Every line/bar graph's underlying data (the numbers actually plotted) is written
as an Excel workbook into the working folder — ``dam_utilities.resolve_export_dir`` (the
metadata file's directory on a raw load, or the ``.nc``'s directory on a reload,
so exports land next to the user's experiment files and survive a ``.nc`` reload)
— under a ``Graph Exports_<experiment>/`` subfolder, instead of a browser download.
The experiment name comes from the metadata file, so two runs sharing a working
folder do not overwrite each other. One button per graph; a confirmation shows the
written path.

Used by the Periodograms, Period Analysis, and Sleep and Activity pages so the
export mechanism is defined ONCE (no per-page drift). ``streamlit`` and
``dam_utilities`` are imported INSIDE the functions so this module always uses
whichever streamlit the calling page is running under, rather than binding one at
import time.

(This paragraph used to describe "the headless stub the page-smoke tests swap in".
There was no such stub and no such tests — the suite it referred to had been gone
long enough that only the comment remained. ``tests/`` now drives the real
streamlit through ``st.testing.v1.AppTest``, which needs no stub: under AppTest a
button is False until a test clicks it, so no file is written by accident.)

:func:`zt_group_summary_table` lives here for the same reason: Export data and
Sleep & activity both ship a group Mean/SD/N-per-ZT-bin table, and they had drifted
apart on both the casing and the column order of that header (see below). One
builder means they cannot drift again.
"""

import os

# The table shapes moved to pipeline/tables.py, where clockwork run and the Export
# Data tab use them too; re-exported here for the pages that call them through
# this module.
from clockwork.pipeline.tables import (  # noqa: F401
    ZT_STAT_ORDER,
    per_fly_wide,
    with_group_means,
    zt_group_summary_table,
)


def phase_slice(ds, phase):
    """Physically slice ``ds`` into an ``'LD'`` or ``'DD'`` dataset, using the
    split parameters recorded on ``ds`` itself.

    This is what the export pages use instead of the old
    ``st.session_state.dataset_LD`` / ``dataset_DD`` caches. Those were physical
    slices kept alongside the master, which meant four files had to keep them in
    sync and Sleep analysis had to regenerate them on every run. Re-slicing on
    demand costs a few seconds per export and cannot go stale.

    :func:`dam_utilities.select_phase` is NOT a substitute here. It returns a
    NaN-masked view over the *full* time axis, and both consumers need real
    equal-length per-board files: SCAMP's loader requires it, and a per-phase
    ``.nc`` is supposed to contain only that phase's timepoints.

    ``discard_first_dd_day`` is passed for DD only, matching how the split was
    originally applied on the Curate & split page — the LD epoch has no first-DD
    day to drop, and passing it there would be meaningless rather than harmless.
    """
    from clockwork.core import dam_utilities

    kwargs = {
        "phase": phase,
        "gap_threshold_minutes": int(ds.attrs.get("gap_threshold_minutes", 60)),
    }
    if phase == "DD":
        kwargs["discard_first_dd_day"] = bool(ds.attrs.get("split_discard_first_dd_day", 0))
    sliced = dam_utilities.split_xarray_dataset(ds, **kwargs)

    # No dtype repair needed. The trim used to cast integer vars to float so it
    # could write NaN sentinels, and this function cast them back — a round trip
    # that existed only because the masking could not express "missing" for an
    # int. _select_longest_segments now masks by dimension name and writes each
    # dtype's own sentinel (-1 for the int8 sleep masks), so they arrive here
    # already int8. Backlog item 16.
    return sliced


def _export_dir(ds, subfolder=None):
    """``Graph Exports_<experiment>/`` in the working folder, optionally one deeper.

    The folder carries the experiment's name (from the metadata file — see
    ``dam_utilities.experiment_suffix``) because a paired run keeps both metadata
    files in ONE working folder, so an unsuffixed ``Graph Exports/`` had the second
    experiment's figures overwriting the first's. A dataset with no experiment name
    still gets the plain ``Graph Exports/``.

    ``subfolder`` keeps one page's output together (``"Sleep_bouts"``) instead of
    every page emptying into one flat directory.
    """
    import streamlit as st

    from clockwork.core import dam_utilities

    base = dam_utilities.resolve_export_dir(ds, st.session_state.get("working_dir"))
    out = os.path.join(base, f"Graph Exports{dam_utilities.experiment_suffix(ds)}")
    if subfolder:
        out = os.path.join(out, subfolder)
    os.makedirs(out, exist_ok=True)
    return out


def save_csv_button(label, csv_text, ds, filename, key, *, help=None, subfolder=None):
    """Write pre-rendered text (a figure layout's JSON, say) into the working
    folder's ``Graph Exports/``. Returns the written path, or None."""
    import streamlit as st

    disabled = not csv_text
    if st.button(label, key=key, help=help, disabled=disabled):
        try:
            path = os.path.join(_export_dir(ds, subfolder), filename)
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(csv_text)
            st.success(f"Saved to `{path}`")
            return path
        except Exception as e:
            st.error(f"Export failed: {e}")
    return None


def _remember(key, message):
    """Keep a "saved" confirmation alive past the rerun that follows the click.

    ``st.success`` inside a button branch is drawn once and gone on the next
    rerun — and a rerun is exactly what a Streamlit button causes. For a workbook the
    message is a nicety; for a button that writes a dozen PNGs it is the only
    report of where they went, so it has to survive.
    """
    import streamlit as st

    st.session_state[f"_saved_note_{key}"] = message


def forget_saved_note(key):
    """Drop the remembered confirmation for ``key``, if there is one."""
    import streamlit as st

    st.session_state.pop(f"_saved_note_{key}", None)


def _show_remembered(key):
    """Redraw the remembered confirmation, if this button has one."""
    import streamlit as st

    note = st.session_state.get(f"_saved_note_{key}")
    if note:
        st.success(note)


def save_figures_png_button(label, figures, ds, key, *, scale=2, subfolder=None, help=None):
    """Write every ``(filename, plotly figure)`` in ``figures`` as a PNG, in one click.

    The modebar's own camera button downloads ONE figure into the browser's
    download folder, which no page can redirect (``ui.charts`` configures its name
    and resolution, which is as far as a web page may go). This is the other half:
    every figure on the page at once, written into the working folder beside the
    experiment's data like every other export here.

    Needs ``kaleido``, plotly's static image backend. It is a declared dependency, so
    a missing one means a broken environment rather than an optional extra — the
    error says which package and stays on screen.
    """
    import streamlit as st

    # A callable is built only when the button is pressed — for a figure that is
    # costly to assemble and rarely saved (a faceted layout's combined grid).
    build = figures if callable(figures) else None
    figures = [] if build else list(figures or [])
    if st.button(label, key=key, help=help, disabled=not (figures or build)):
        try:
            if build:
                figures = list(build() or [])
            out = _export_dir(ds, subfolder)
            paths = []
            for filename, fig in figures:
                path = os.path.join(out, filename)
                with open(path, "wb") as fh:
                    fh.write(fig.to_image(format="png", scale=scale))
                paths.append(path)
            _remember(key, f"Saved {len(paths)} PNG file(s) to `{out}`")
            _show_remembered(key)
            return paths
        except Exception as e:
            # kaleido >= 1 renders through a Chrome/Chromium it does not ship.
            # A missing browser is by far the likeliest failure on a fresh
            # install, and "install kaleido" (the old message) sent people to
            # fix a package that was already there.
            if type(e).__name__ == "ChromeNotFoundError" or "chrome" in str(e).lower():
                st.error(
                    f"PNG export failed: {e}. Static image export renders through "
                    "Chrome or Chromium. Install Google Chrome, or run "
                    "`plotly_get_chrome` once in this environment, then retry."
                )
            else:
                st.error(f"PNG export failed: {e}")
            return None
    _show_remembered(key)
    return None


#: The MIME type of an ``.xlsx`` handed to ``st.download_button``.
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _write_workbook(target, sheets):
    """Write ``(sheet_name, df)`` pairs to ``target``, a path or a binary buffer —
    :func:`clockwork.pipeline.workbooks.write_workbook`, the one writer every
    export uses."""
    from clockwork.pipeline.workbooks import write_workbook

    write_workbook(target, sheets)


def excel_bytes(sheets):
    """``(sheet_name, df)`` pairs as the bytes of an ``.xlsx``, for
    ``st.download_button``. Empty or None frames are skipped, as in
    :func:`save_excel_button`."""
    import io

    buf = io.BytesIO()
    _write_workbook(
        buf,
        [
            (name, df)
            for name, df in sheets
            if df is not None and not (hasattr(df, "empty") and df.empty)
        ],
    )
    return buf.getvalue()


def save_excel_button(label, sheets, ds, filename, key, *, help=None, subfolder=None):
    """Write a multi-sheet ``.xlsx`` into the working folder, in one click.

    ``filename`` is a STEM: ``.xlsx`` is appended when it carries no extension, so
    no caller has to remember the format it asked for.

    ``sheets`` is an iterable of ``(sheet_name, df)``, or a zero-argument callable
    returning one. An empty or None frame is skipped, so a sheet whose analysis
    produced nothing is simply absent rather than present and blank. Returns the
    written path, or None (not clicked / no sheets).

    **Pass a callable when a sheet is expensive to build.** The iterable form is
    evaluated on every rerun, because the argument is built before the button is
    rendered; the callable form runs only on the click. The sleep-SCAMP workbook's
    test sheet is the case that matters â€” it is a fifth of that page's cost, and
    computing it just to have a button sit unclicked is a fifth of every rerun.

    A workbook rather than a folder of CSVs because the sheets are read together â€”
    a summary, the per-fly values behind it, and the tests over those â€” and because
    a reader who opens one of three CSVs cannot tell it apart from the others. The
    confirmation is remembered like the PNG button's, since a click reruns the page
    and would otherwise take the only record of where the file went with it.

    Needs ``openpyxl``, which is a declared dependency: a missing one is a broken
    environment, not an optional extra, so the error names the package.
    """
    import streamlit as st

    def _resolve():
        built = sheets() if callable(sheets) else sheets
        return [
            (name, df)
            for name, df in (built or [])
            if df is not None and not (hasattr(df, "empty") and df.empty)
        ]

    # A callable is assumed to have something to write, since asking would mean
    # building it. The iterable form can be checked, so an empty one disables.
    has_sheets = True if callable(sheets) else bool(_resolve())
    if st.button(label, key=key, help=help, disabled=not has_sheets):
        try:
            resolved = _resolve()
            if not resolved:
                st.info("Nothing to export.")
                return None
            path = os.path.join(_export_dir(ds, subfolder), filename)
            # Callers name the workbook, not the format — they pass "sleep_totals",
            # not "sleep_totals.xlsx". Without this the file lands with no
            # extension, which Windows will not open and which looks for all the
            # world like a successful export: the button even reports where it
            # went.
            if not os.path.splitext(path)[1]:
                path += ".xlsx"
            _write_workbook(path, resolved)
            _remember(key, f"Saved {len(resolved)} sheet(s) to `{path}`")
            _show_remembered(key)
            return path
        except ImportError as e:
            # The one failure the package really explains. openpyxl is in
            # pyproject.toml, so a missing one is a broken environment rather
            # than an optional extra, and the error names it.
            st.error(
                f"Excel export failed: {e}. Writing .xlsx needs the `openpyxl` "
                "package (`pip install openpyxl`)."
            )
            return None
        except Exception as e:
            # Everything else reports ITSELF. This used to blame openpyxl for any
            # exception at all, so a pandas refusal to write MultiIndex columns
            # came out as "install openpyxl" — with openpyxl installed, and the
            # real cause nowhere on screen.
            st.error(f"Excel export failed: {e}")
            return None
    _show_remembered(key)
    return None


def save_group_average_scalograms(group_averages, out_dir, ds=None):
    """Write one PNG + CSV per group-averaged scalogram; see
    :func:`clockwork.pipeline.scalograms.save_group_average_scalograms`, which
    ``clockwork run`` calls too."""
    from clockwork.pipeline.scalograms import save_group_average_scalograms as _save

    return _save(group_averages, out_dir, ds=ds)


def save_workbook_button(
    label, ds, analysis, key, *, bin_minutes=30, custom_window=None, other_epoch=False, help=None
):
    """Save one analysis's workbook — the one Save & export → Export data writes —
    from this page's view of the data.

    The page's shortcut and the central export are the same builder
    (:func:`clockwork.pipeline.workbooks.build_workbook`), so they cannot offer
    different tables. ``ds`` is the page's view: its group selection, and its
    lighting epoch when the page shows one, which the file name then carries.
    Written into ``Data Exports<experiment>/`` in the working folder.
    """
    import streamlit as st

    from clockwork.app.data_export_view import export_folder
    from clockwork.app.ui import stats_runs
    from clockwork.core.dataset_meta import PHASE_DD, PHASE_LD, dataset_phase
    from clockwork.pipeline import workbooks

    reason = workbooks.availability(ds).get(analysis)
    if st.button(label, key=key, help=help or reason, disabled=reason is not None):
        try:
            folder = export_folder(ds)
            os.makedirs(folder, exist_ok=True)
            name = workbooks.workbook_filename(ds, analysis)
            epoch = dataset_phase(ds)
            if epoch in (PHASE_LD, PHASE_DD) and analysis in ("activity", "sleep", "sleep_bouts", "sleep_states"):
                name = name.replace(".xlsx", f"_{epoch}.xlsx")
            path = os.path.join(folder, name)
            sheets = workbooks.build_workbook(
                ds,
                analysis,
                workbooks.ExportOptions(
                    bin_minutes=int(bin_minutes), custom_window=custom_window, other_epoch=other_epoch,
                    control=_stats_control(),
                ),
                # The tests this page has already drawn, not a second run of them.
                compare_frame=stats_runs.compare_frame,
            )
            workbooks.write_workbook(path, sheets)
            _remember(key, f"Saved {len(sheets)} sheet(s) to `{path}`")
        except Exception as e:
            st.error(f"Excel export failed: {e}")
            return None
    _show_remembered(key)
    return None


def _stats_control():
    """The control the sidebar's Statistics block chose, for a workbook's tests."""
    from clockwork.app.ui.stats import export_control

    return export_control()


def only_groups(ds, groups):
    """``ds`` narrowed to the flies of ``groups`` (all of them when ``groups`` is
    empty or the dataset has no ``group``): the selection a page shows, for its
    save button."""
    import numpy as np

    if not groups or "group" not in ds.coords:
        return ds
    keep = np.isin(np.asarray(ds["group"].values).astype(str), [str(g) for g in groups])
    return ds.isel(id=np.flatnonzero(keep)) if keep.any() else ds
