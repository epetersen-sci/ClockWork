"""Save & export → Export data: every analysis's Excel workbook, from one place.

Choose per-fly sheets, group averages or both; tick the analyses; one workbook per
analysis is written into the working folder, optionally zipped as well. An
analysis that has not run (or whose large components were left out of a reloaded
file) is shown greyed out, with the reason.

The workbooks are :mod:`clockwork.pipeline.workbooks`, the same ones the save
buttons on the analysis pages and ``clockwork run`` write.
"""

import datetime
import os

import streamlit as st

from clockwork.app.ui.stats import export_control
from clockwork.core import dam_utilities
from clockwork.pipeline import workbooks

_LEVELS = {"per_fly": "Per fly", "group": "Group averages", "both": "Both"}
#: Bin widths that divide a day.
_BINS = (5, 10, 15, 20, 30, 60, 120)
#: What each workbook holds, for its checkbox's tooltip.
_WHAT = {
    "activity": "Daily totals and ZT-binned activity.",
    "sleep": "Daily sleep totals and ZT-binned sleep.",
    "sleep_bouts": "Bout counts and durations per fly, and every bout.",
    "sleep_states": "Short, intermediate and long sleep: totals, waveforms, initiation, gating.",
    "period": "Each method's period per fly; group mean period over rhythmic flies.",
    "rhythmicity": "Rhythm strength and the rhythmic call per fly, one sheet per method; % rhythmic.",
    "spectra": "Each fly's periodogram and autocorrelation curve.",
    "cwt_ridges": "The CWT period and power of each fly over time. Large and slow to write.",
    "scalograms": "The group-averaged CWT scalograms (Period → Scalograms).",
    "sleep_deprivation": "Baseline and recovery profiles, phase totals, rebound.",
    "phase_shift": "Group comparison by day, phase response, per-fly regression.",
    "ultradian": "Per-fly ultradian rhythmicity of each sleep state.",
    "sleep_wavelets": "Sleep-state scalograms and spectra (Sleep states → Scalograms). Large.",
}


def export_folder(ds):
    """``Data Exports<experiment>/`` in the working folder."""
    base = dam_utilities.resolve_export_dir(ds, st.session_state.get("working_dir"))
    return os.path.join(base, f"Data Exports{dam_utilities.experiment_suffix(ds)}")


def render(ds):
    st.subheader("Export data (Excel)")
    st.caption(
        "One workbook per analysis, each ending with a **Parameters** sheet that records "
        "every setting the analysis ran with, so it can be repeated from the workbook "
        "alone. Missing minutes are blank. Group sheets give Mean, SD and N per group; "
        "mean period is over rhythmic flies only."
    )

    level = st.segmented_control(
        "Data",
        list(_LEVELS),
        format_func=_LEVELS.get,
        default="both",
        key="data_export_level",
        persist_state="session",
        help="Per fly: one row per fly. Group averages: Mean, SD and N per group, with "
        "the statistics the figures show. Both: each on its own sheet.",
    ) or "both"

    available = workbooks.availability(ds)
    st.markdown("**Analyses**")
    chosen = []
    cols = st.columns(2)
    for i, analysis in enumerate(workbooks.ANALYSES):
        reason = available[analysis.key]
        with cols[i % 2]:
            ticked = st.checkbox(
                analysis.label,
                value=reason is None and analysis.key not in workbooks.HEAVY,
                disabled=reason is not None,
                key=f"data_export_{analysis.key}",
                help=reason or _WHAT.get(analysis.key),
            )
            if reason is not None:
                st.caption(reason)
            elif ticked:
                chosen.append(analysis.key)

    with st.expander("Options"):
        bin_minutes = st.select_slider(
            "ZT bin (minutes)", options=_BINS, value=30, key="data_export_bin", persist_state="session"
        )
        other_epoch = st.checkbox(
            "Also export the other lighting epoch",
            value=False,
            key="data_export_other_epoch",
            persist_state="session",
            help="Activity, sleep and sleep states default to LD. Ticked, DD is "
            "written too, on sheets of its own (e.g. 'Sleep ZT per fly - DD').",
        )
        per_minute = st.checkbox(
            "Per-minute sheets",
            value=False,
            key="data_export_per_minute",
            persist_state="session",
            help="Activity and sleep at every minute: one row per minute, "
            "one column per fly. Slow: about 45 s per sheet for 190 flies over 12 days.",
        )

    make_zip = st.checkbox(
        "Also make a ZIP file",
        value=False,
        key="data_export_zip",
        persist_state="session",
        help="The same workbooks in one .zip beside their folder, for sending.",
    )
    if "cwt_ridges" in chosen or per_minute:
        st.warning(
            "CWT over time and per-minute sheets are large: expect a minute or more "
            "and tens of MB per workbook.",
            icon=":material/hourglass:",
        )

    _ctrl = export_control()
    st.caption(
        "Group tests: "
        + (
            f"each group vs its control (**{_ctrl[0]} = {_ctrl[1]}**), as last chosen in "
            "the Statistics sidebar of an analysis page."
            if _ctrl
            else "all pairs. To test against a control, choose one in the Statistics "
            "sidebar of an analysis page."
        )
    )
    base = export_folder(ds)
    st.caption(f"Saved to a new folder in `{base}`.")
    if st.button("Export data", type="primary", disabled=not chosen, key="data_export_run"):
        folder = os.path.join(base, datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S"))
        options = workbooks.ExportOptions(
            level=level, other_epoch=other_epoch, bin_minutes=int(bin_minutes), per_minute=per_minute,
            control=export_control(),
        )
        bar = st.progress(0.0, text="Building workbooks…")

        def _progress(done, total, label):
            bar.progress(done / max(total, 1), text=f"Writing {label}…" if label else "Done")

        result = workbooks.export_workbooks(
            ds, chosen, options, folder, make_zip=make_zip, progress=_progress
        )
        bar.empty()
        st.session_state["_data_export_result"] = result

    result = st.session_state.get("_data_export_result")
    if result is not None:
        if result.files:
            st.success(f"Wrote {len(result.files)} workbook(s) to `{result.folder}`")
            st.markdown("\n".join(f"- `{p.name}`" for p in result.files))
        if result.zip_path is not None:
            st.success(f"ZIP: `{result.zip_path}`")
        for key, why in result.failed.items():
            st.error(f"{workbooks.BY_KEY[key].label} was not written: {why}")
