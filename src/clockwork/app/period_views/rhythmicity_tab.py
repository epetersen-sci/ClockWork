"""Rhythmicity tab: how many flies are rhythmic, and how strongly, by condition."""

import numpy as np
import streamlit as st

from clockwork.app import export_helpers as ex
from clockwork.app.period_views import by_condition
from clockwork.app.ui import stats as stats_ui
from clockwork.app.ui.period_context import dd_record_days
from clockwork.core import group_stats
from clockwork.core.rhythmicity_classification import (
    compare_thresholds,
    per_fly_classification_df,
    summarize_rhythmicity,
)

#: (algo, label, strength column in the per-fly table, axis title)
_STRENGTHS = (
    ("ac", "Autocorrelation", "ac_metric", "Rhythmicity index (RI)"),
    ("ls", "Lomb-Scargle", "ls_metric", "LS power"),
    ("cwt", "CWT", "cwt_metric", "CWT rhythmicity"),
)


def render(ctx):
    period_ds = ctx.period_ds
    per_fly = per_fly_classification_df(period_ds)
    classified = [c for c in ("ac_rhythmic", "ls_rhythmic", "cwt_rhythmic") if c in period_ds.coords]
    strengths = [s for s in _STRENGTHS if s[2] in per_fly.columns and per_fly[s[2]].notna().any()]
    if not strengths:
        st.info("No rhythm strengths yet — run a period analysis on the **Analysis** tab.")
        return

    # --- Strength by condition --------------------------------------------
    algo = st.segmented_control(
        "Strength from",
        [s[0] for s in strengths],
        format_func={s[0]: s[1] for s in strengths}.get,
        default=strengths[0][0],
        key="rhythm_strength_violin_algo",
        persist_state="session",
    ) or strengths[0][0]
    _, label, col, y_title = next(s for s in strengths if s[0] == algo)
    by_condition.render(
        ctx,
        per_fly,
        col,
        title=f"Rhythm strength ({label})",
        y_title=y_title,
        key=f"strength_violin_{algo}",
        y_from_zero=True,
    )

    # --- Classification summary -------------------------------------------
    st.markdown("#### Rhythmic flies by group")
    if not classified:
        st.info("Not classified yet — set a cutoff on the **Rhythmicity cutoff** tab.")
    else:
        groups, _ = by_condition.shown_groups(ctx)
        shown_ds = ex.only_groups(period_ds, groups)
        summary = summarize_rhythmicity(shown_ds)
        st.dataframe(summary, width="stretch", height=260)
        # One test per algorithm: does the share of rhythmic flies differ by group
        # (or from each group's control)?
        settings = ctx.stats or stats_ui.StatsSettings()
        control = stats_ui.control_map(settings, ctx.facet_table, groups)
        fraction_stats = [
            group_stats.compare_proportions(
                {
                    row["group"]: (row["n_rhythmic"], row["n_total"])
                    for _, row in block.iterrows()
                    if row["group"] != "ALL"
                },
                measure=f"Rhythmic flies ({algorithm})",
                control=control,
                control_label=settings.value,
            )
            for algorithm, block in summary.groupby("algorithm", sort=False)
        ]
        stats_ui.notice(fraction_stats)
        fraction_table = group_stats.stats_table(fraction_stats)
        if not fraction_table.empty:
            st.dataframe(fraction_table, width="stretch", hide_index=True)
        # The Rhythmicity workbook — the same builder as Save & export → Export
        # data: per method, each fly's strength, period, call and record length,
        # the % rhythmic per group, and the tests shown here.
        ex.save_workbook_button(
            "Save Rhythmicity workbook (.xlsx)",
            ex.only_groups(period_ds, ctx.selected_groups),
            "rhythmicity",
            key="dl_rhyth_group_summary",
        )
        with st.expander("Per-fly classification table"):
            table = by_condition.only_shown(per_fly, groups).copy()
            # Flag (never filter) each fly's DD record length against the floor, so
            # short records are visible per fly rather than silently dropped.
            days = dd_record_days(period_ds)
            table["record_days"] = [round(days.get(str(f), float("nan")), 2) for f in table["fly_id"]]
            table["below_floor"] = [
                bool(days.get(str(f), 0.0) < ctx.min_days_floor) for f in table["fly_id"]
            ]
            st.dataframe(table, width="stretch", height=300)
            st.caption("Saved, one sheet per method, in the Rhythmicity workbook above.")

    # --- Sensitivity --------------------------------------------------------
    with st.expander("Threshold sensitivity analysis"):
        st.markdown(
            "Sweep one algorithm's threshold to see how the rhythmic/arrhythmic call "
            "changes — a check on how much a conclusion depends on the cutoff."
        )
        sens_algo = st.selectbox(
            "Algorithm",
            options=[s[0] for s in strengths],
            format_func={"ls": "Lomb-Scargle (power)", "ac": "Autocorrelation (RI)", "cwt": "CWT (rhythmicity)"}.get,
            key="sens_algo",
        )
        lo_d, hi_d = {"ls": (0.001, 0.05), "ac": (0.05, 0.5), "cwt": (0.05, 0.8)}[sens_algo]
        c1, c2, c3 = st.columns(3)
        with c1:
            lo = st.number_input("Min threshold", 0.0, 1.0, float(lo_d), 0.005, format="%.4f", key="sens_min")
        with c2:
            hi = st.number_input("Max threshold", 0.0, 1.0, float(hi_d), 0.005, format="%.4f", key="sens_max")
        with c3:
            steps = st.slider("Number of steps", 3, 30, 10, key="sens_steps")
        if st.button("Run sensitivity analysis", key="run_sens"):
            try:
                st.session_state["_period_sens_df"] = compare_thresholds(
                    period_ds, algorithm=sens_algo, thresholds=list(np.linspace(lo, hi, steps))
                )
            except Exception as e:
                st.error(f"Sensitivity analysis error: {e}")
        sens = st.session_state.get("_period_sens_df")
        if sens is not None and not sens.empty:
            st.dataframe(sens, width="stretch")
            ex.save_excel_button(
                "Save sensitivity to working folder",
                [("sensitivity", sens)],
                period_ds,
                "rhythmicity_sensitivity",
                key="dl_rhyth_sens",
            )
