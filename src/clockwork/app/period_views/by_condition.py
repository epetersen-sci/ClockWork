"""One per-fly value by condition: a violin per group, or per facet panel.

Shared by the Period length and Rhythmicity tabs, which draw the same kind of
figure for different numbers (a period; a rhythm strength).
"""

import streamlit as st

from clockwork.app.ui import charts, facet_panels
from clockwork.app.ui import stats as stats_ui
from clockwork.core import facets, group_stats, plotting


def shown_groups(ctx):
    """The groups the tab draws: the sidebar's selection, plus the control groups
    it is tested against when the Statistics block names a control. Returns
    ``(groups, controls added)``."""
    settings = ctx.stats or stats_ui.StatsSettings()
    return stats_ui.with_controls(settings, ctx.facet_table, ctx.selected_groups, ctx.facet_spec)


def only_shown(per_fly, groups):
    """``per_fly`` narrowed to ``groups`` (by its ``group`` column)."""
    if not groups or "group" not in per_fly:
        return per_fly
    return per_fly[per_fly["group"].astype(str).isin({str(g) for g in groups})]


def render(ctx, per_fly, value_col, *, title, y_title, key, y_from_zero, family=group_stats.WELCH):
    """Draw ``per_fly[value_col]`` (one row per fly, ``fly_id`` and ``group``) with
    its group statistics, for the groups the sidebar shows. Returns the
    statistics shown (a list, possibly empty)."""
    settings = ctx.stats or stats_ui.StatsSettings()
    groups, added = shown_groups(ctx)
    per_fly = only_shown(per_fly, groups)
    if per_fly.empty or per_fly[value_col].notna().sum() == 0:
        st.info("No flies with a value for this selection.")
        return []
    family = stats_ui.family(family)
    if ctx.facet_spec.active:
        table = ctx.facet_table
        if groups and "group" in table:
            table = table[table["group"].astype(str).isin(set(groups))]
        panels = facets.resolve_panels(table, stats_ui.control_first(ctx.facet_spec, settings))
        results = group_stats.per_panel(
            per_fly, value_col, panels, family, id_col="fly_id", measure=title,
            control=settings.panel_control,
        )
        pairs = plotting.faceted_violins(
            per_fly,
            value_col,
            panels,
            facets.facet_colours(facets.layout_levels(panels)),
            id_col="fly_id",
            title=title,
            y_title=y_title,
            x_title=ctx.facet_spec.compare_by,
            shared_y=ctx.facet_spec.shared_y,
            y_from_zero=y_from_zero,
            stats=results,
        )
        facet_panels.render_panels(pairs, ctx.facet_spec, ctx.period_ds, key=key, filename=key)
        stats_ui.hidden_control_caption(added)
        stats_ui.notice(results)
        return [r for r in results if r is not None]
    df = per_fly.copy()
    df["group"] = df["group"].astype(str) if "group" in df else "All flies"
    control = stats_ui.control_map(settings, ctx.facet_table, df["group"].unique())
    result = group_stats.compare_frame(
        df, value_col, "group", family, measure=title, order=_order(df, control),
        control=control, control_label=settings.value,
    )
    fig, _ = plotting.group_violins(
        df, value_col, group_col="group", title=title, y_title=y_title, stats=result,
        groups=_order(df, control),
        y_from_zero=y_from_zero,
    )
    charts.plotly_chart(fig, width="stretch", theme=None, key=key)
    stats_ui.hidden_control_caption(added)
    stats_ui.notice([result])
    return [result] if result is not None else []


def _order(df, control):
    """Sorted groups; against a control, each control just before its groups."""
    return stats_ui.control_order(sorted(df["group"].astype(str).unique()), control)
