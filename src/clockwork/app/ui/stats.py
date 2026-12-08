"""The figure statistics in the app: the sidebar Statistics block, the notice line
under a tested figure, and the ``Stats`` sheet of its workbook.

The tests themselves are :mod:`clockwork.core.group_stats`; the marks on a figure
are :func:`clockwork.core.plotting.add_group_stats`.

The Statistics block is drawn only by pages that test groups. Its settings are
session-wide, like the group filter and the panel layout, so choosing "against a
control, genotype = mitoGFP" on one page keeps it chosen on the next. Every
figure works its statistics out afresh from the flies it draws.
"""

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from clockwork.app.ui import charts, stats_runs
from clockwork.core import dam_utilities
from clockwork.core import group_stats as gs

#: Session keys of the block's controls.
MODE_KEY = "stats_compare_mode"
COLUMN_KEY = "stats_control_column"
#: The chosen value is remembered per column: ``stats_control_value__genotype``.
VALUE_KEY_PREFIX = "stats_control_value__"

ALL_PAIRS = "all_pairs"
VS_CONTROL = "control"
_MODES = {ALL_PAIRS: "All pairs", VS_CONTROL: "Against a control"}
_CHOOSE = "Choose a control…"


@dataclass(frozen=True)
class StatsSettings:
    """What the Statistics block chose. ``column``/``value`` name the control
    (``genotype``/``mitoGFP``); ``in_panels`` says the column is the panels'
    compared factor, so each panel's own flies at that value are its control."""

    show: bool = True
    mode: str = ALL_PAIRS
    column: str | None = None
    value: str | None = None
    in_panels: bool = False
    #: The columns that define a group, for matching each group to its control.
    group_columns: tuple = ()

    @property
    def vs_control(self):
        """True when groups are tested against a chosen control."""
        return self.mode == VS_CONTROL and self.column is not None and self.value is not None

    @property
    def panel_control(self):
        """The compare level each panel's levels are tested against, or None."""
        return self.value if self.vs_control and self.in_panels else None

    @property
    def label(self):
        return f"{self.column} = {self.value}" if self.vs_control else None

    def key(self):
        """A hashable summary, for the cache keys of functions that test groups."""
        return (self.mode, self.column, self.value, self.in_panels, self.group_columns)


def family(recommended):
    """The test family a measure recommending ``recommended`` uses."""
    return gs.resolve_family(recommended)


def _keep_valid(key, options):
    if key in st.session_state and st.session_state[key] not in options:
        del st.session_state[key]


#: Session key of the control the last tested page used, for the workbooks.
EXPORT_CONTROL_KEY = "_stats_export_control"


def export_control():
    """``(column, value)`` of the control the Statistics block last chose (for the
    workbooks), or None when groups are compared in all pairs."""
    return st.session_state.get(EXPORT_CONTROL_KEY)


def statistics_sidebar(ds, facet_spec=None, *, compare=True):
    """Render the sidebar Statistics block and return :class:`StatsSettings`.

    ``compare=False`` draws only the "Show statistics on graphs" switch, for a
    page whose tests have a fixed design of their own (phase shift).
    """
    settings = _statistics_sidebar(ds, facet_spec, compare=compare)
    if compare:
        st.session_state[EXPORT_CONTROL_KEY] = (
            (settings.column, settings.value)
            if settings.vs_control and settings.column in settings.group_columns
            else None
        )
    return settings


def _statistics_sidebar(ds, facet_spec, *, compare):
    box = st.sidebar
    box.subheader("Statistics")
    box.button(
        "Calculate statistics",
        key=stats_runs.CALCULATE_KEY,
        icon=":material/calculate:",
        width="stretch",
        help="Runs the tests for what this page shows now. They do not run on "
        "their own: change the groups or the figures and the statistics clear "
        "until you press this again. Results are remembered, so settings you "
        "already calculated get theirs back without pressing it.",
    )
    show = box.toggle(
        "Show statistics on graphs",
        value=False,
        key=charts.SHOW_STATS_KEY,
        persist_state="session",
        help="Stars, brackets, letters and the name of the test, drawn on the "
        "figures. Off (the default) hides them; calculated results are still "
        "written under each figure and in its saved workbook. Saved images match "
        "what is shown.",
    )
    if not compare or not show:
        return _current(ds, facet_spec, show=bool(show), compare=compare)

    _keep_valid(MODE_KEY, list(_MODES))
    mode = box.radio(
        "Compare",
        list(_MODES),
        format_func=_MODES.get,
        key=MODE_KEY,
        persist_state="session",
        horizontal=True,
        help="All pairs tests every group against every other. Against a control "
        "tests each group only against its control, matched on the other group "
        "columns, with fewer tests and so more power for that question.",
    )
    if mode != VS_CONTROL:
        return StatsSettings(show=True, mode=ALL_PAIRS)

    columns, in_panels = _control_columns(ds, facet_spec)
    if not columns:
        box.caption("No grouping column to choose a control from.")
        return StatsSettings(show=True, mode=ALL_PAIRS)
    if in_panels:
        column = columns[0]
        box.caption(f"Control column: **{column}** (the factor compared in each panel).")
    else:
        _keep_valid(COLUMN_KEY, columns)
        column = box.selectbox(
            "Control column", columns, key=COLUMN_KEY, persist_state="session",
            help="The group column the control is a value of. Each group is "
            "tested against the group with that value and the same values in "
            "every other group column.",
        )
    values = _levels(ds, column)
    value_key = VALUE_KEY_PREFIX + column
    _keep_valid(value_key, [_CHOOSE] + values)
    value = box.selectbox(
        f"Control ({column})", [_CHOOSE] + values, key=value_key, persist_state="session",
    )
    if value == _CHOOSE:
        box.caption("Choose a control to test against it.")
        value = None
    return StatsSettings(
        show=True, mode=VS_CONTROL, column=column, value=value, in_panels=in_panels,
        group_columns=_group_coords(ds),
    )


def _group_coords(ds):
    return tuple(c for c in dam_utilities.get_group_coord_names(ds) if c in ds.coords)


def _current(ds, facet_spec, *, show, compare):
    """The settings in effect while the block's controls are hidden: still the
    remembered choice, so the notice and workbooks keep reporting it."""
    if not compare or st.session_state.get(MODE_KEY) != VS_CONTROL:
        return StatsSettings(show=show)
    columns, in_panels = _control_columns(ds, facet_spec)
    if not columns:
        return StatsSettings(show=show)
    column = columns[0] if in_panels else st.session_state.get(COLUMN_KEY, columns[0])
    if column not in columns:
        column = columns[0]
    value = st.session_state.get(VALUE_KEY_PREFIX + column)
    if value in (None, _CHOOSE) or value not in _levels(ds, column):
        value = None
    return StatsSettings(
        show=show, mode=VS_CONTROL, column=column, value=value, in_panels=in_panels,
        group_columns=_group_coords(ds),
    )


def _control_columns(ds, facet_spec):
    """``(columns, in_panels)``: with panels on, just the compared factor."""
    if facet_spec is not None and facet_spec.active:
        return [facet_spec.compare_by], True
    return list(_group_coords(ds)), False


def _levels(ds, column):
    from clockwork.core import facets

    if column not in ds.coords:
        return []
    return facets.order_levels(facets.fly_factor_table(ds)[column])


def control_map(settings, table, groups=None):
    """``{group: its control group}`` for a single figure of whole groups, or None
    when no control is chosen. ``table`` is :func:`facets.fly_factor_table`."""
    if not settings.vs_control or table is None or "group" not in table.columns:
        return None
    group_cols = [c for c in settings.group_columns if c in table.columns] or _group_columns(table)
    if settings.column not in group_cols:
        return None
    meta = dam_utilities.group_meta(table, group_cols)
    out = dam_utilities.matched_controls(meta, settings.column, settings.value)
    if groups is not None:
        wanted = {str(g) for g in groups}
        out = {g: c for g, c in out.items() if g in wanted or g in set(out.values())}
    return out


def control_first(spec, settings):
    """``spec`` with the control level first among the compared levels, when
    each panel is tested against its control; otherwise ``spec`` unchanged."""
    if spec is None or not spec.active or settings is None or settings.panel_control is None:
        return spec
    from dataclasses import replace

    rest = [v for v in spec.order.get(spec.compare_by, []) if v != settings.panel_control]
    return replace(spec, order={**spec.order, spec.compare_by: [settings.panel_control, *rest]})


def control_order(groups, control):
    """``groups`` in drawing order: against a control, each control is followed by
    the groups tested against it (groups without one come last); otherwise
    unchanged."""
    groups = [str(g) for g in groups]
    if not control:
        return groups
    present = set(groups)
    out = []
    for c in dict.fromkeys(v for v in (control.get(g) for g in groups) if v in present):
        out.append(c)
        out += [g for g in groups if control.get(g) == c and g != c]
    return out + [g for g in groups if g not in set(out)]


def _group_columns(table):
    """The columns that are constant within every group: the group's own columns."""
    cols = [c for c in table.columns if c != "group"]
    varying = table.groupby("group")[cols].nunique()
    return [c for c in cols if (varying[c] <= 1).all()]


def with_controls(settings, table, selected, facet_spec=None):
    """``selected`` plus the control groups its groups are tested against, so a
    control hidden by the group filter is still drawn and tested. Returns
    ``(groups, added)``."""
    selected = [str(g) for g in selected]
    if not settings.vs_control or table is None:
        return selected, []
    chosen = set(selected)
    if settings.in_panels and facet_spec is not None and facet_spec.active:
        keys = list(facet_spec.panel_by)
        shown = table[table["group"].isin(chosen)]
        if keys:
            wanted = set(map(tuple, shown[keys].astype(str).to_numpy()))
            is_ctrl = table[settings.column].astype(str) == settings.value
            key_ok = pd.Series(
                [tuple(r) in wanted for r in table[keys].astype(str).to_numpy()], index=table.index
            )
            extra = table.loc[is_ctrl & key_ok, "group"].astype(str)
        else:
            extra = table.loc[table[settings.column].astype(str) == settings.value, "group"].astype(str)
    else:
        cmap = control_map(settings, table) or {}
        extra = pd.Series([cmap.get(g) for g in selected], dtype=object).dropna()
    added = [g for g in dict.fromkeys(extra) if g not in chosen]
    return selected + added, added


def hidden_control_caption(added):
    if added:
        st.caption(
            "Shown although the group filter hides "
            f"{'it' if len(added) == 1 else 'them'}, as the control: {', '.join(added)}."
        )


def notice(results):
    """The one-line notice under a tested figure (nothing when no test ran)."""
    text = gs.combined_notice(results)
    if text:
        st.caption(text)


def sheet(results):
    """``("Stats", table)`` for a workbook's sheet list; the table is empty (and
    the sheet skipped) when no test ran."""
    return ("Stats", gs.stats_table(results))
