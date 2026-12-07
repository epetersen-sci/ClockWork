"""Sidebar display filters.

Two pages grew near-identical "Filter Groups" sidebars with different fallback
behaviour: Periodograms falls back to the ``genotype`` coord and then to a single
pooled group, while Sleep & activity handles only ``group`` and actually
``.sel()``s the dataset down. Sharing the implementation stops them drifting
further apart.

**Both pages share one session key**, :data:`DISPLAY_GROUPS_KEY`. They used to
carry a key each (``pgram_groups`` and ``viz_groups``), so narrowing to two
genotypes on Periodograms and then switching to Sleep & activity silently put
all six back — which surprised people, since the sidebar looks like one control
that follows you between pages. It now is one.

The two call sites still differ in what they do with the selection —
Sleep & activity passes ``subset=True`` and gets a ``.sel()``ed dataset back,
Periodograms filters by hand — and that asymmetry is fine. Only the key is
shared.

The key alone does not survive a page switch: Streamlit drops a keyed widget's
value once the widget stops being rendered. ``persist_state="session"`` is the
built-in fix and is what this module uses.

Note these are *display* filters: they subset a page-local view for plotting. The
filter on Groups & subsets is a different thing entirely — it replaces the master
dataset and invalidates every downstream cache.
"""

import numpy as np
import streamlit as st

#: The one app-wide session key behind every display group filter. Passed
#: explicitly by each call site rather than defaulted, so a page that genuinely
#: wants its own private selection has to say so.
DISPLAY_GROUPS_KEY = "display_groups"

#: How the groups are picked: one pill row per group column, or group by group.
BY_COLUMN = "By column"
BY_GROUP = "One by one"
#: Above this many groups a dataset grouped by two or more columns opens on
#: :data:`BY_COLUMN`: 84 genotype × sex × temperature groups did not fit the
#: multiselect without scrolling, while its 14 genotypes fit in a few pill rows.
MANY_GROUPS = 20


def resolve_group_coord(ds):
    """Return the coord to group by: ``group``, else ``genotype``, else None."""
    if "group" in ds.coords:
        return "group"
    if "genotype" in ds.coords:
        return "genotype"
    return None


def group_filter_sidebar(ds, key, *, label=None, subset=False, help=None):
    """Render the sidebar group multiselect and return
    ``(group_values, all_groups, selected_groups, ds)``.

    ``group_values`` is a per-fly array of labels aligned to ``ds['id']``.
    With ``subset=True`` the returned ``ds`` is sliced to the selected groups;
    otherwise it is returned unchanged and the caller filters however it likes.
    """
    coord = resolve_group_coord(ds)

    if coord is None:
        n = ds.sizes["id"]
        return np.array(["All flies"] * n), ["All flies"], ["All flies"], ds

    group_values = np.asarray([str(v) for v in ds[coord].values])
    all_groups = sorted(set(group_values.tolist()))

    st.sidebar.subheader("Filter groups")
    columns = _group_columns(ds) if coord == "group" else []
    mode = BY_GROUP
    if len(columns) >= 2:
        mode = st.sidebar.segmented_control(
            "Choose groups",
            [BY_COLUMN, BY_GROUP],
            default=BY_COLUMN if len(all_groups) > MANY_GROUPS else BY_GROUP,
            key=f"{key}__mode",
            persist_state="session",
            help="By column keeps every group whose values are all ticked; one by "
            "one lists each group.",
        ) or BY_GROUP
    if mode == BY_COLUMN:
        selected = _by_column(ds, columns, group_values, all_groups, key)
        if subset:
            ds = _subset(ds, group_values, selected, all_groups)
        return group_values, all_groups, selected, ds
    # Sharing `key` between the two pages is not enough on its own: by default a
    # keyed widget's value is dropped as soon as the widget stops being rendered,
    # and a page switch is exactly that — so a selection made on Periodograms was
    # gone by the time Sleep & activity built its multiselect. `persist_state`
    # is Streamlit's own answer to this; "session" keeps the value for the whole
    # session, across page switches, and it needs `key` (which we pass).
    selected = st.sidebar.multiselect(
        label or f"Groups ({coord})",
        all_groups,
        default=all_groups,
        key=key,
        persist_state="session",
        help=help,
    )
    # multiselect returns a list in the app; guard the None the headless test
    # stub returns (and default to all groups if the widget hasn't populated).
    if not selected:
        selected = list(all_groups)

    if subset:
        ds = _subset(ds, group_values, selected, all_groups)
    return group_values, all_groups, selected, ds


def _subset(ds, group_values, selected, all_groups):
    if len(selected) >= len(all_groups):
        return ds
    chosen = set(selected)
    # Positional, off the labels already read above: a .sel per fly ran on
    # every rerun of every page that subsets by group.
    keep = [str(i) for i, g in zip(ds["id"].values, group_values) if g in chosen]
    return ds.sel(id=keep) if keep else ds


def _group_columns(ds):
    """The columns the groups are made of, each with more than one value."""
    from clockwork.core import dam_utilities

    return [
        c for c in dam_utilities.get_group_coord_names(ds)
        if c in ds.coords and ds[c].dims == ("id",) and len(set(map(str, ds[c].values))) > 1
    ]


def _by_column(ds, columns, group_values, all_groups, key):
    """One multi-select pill row per group column; returns the groups whose
    values are ticked in every row (all groups when that leaves none)."""
    from clockwork.core import facets

    meta = {}
    values = {c: [str(v) for v in ds[c].values] for c in columns}
    for i, g in enumerate(group_values):
        meta.setdefault(g, {c: values[c][i] for c in columns})
    chosen = {}
    for c in columns:
        levels = facets.order_levels(values[c])
        picked = st.sidebar.pills(
            c,
            levels,
            selection_mode="multi",
            default=levels,
            key=f"{key}__{c}",
            persist_state="session",
        )
        chosen[c] = set(picked or ())
    selected = [g for g in all_groups if all(meta[g][c] in chosen[c] for c in columns)]
    if not selected:
        st.sidebar.caption("No group has every ticked value; showing all groups.")
        return list(all_groups)
    st.sidebar.caption(f"{len(selected)} of {len(all_groups)} groups")
    return selected


def bin_size_sidebar(key, *, label="Bin size (minutes)", default=30):
    """ZT bin-size slider. Its own function so it stops rendering underneath the
    "Filter groups" subheader, which is where it currently appears to belong."""
    return st.sidebar.slider(label, 5, 60, default, step=5, key=key)


def group_by_options(ds):
    """``(options, default)`` for a "one panel/figure per …" picker, in METADATA
    COLUMN names — the same names the Import page shows.

    Every metadata column is stored as a coord under its own name, so the
    options are the coords themselves.

    The default is whatever was ticked on Import, so a page opens on the grouping
    the dataset already has rather than one it guessed at.
    """
    from clockwork.core import dam_utilities

    options = list(dam_utilities.group_defining_coords(ds))
    default = [c for c in dam_utilities.get_group_coord_names(ds) if c in options]
    return options, (default or options[:1])


def group_by_coords(ds, columns):
    """The coord names for a selection made in :func:`group_by_options`' terms
    (the same names, now that every column is stored under its own)."""
    return tuple(columns)


def is_import_grouping(ds, columns):
    """True when ``columns`` is exactly the grouping chosen at Import.

    When it is, a page labels its panels from ``ds['group']`` rather than
    rebuilding them, so they match every other page's labels exactly.
    """
    from clockwork.core import dam_utilities

    return list(group_by_coords(ds, columns)) == list(
        dam_utilities.get_group_coord_names(ds)
    )
