"""
Sleep states — the Abhilash et al. 2026 figures, on this dataset.

Five tabs, one per figure of "Recognition of distinct sleep states in
Drosophila uncovers previously obscured homeostatic and circadian control of
sleep" (Current Biology 36, 968-978): normalised waveforms (Fig 1B), daily
profiles and bout initiation probability (Fig 2), rose plots and circadian
gating (Fig 3), scalograms and period-vs-amplitude (Fig 5), and ultradian
rhythmicity (Fig 6).

The short / intermediate / long BOUNDS live at the top of this page, because
they are a definition rather than a setting: every panel below is drawn under
them. Applying them re-cuts the existing bouts and detects nothing again — see
``core.sleep_analysis.reclassify_sleep_states``. Detection itself, which the
bouts come from, is on **Activity & Sleep**.

Figure 4 (homeostatic rebound) is deliberately absent: it needs a deprivation
experiment with matched undisturbed controls, which is a different experimental
design and already has its own **Sleep deprivation** page.

Provenance for every method used here — including where our defaults were
wrong and how they were checked against the authors' own R code — is in
``core/sleep_state_metrics.py`` and ``periodograms.sleep_cwt_analysis``.

Every figure here is faceted BY GENOTYPE — one panel per group, per tab —
because the comparisons the paper makes (state against state, LD against DD)
are within a genotype, and overlaying groups on shared axes stops being
readable at more than two of them.

Tabs are DYNAMIC (``on_change="rerun"``) and every body is guarded by
``tab.open``. Streamlit renders all tab content by default, so without the
guard one visit to this page computed the waveforms, the initiation
probabilities, six rose rows and six gating rings whether or not anyone looked
at them — nineteen figures on 189 flies for the one the user was actually on.
Measured on that dataset, the landing tab went from ~14 s to 3.6 s. Faceting
the waveforms by genotype does not undo that: the frame is computed once per
epoch and sliced per group, so the extra cost is browser-side rendering only.

The tradeoff: switching tabs now costs a rerun, so a click made while the page
is already busy can be dropped and has to be repeated. That is inherent to
dynamic tabs (a segmented control behaves the same way), and on this page it
is the better bargain — the tabs that are expensive are expensive precisely
because nobody wants them computed unseen.
"""

import numpy as np
import pandas as pd
import streamlit as st

from clockwork import pipeline
from clockwork.app import export_helpers as ex
from clockwork.app.analysis_detection import detect_analyses
from clockwork.app.ui import charts, facet_panels, sleep_run
from clockwork.app.ui import stats as stats_ui
from clockwork.app.ui.filters import group_filter_sidebar
from clockwork.app.ui.guards import require_dataset
from clockwork.core import group_stats, plotting
from clockwork.core import sleep_state_metrics as ssm
from clockwork.core.dam_utilities import select_phase
from clockwork.core.dataset_meta import dataset_fingerprint, dataset_phase
from clockwork.core.periodograms import sleep_cwt_analysis, ultradian_rhythmicity_chi_sq

# The paper's ultradian windows: "we considered period bands of 1 to 4 hours
# for short and intermediate sleep and 2 to 6 hours for long sleep... owing to
# our definition of long sleep being 60 minutes or longer, 1-h ultradian
# rhythms are impossible."
ULTRADIAN_BANDS = {
    "standard": (1, 4),
    "short": (1, 4),
    "intermediate": (1, 4),
    "long": (2, 6),
}
CWT_BIN_MIN = 5  # sleep_cwt_analysis bins to 5 minutes

ds = require_dataset()

# No st.title here — the router sets it from the st.Page title, as on every
# other page.
# The ONE reference to the source paper that the user sees. Everything on this
# page used to carry its own aside on how the output compared to the printed
# figures — which numbers matched, which conventions differed, where our
# defaults had been wrong. That is provenance for whoever maintains the code,
# not for whoever is reading their own data, and it belongs in the module
# docstrings (where it still is) rather than beside every figure.
st.caption(
    "Short (5-30 min), intermediate (30-60 min) and long (>60 min) sleep. "
    "The methods here follow Abhilash, Evans & Shafer 2026, *Current Biology* "
    "36:968-978 closely."
)

# ---------------------------------------------------------------------------
# Cached helpers. First arg is the dataset fingerprint and is named `fp` with
# NO leading underscore: Streamlit's underscore rule is syntactic, so `_fp`
# would drop the fingerprint from the cache key and the caches would stop
# tracking which flies are in the dataset. `_ds` keeps its underscore because
# a Dataset is what the fingerprint exists to avoid hashing.
#
# max_entries bounds them: the key includes the bin size and the group subset,
# so browsing combinations would otherwise accumulate 45k-row frames for the
# life of the session.
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_profiles(fp, _ds, bin_size_min):
    return ssm.state_profiles(_ds, bin_size_min=bin_size_min)


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_waveforms(fp, _ds, bin_size_min):
    return ssm.compute_normalized_waveforms(_ds, bin_size_min=bin_size_min)


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_initiation(fp, _ds):
    return ssm.compute_initiation_probability(_ds)


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_circular(fp, _ds, bin_size_min, angle_doubling):
    return ssm.circular_state_stats(
        _ds, bin_size_min=bin_size_min, angle_doubling=angle_doubling
    )


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_chi_sq(fp, group, _cwt, states):
    """`group` is in the key on purpose.

    `_cwt` leads with an underscore, so it is not hashed — which was harmless
    while one pooled wavelet result existed per dataset, and wrong the moment
    the run became per genotype: without `group` the key is the same for every
    genotype and the first one's periodogram is served for all of them.
    """
    return ultradian_rhythmicity_chi_sq(_cwt, states=states, **ssm.ULTRADIAN_CHISQ_SETTINGS)


# ---------------------------------------------------------------------------
# Sidebar and epoch selection. All of this is cheap and none of it depends on
# a figure, so it renders before any computation starts.
# ---------------------------------------------------------------------------

stamped = dataset_phase(ds)
phase_options = ["LD", "DD"]
# LD leads. The circadian measures here are cleanest in DD, with no light cycle
# driving them, and that is why DD used to be the default — but it made the page
# open on an epoch most people had not asked for, and on a dataset whose sleep
# analysis was run on LD it opened on an epoch with no data at all. Whichever
# epoch is chosen, it is now the only one drawn.
default_phase = "LD" if stamped in (None, "full", "LD") else stamped
phase = st.sidebar.radio(
    "Phase",
    phase_options,
    index=phase_options.index(default_phase) if default_phase in phase_options else 0,
    # Explicit key so the LD branch is reachable from a test; without one the
    # widget id is generated and nothing can select the non-default epoch.
    key="sleep_states_phase",
    help=(
        "Every figure on this page shows this epoch and no other. LD is the "
        "default; DD is where the circadian measures are cleanest, with no "
        "light cycle driving them. A dataset already stamped with a single "
        "epoch can only be shown in that epoch."
    ),
)

bin_size_min = st.sidebar.select_slider(
    "Profile bin (minutes)",
    options=[10, 15, 20, 30, 60],
    value=30,
    help="Bin width for the profiles and rose plots. 30 minutes is a "
    "compromise between resolving temporal structure and smoothing out noise.",
)

angle_doubling = st.sidebar.selectbox(
    "Angle doubling",
    ["auto", "never", "always"],
    help=(
        "Circular statistics on a clearly bimodal profile need an "
        "angle-doubling transform first, or the mean phase lands between the "
        "two peaks rather than on either. 'auto' decides per fly and state "
        "from the shape of the profile."
    ),
)

try:
    phase_ds, phase_used = select_phase(ds, phase=phase)
except (ValueError, KeyError) as exc:
    st.error(f"Cannot show the {phase} epoch of this dataset: {exc}")
    st.stop()

group_values, all_groups, selected_groups, phase_ds = group_filter_sidebar(
    phase_ds, key="sleep_states_groups", subset=True
)
# These figures already use colour for the sleep states, so panels here do not
# overlay levels: they ARRANGE the one-figure-per-group layout, a row per genotype
# (say) with its temperatures side by side.
facet_spec, _ = facet_panels.facet_controls(phase_ds)

states_declared = ssm.available_states(phase_ds)
if not states_declared:
    st.warning(
        "This dataset has no sleep-state masks. Detect sleep from the **Sleep** "
        "tab on **Activity & Sleep** first — the states here come from the "
        "`sleep_short` / `sleep_intermediate` / `sleep_long` variables it writes."
    )
    st.stop()

# Carrying the masks is not the same as having values in THIS epoch. Sleep
# analysis writes them over the whole time axis but marks every minute outside
# the epoch it ran on as missing, so asking for the other epoch gives four
# present-but-empty masks. Everything downstream then failed quietly and
# differently: empty profile panels, zero-radius rose wedges, a wavelet run
# that produced no surfaces — and initiation-probability bars that still had
# data, because the per-bout table is dimensioned on `sleep_bout_number` and
# phase selection never touches it. Catch it once, here, and say which epoch
# the masks are actually for.
states_present = ssm.states_with_data(phase_ds)
if not states_present:
    other = next(e for e in phase_options if e != phase_used)
    other_has = []
    try:
        other_ds, other_used = select_phase(ds, phase=other)
    except (ValueError, KeyError):
        other_used = None
    else:
        other_has = ssm.states_with_data(other_ds)
    hint = (
        f"Its masks do carry the **{other_used}** epoch — switch **Phase** to "
        f"{other_used} to see these figures, or re-run sleep analysis on "
        f"{phase_used}."
        if other_has
        else f"Re-run it with **Phase = {phase_used}**."
    )
    st.warning(
        f"Every sleep-state minute in the {phase_used} epoch of this dataset is "
        "missing, so nothing on this page can be computed. Sleep detection is "
        "per-epoch: detection marks the minutes outside the epoch it ran on as "
        f"missing, and it was not run on {phase_used}. " + hint,
        icon=":material/warning:",
    )
    st.stop()

fp = dataset_fingerprint(phase_ds)
# Says which epoch is on screen in words, not just as a label on an axis. The
# same line appears on the Sleep & activity page, which has the same choice.
_other_epoch = next((e for e in phase_options if e != phase_used), None)
if _other_epoch:
    st.caption(
        f"Data shown is from the **{phase_used}** dataset. To change to the "
        f"**{_other_epoch}** dataset, use the selector in the sidebar."
    )
st.caption(
    f"{phase_ds.sizes['id']} flies · {phase_used} epoch · "
    f"states: {', '.join(states_present)}"
)

# ---------------------------------------------------------------------------
# Sleep State Thresholds — the two numbers every figure below depends on
# ---------------------------------------------------------------------------
# At the top because they are a DEFINITION, not a setting: "short sleep" means
# whatever this says it means, and every panel on this page is drawn under that
# definition. They were on the old Sleep analysis page, a page away from
# everything they govern.
#
# Applying them does NOT re-detect sleep. Where short ends moves no bout
# boundary — it re-cuts a table of bouts that already exists — so this runs
# reclassify_sleep_states, which skips the per-fly detection pass entirely.
# Changing the IMMOBILITY threshold is the one that invalidates both, and it
# lives with detection on Activity & Sleep.
st.subheader("Sleep State Thresholds")
_sleep_def = sleep_run.sleep_definition(st.session_state.get("dataset"))
if _sleep_def:
    st.caption(_sleep_def)

_th_msg = st.session_state.pop("_sleep_states_msg", None)
if _th_msg:
    st.success(_th_msg)

_th_short, _th_inter, _th_go = st.columns([1, 1, 1])
with _th_short:
    _short_max = st.number_input(
        "Short sleep ends at (minutes)",
        min_value=5,
        max_value=120,
        value=int(ds.attrs.get("sleep_short_max_min") or 30),
        step=5,
        key="ss_short_max",
        help="Bouts shorter than this are short sleep. The paper's DAM default "
        "is 30 min (Abhilash et al. 2026).",
    )
with _th_inter:
    _inter_max = st.number_input(
        "Intermediate sleep ends at (minutes)",
        min_value=int(_short_max) + 1,
        max_value=360,
        value=max(int(ds.attrs.get("sleep_inter_max_min") or 60), int(_short_max) + 1),
        step=5,
        key="ss_inter_max",
        help="Bouts up to this are intermediate; anything longer is long sleep. "
        "The paper's default is 60 min.",
    )
with _th_go:
    st.caption("&nbsp;", unsafe_allow_html=True)
    _changed = (
        float(_short_max) != float(ds.attrs.get("sleep_short_max_min") or 30)
        or float(_inter_max) != float(ds.attrs.get("sleep_inter_max_min") or 60)
    )
    if st.button(
        "Re-classify bouts",
        type="primary" if _changed else "secondary",
        disabled=not _changed,
        key="ss_apply_thresholds",
        help="Re-cuts the existing bouts at these boundaries. Seconds, not "
        "minutes — no bout is detected again.",
    ):
        try:
            _recorded = (
                pipeline.SleepConfig.from_attrs(st.session_state["dataset"].attrs)
                or pipeline.SleepConfig()
            )
            _master = pipeline.reclassify_sleep(
                st.session_state["dataset"],
                _recorded.model_copy(
                    update={
                        "short_max_minutes": float(_short_max),
                        "intermediate_max_minutes": float(_inter_max),
                    }
                ),
            )
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state.dataset = _master
            st.session_state.analyses = detect_analyses(_master)
            st.session_state["_sleep_states_msg"] = (
                f"Bouts re-classified: short below {int(_short_max)} min, "
                f"intermediate below {int(_inter_max)} min."
            )
            st.rerun()

st.caption(
    "These bounds are provisional and DAM-specific. The paper sets them from its "
    "own supplemental methods; check yours against your recording before "
    "publishing a state breakdown."
)

# What those thresholds produced, right under the control that set them — behind
# a tick box, not an expander. Every tab on this page is gated so nothing is
# computed unseen, and an expander's body runs whether or not it is open, which
# would have made this the one figure on the page that always costs something.
_has_state_masks = any(
    v in phase_ds.data_vars for v in ("sleep_short", "sleep_intermediate", "sleep_long")
)
if _has_state_masks and st.checkbox(
    "Show how much sleep falls in each state",
    value=False,
    key="ss_show_totals",
    help="Each fly's time in short, intermediate and long sleep, under the bounds "
    "set above.",
):
    _ss_pct = st.checkbox(
        "Show as % of each fly's classified sleep", value=False, key="ss_state_pct"
    )
    _ss_per_fly = plotting.per_fly_sleep_state_totals(
        phase_ds, None, None, as_percent=_ss_pct
    )
    if _ss_per_fly.empty:
        st.info("No classified sleep in this epoch for the current group selection.")
    else:
        # One panel per state, groups on the x axis — the same treatment the
        # activity and sleep totals get, and for the same reason: the experiment
        # varies genotype, so that has to be the easy comparison. The grouped bar
        # chart this replaces made state-versus-state the easy one instead.
        _ss_unit = "% of classified sleep" if _ss_pct else "minutes"
        _ss_order = sorted(_ss_per_fly["Group"].astype(str).unique())
        # Side by side, so the three states are compared by eye rather than by
        # scrolling — same reasoning as the totals on Activity & Sleep.
        _ss_cols = st.columns(3)
        _ss_family = stats_ui.family(group_stats.RANK)
        _ss_stats = []
        for _i, _state in enumerate(("Short", "Intermediate", "Long")):
            if _state not in _ss_per_fly.columns:
                continue
            _result = group_stats.compare_frame(
                _ss_per_fly, _state, "Group", _ss_family, order=_ss_order, measure=f"{_state} sleep"
            )
            _ss_stats.append(_result)
            _fig, _ = plotting.group_violins(
                _ss_per_fly,
                _state,
                title=f"{_state} sleep",
                y_title=_ss_unit,
                colour=plotting.MEASURE_COLOURS[_i],
                groups=_ss_order,
                stats=_result,
            )
            with _ss_cols[_i]:
                charts.plotly_chart(_fig, width="stretch")
        stats_ui.notice(_ss_stats)

        _ss_group = plotting.sleep_state_totals_bars(phase_ds, as_percent=_ss_pct)[1]
        ex.save_excel_button(
            "Save sleep-state totals (.xlsx)",
            [
                ("summary", _ss_group),
                # Mean row per genotype on the exported copy only — the violins
                # above read _ss_per_fly itself.
                ("per_fly", ex.with_group_means(_ss_per_fly)),
                stats_ui.sheet(_ss_stats),
            ],
            ds,
            "sleep_state_totals",
            key="dl_sleep_states",
            help="The group mean ± SEM per state, the per-fly values behind it, and "
            "the statistics shown on the figures.",
        )

st.divider()

# on_change="rerun" makes these dynamic, so `.open` is True only for the
# selected tab. With the default "ignore" every body below would run on every
# rerun and `.open` would be None.
#
# The `key` is what makes the selection reachable from session state, which is
# the only way a headless AppTest can open a tab — its Tab object is read-only.
TAB_KEY = "sleep_states_tab"
TAB_LABELS = [
    "Waveforms",
    "Initiation",
    "Rose & gating",
    "Scalograms",
    "Ultradian",
]
tab_wave, tab_init, tab_rose, tab_scal, tab_ultra = st.tabs(
    TAB_LABELS, on_change="rerun", key=TAB_KEY
)


def _groups_in(frame):
    """Group labels in a stable order."""
    return list(dict.fromkeys(frame["group"].tolist()))


# ---------------------------------------------------------------------------
# Fig 1 — normalised waveforms
# ---------------------------------------------------------------------------
if tab_wave.open:
    with tab_wave:
        st.subheader("Normalised sleep-state waveforms")
        st.markdown(
            "Each state's mean profile is divided by its own peak, so shapes can "
            "be compared between states that differ several-fold in absolute "
            "amount. Flies are averaged **before** normalising: the other order "
            "makes every fly's own peak 1.0 and flattens between-fly "
            "differences in profile shape."
        )
        # ONE epoch — whichever the sidebar selects.
        #
        # This panel used to draw LD beside DD, because the paper's Figure 1B does:
        # its claim is that the waveform SHAPES survive the loss of the light cycle,
        # which needs both to be seen together. That comparison is gone by request —
        # the sidebar selector should govern what is on screen, and a page that
        # answered it everywhere except here was the more confusing of the two.
        # Restoring it means putting the other epoch back into `epochs` below.
        epochs = {phase_used: phase_ds}

        panels = [(name, _cached_waveforms(dataset_fingerprint(sub), sub, bin_size_min))
                  for name, sub in epochs.items()]
        panels = [(name, frame) for name, frame in panels if not frame.empty]

        if not panels:
            st.info("No waveforms could be computed for the current selection.")
        else:
            # ONE FIGURE PER GENOTYPE, the way every other tab on this page is
            # laid out. Overlaying the groups put four states x N groups on one
            # pair of axes, distinguished only by dash style: on this dataset
            # that is 24 solid-to-dashdot lines plus 24 SEM bands, and the
            # legend ran off the bottom of the panel. The states within one
            # genotype are the comparison Figure 1B actually makes; comparing
            # genotypes is what putting the panels in a column is for.
            #
            # Still one epoch per column inside each genotype's row, because
            # Figure 1B's claim is that the shapes survive the loss of the
            # light cycle, which needs LD and DD side by side.
            wave_groups = list(
                dict.fromkeys(
                    g for _, frame in panels for g in _groups_in(frame)
                )
            )
            # One draw per epoch shown (one, today — see `epochs` above).
            def _waveform_draw(name, frame):
                def _draw(group):
                    sub = frame[frame["group"] == group]
                    if sub.empty:
                        return None
                    return plotting.normalized_waveform_overlay(
                        sub,
                        phase_label=name,
                        # Group and epoch both in the FIGURE title, so
                        # there is no second heading above it.
                        title=f"{group} — {name}",
                    )

                return _draw

            facet_panels.render_group_figures(
                wave_groups,
                [_waveform_draw(name, frame) for name, frame in panels],
                ["waveform_{g}_" + name for name, _ in panels],
                facet_spec,
                facet_panels.arrange_groups(phase_ds, facet_spec, wave_groups),
            )
            st.info(
                "The band is between-fly SEM within each group. It describes "
                "the spread among these flies, not the reproducibility of the "
                "result across independent experiments.",
                icon=":material/info:",
            )
            # Every panel shown, tagged by epoch, so the export matches the figure
            # rather than only its left half.
            waveforms = pd.concat(
                [frame.assign(epoch=name) for name, frame in panels], ignore_index=True
            )
            st.download_button(
                "Download normalised waveforms (.xlsx)",
                ex.excel_bytes([("waveforms", waveforms)]),
                file_name="sleep_state_waveforms_"
                + "_".join(name for name, _ in panels)
                + ".xlsx",
                mime=ex.XLSX_MIME,
                icon=":material/download:",
            )

# ---------------------------------------------------------------------------
# Fig 2 — profiles (left column) and initiation probability (right column)
# ---------------------------------------------------------------------------
if tab_init.open:
    with tab_init:
        st.subheader("Daily profiles and bout initiation")
        st.markdown(
            "Left: the daily profile of each state with standard sleep behind it "
            "in grey. Right: for each fly and state, the bouts starting in each "
            "1-hour window divided by that fly's own total bouts of that state, "
            "with the activity profile overlaid in red. Each fly's curve sums "
            "to 1, so a fly that slept little counts as much as one that slept "
            "a lot."
        )
        profiles = _cached_profiles(fp, phase_ds, bin_size_min)
        prof_stats = ssm.group_profiles(profiles)
        groups = _groups_in(profiles)

        has_bouts = "start_time" in phase_ds.data_vars
        if not has_bouts:
            st.warning(
                "No per-bout table in this dataset, so initiation probability "
                "cannot be computed — the profiles below are still valid. "
                "Re-detect sleep on **Activity & Sleep**, which writes `start_time` and "
                "`sleep_state` alongside the masks."
            )
            init_stats = None
        else:
            init = _cached_initiation(fp, phase_ds)
            init_stats = ssm.group_initiation_probability(init) if not init.empty else None
            if init_stats is None:
                st.info("No sleep bouts were detected for the current selection.")

        # The group goes in each FIGURE's title rather than in a heading above
        # the pair. `title=None` used to suppress the figure title so the
        # heading could carry the group, but Plotly serialises a None title as
        # an empty title object, whose `text` is undefined — so both panels
        # printed the literal word "undefined" where the title belongs.
        def _profile_fig(group):
            return plotting.state_profile_plot(
                prof_stats[prof_stats["group"] == group],
                phase_label=phase_used,
                title=f"Daily profiles — {group}",
            )

        def _initiation_fig(group):
            if init_stats is None:
                return None
            g_prof = prof_stats[prof_stats["group"] == group]
            return plotting.initiation_probability_plot(
                init_stats[init_stats["group"] == group],
                activity_stats=g_prof[g_prof["state"] == "activity"],
                phase_label=phase_used,
                title=f"Bout initiation — {group}",
            )

        facet_panels.render_group_figures(
            groups,
            [_profile_fig, _initiation_fig],
            ["prof_{g}", "init_{g}"],
            facet_spec,
            facet_panels.arrange_groups(phase_ds, facet_spec, groups),
        )

        if init_stats is not None:
            st.download_button(
                "Download per-fly initiation probabilities (.xlsx)",
                ex.excel_bytes([("initiation", init)]),
                file_name=f"sleep_state_initiation_{phase_used}.xlsx",
                mime=ex.XLSX_MIME,
                icon=":material/download:",
            )

# ---------------------------------------------------------------------------
# Fig 3 — rose plots and circadian gating
# ---------------------------------------------------------------------------
if tab_rose.open:
    with tab_rose:
        st.subheader("Temporal organisation of sleep states")
        st.markdown(
            "Rose plots are the daily profiles in polar coordinates: each wedge "
            f"is one {bin_size_min}-minute bin, averaged over days and flies, "
            "with activity overlaid. Each series is scaled to its own peak, "
            "because sleep (min/h) and activity (counts/h) share no unit."
        )
        profiles = _cached_profiles(fp, phase_ds, bin_size_min)
        prof_stats = ssm.group_profiles(profiles)
        groups = _groups_in(profiles)
        # No st.markdown heading here: rose_plot_with_activity already prints
        # "Temporal organisation of sleep states — <group>" as the figure
        # title, so the heading repeated the group label directly above it.
        facet_panels.render_group_figures(
            groups,
            [
                lambda group: plotting.rose_plot_with_activity(
                    prof_stats[prof_stats["group"] == group],
                    group=group,
                    bin_size_min=bin_size_min,
                    phase_label=phase_used,
                )
            ],
            ["rose_{g}"],
            facet_spec,
            facet_panels.arrange_groups(phase_ds, facet_spec, groups),
        )

        st.divider()
        st.subheader("Circadian gating")
        st.markdown(
            "Each fly's centre of mass gives a mean phase; the angular deviation "
            "about it stands in for gate width, there being no objective phase "
            "marker for the onset of a sleep state. Inner rings are individual "
            "flies, the thick outer arcs are group means. Gates may overlap "
            "even though the states themselves cannot co-occur."
        )
        circular = _cached_circular(fp, phase_ds, bin_size_min, angle_doubling)
        if circular.empty:
            st.info("No circular statistics could be computed.")
        else:
            gates = ssm.group_gates(circular)
            # Within each group and state: are the flies' mean phases concentrated?
            _rayleigh = {
                (group, state): group_stats.rayleigh(
                    block["mean_phase_h"], group=group, measure=state
                )
                for (group, state), block in circular.groupby(["group", "state"], sort=False)
            }

            def _gating_fig(group):
                g_stats = circular[circular["group"] == group]
                if g_stats.empty:
                    return None
                return plotting.polar_gating_plot(
                    g_stats,
                    gates[gates["group"] == group],
                    phase_label=phase_used,
                    title=f"Circadian gating — {group}",
                    rayleigh={st: r for (g, st), r in _rayleigh.items() if g == group},
                )

            _gate_groups = _groups_in(circular)
            facet_panels.render_group_figures(
                _gate_groups,
                [_gating_fig],
                ["gate_{g}"],
                facet_spec,
                facet_panels.arrange_groups(phase_ds, facet_spec, _gate_groups),
            )
            stats_ui.notice(list(_rayleigh.values()))
            n_doubled = int(circular["doubled"].sum())
            if n_doubled:
                st.caption(
                    f"Angle doubling applied to {n_doubled} of {len(circular)} "
                    "(fly, state) profiles judged bimodal."
                )
            st.dataframe(gates, width="stretch", hide_index=True)
            st.download_button(
                "Download per-fly circular statistics (.xlsx)",
                ex.excel_bytes([("circular", circular), stats_ui.sheet(list(_rayleigh.values()))]),
                file_name=f"sleep_state_circular_{phase_used}.xlsx",
                mime=ex.XLSX_MIME,
                icon=":material/download:",
            )

# ---------------------------------------------------------------------------
# The CWT, shared by the Scalograms and Ultradian tabs. Expensive, so it runs
# only on request, and it is not an st.fragment for that same sharing reason:
# a fragment rerun would refresh only its own tab.
# ---------------------------------------------------------------------------

# Session state records WHICH RUNS EXIST — `{(fp, genotype, epoch): (min, max)}`,
# the period range each genotype was last run at. Never the results themselves:
# one run of four states over a ten-day recording is ~19 MB of averaged
# surface, so holding one per genotype would grow without bound as genotypes
# are browsed. The surfaces live in `_cached_cwt`, where Streamlit bounds them.
#
# A record per genotype, rather than one standing request, is what lets the
# genotype selector switch the view on its own. Held as a single request, the
# selector could only take effect on the next Run press — changing it appeared
# to do nothing at all, because the figures went on showing the genotype that
# had been selected when Run was last pressed.
#
# It is also what gives the Ultradian tab a selector without a Run button of
# its own: the runs recorded here are exactly the genotypes it can show
# instantly, and each record carries the range it was run at, so that tab never
# has to read the period inputs from a tab that is not currently rendered.
CWT_RUNS = "sleep_states_cwt_runs"


def _cwt_runs():
    runs = st.session_state.setdefault(CWT_RUNS, {})
    # Runs stored on the dataset count as run: a reloaded .nc that kept them
    # shows them straight away (see _cwt_for).
    stored = ssm.wavelet_runs(st.session_state.dataset)
    if stored is not None:
        for row in stored.to_dict("records"):
            if row["phase"] == phase_used:
                runs.setdefault(
                    (fp, row["group"], row["phase"]),
                    (float(row["min_period_hours"]), float(row["max_period_hours"])),
                )
    return runs


def _runs_here():
    """Genotypes already run for this dataset and epoch, in run order."""
    return [
        group
        for (run_fp, group, epoch) in _cwt_runs()
        if run_fp == fp and epoch == phase_used
    ]


@st.cache_data(show_spinner=False, max_entries=3)
def _cached_cwt(fp, _ds, fly_ids, states, p_range, phase):
    """One genotype's wavelet run.

    ``fly_ids`` is the genotype's flies and NOT a detail: the transforms are
    averaged across whatever flies are passed, so running the whole dataset at
    once produced a single surface per state with every genotype averaged into
    it. That is not a comparison anyone asked for — it is a genotype-blind mean
    that a two-genotype experiment makes meaningless — and it was the only
    thing these two tabs could show.

    Per-genotype costs no more in total than the pooled run did: the work is
    one transform per fly either way, and each fly belongs to one genotype.
    ``max_entries=3`` bounds the memory a held result can take (~19 MB of
    averaged surface for four states over a ten-day recording).

    The progress bar is created INSIDE the function on purpose. A callback
    closing over a bar created by the caller raises CacheReplayClosureError on
    the first cache hit: Streamlit replays the element calls a cached function
    made, and it cannot replay into a layout block that no longer exists.
    """
    # The counter runs over fly x state steps, not flies. Left as a bare
    # "103/124" on a 31-fly genotype it reads as though every fly in the
    # dataset is being analysed, which is exactly the doubt the per-genotype
    # run exists to remove — so it says what it is counting.
    n_flies, n_states = len(fly_ids), len(states)
    progress = st.progress(0.0, text=f"Running CWT on {n_flies} flies…")

    def _tick(done, total):
        progress.progress(
            min(1.0, done / max(1, total)),
            text=f"CWT {done}/{total} ({n_flies} flies x {n_states} states)",
        )

    try:
        return sleep_cwt_analysis(
            _ds,
            states=tuple(states),
            fly_ids=list(fly_ids),
            full_range=tuple(p_range),
            # _ds is already this epoch's masked view; re-requesting the SAME
            # phase is idempotent, and it must not be "both", which the
            # period-analysis phase guard rejects outright.
            phase=phase,
            progress_callback=_tick,
        )
    finally:
        progress.empty()


def _cwt_for(group, p_range):
    """One genotype's surfaces: the run stored on the dataset when it was made
    with these flies and this range, else computed (instant on a cache hit)."""
    stored = ssm.stored_wavelet_run(
        st.session_state.dataset,
        group=group,
        phase=phase_used,
        period_range=p_range,
        fly_ids=_fly_ids_for(group),
    )
    if stored is not None:
        return stored
    return _cached_cwt(
        fp,
        phase_ds,
        _fly_ids_for(group),
        tuple(states_present),
        tuple(p_range),
        phase_used,
    )


CWT_EMPTY_MESSAGE = (
    "The wavelet run finished but produced no surfaces. Every fly's state "
    "series was too short or too gappy to transform: the CWT needs one "
    "continuous run of at least 50 minutes (ten 5-minute bins) per fly, and "
    "missing minutes break a run. Check that sleep analysis was run on this "
    "epoch and that the flies in this selection have a usable stretch of it."
)

# Genotypes offered to the wavelet tabs, in dataset order.
cwt_groups = (
    list(dict.fromkeys(str(g) for g in phase_ds["group"].values))
    if "group" in phase_ds.coords
    else ["All Flies"]
)


def _fly_ids_for(group):
    """The flies of one genotype, as a tuple so it can key a cache."""
    if "group" not in phase_ds.coords:
        return tuple(str(i) for i in phase_ds["id"].values)
    return tuple(
        str(i)
        for i, g in zip(phase_ds["id"].values, phase_ds["group"].values)
        if str(g) == group
    )


if tab_scal.open:
    with tab_scal:
        st.subheader("Scalograms and period-vs-amplitude")
        st.markdown(
            "Continuous wavelet transforms of the 5-minute-binned state series, "
            "one surface per fly, each normalised to its own surface mean before "
            "the flies are averaged. The colour range is pinned to 0-1.5, so "
            "the panels are comparable to each other."
        )
        # ONE GENOTYPE AT A TIME, and NOT inside a form. A form only submits on
        # its button, so the genotype selector could not change what was on
        # screen — the figures kept showing whichever genotype had been
        # selected the last time Run was pressed, which reads as a selector
        # that does nothing. Outside a form, changing it reruns the page, and
        # an already-run genotype comes straight back from the cache.
        #
        # Nothing expensive happens on that rerun: a genotype that has not been
        # run yet shows the prompt below rather than starting a transform.
        #
        # persist_state="page" because these tabs are DYNAMIC — an unrendered
        # widget's keyed value is dropped by default, so without it every one
        # of these controls would reset each time the tab was left.
        cwt_group = st.selectbox(
            "Genotype",
            cwt_groups,
            key="sleep_states_cwt_group",
            persist_state="page",
            help=(
                "The transforms are averaged across the flies included, so one "
                "genotype is run at a time — an average over several genotypes "
                "at once would not describe any of them. Switching back to a "
                "genotype you have already run is immediate."
            ),
        )
        col_a, col_b = st.columns(2)
        with col_a:
            p_min = st.number_input(
                "Min period (h)", 0.5, 12.0, 1.0, 0.5,
                key="sleep_states_cwt_pmin", persist_state="page",
            )
        with col_b:
            p_max = st.number_input(
                "Max period (h)", 12.0, 48.0, 32.0, 1.0,
                key="sleep_states_cwt_pmax", persist_state="page",
            )
        run_cwt = st.button(
            "Run wavelet analysis", type="primary", icon=":material/play_arrow:"
        )

        fly_ids = _fly_ids_for(cwt_group)
        wanted_range = (float(p_min), float(p_max))
        run_key = (fp, cwt_group, phase_used)
        if run_cwt and fly_ids:
            _cwt_runs()[run_key] = wanted_range

        if not fly_ids:
            st.warning(
                f"No flies of **{cwt_group}** are in the current group selection."
            )
        elif _cwt_runs().get(run_key) != wanted_range:
            st.info(
                f"Press **Run wavelet analysis** to compute **{cwt_group}** at "
                f"{wanted_range[0]:g}-{wanted_range[1]:g} h."
            )
        else:
            with st.spinner(f"Computing wavelet transforms for {cwt_group}…"):
                cwt = _cwt_for(cwt_group, wanted_range)
            if run_cwt and len(cwt.data_vars):
                # The run and the per-fly ultradian tests are kept ON the master
                # dataset (ARCHITECTURE rules 5 and 11), replacing this group's
                # earlier run for this epoch, so they survive a .nc reload and the
                # exports can read them. The run is a large component: Save &
                # export can leave it out of the file.
                with st.spinner("Testing each fly's ultradian amplitude…"):
                    _master = ssm.add_ultradian_results(
                        st.session_state.dataset,
                        cwt,
                        group=cwt_group,
                        phase=phase_used,
                        states=tuple(states_present),
                        period_range=wanted_range,
                    )
                    _master = ssm.add_wavelet_run(
                        _master,
                        cwt,
                        group=cwt_group,
                        phase=phase_used,
                        period_range=wanted_range,
                        fly_ids=fly_ids,
                    )
                st.session_state.dataset = _master
                st.session_state.analyses = detect_analyses(_master)

            st.caption(
                f"{cwt_group} · {len(fly_ids)} flies · "
                f"{wanted_range[0]:g}-{wanted_range[1]:g} h · {phase_used} epoch"
            )
            if not len(cwt.data_vars):
                st.error(CWT_EMPTY_MESSAGE, icon=":material/error:")
            else:
                surfaces, axes, spectra, bands = {}, {}, {}, {}
                for state in states_present:
                    key = f"sleep_cwt_{state}_full_avg_surface"
                    if key not in cwt.data_vars:
                        continue
                    surfaces[state] = cwt[key].values
                    axes[state] = cwt[f"sleep_cwt_{state}_full_period_axis"].values
                    spectra[state] = cwt[f"sleep_cwt_{state}_full_fly_power"].values
                    bands[state] = ULTRADIAN_BANDS.get(state, (1, 4))

                if not surfaces:
                    st.info("The wavelet run produced no surfaces for these states.")
                else:
                    charts.plotly_chart(
                        plotting.sleep_state_scalogram(
                            surfaces,
                            axes,
                            bin_size_min=CWT_BIN_MIN,
                            phase_label=phase_used,
                            title=f"Normalised average scalograms — {cwt_group}",
                        ),
                        width="stretch",
                    )
                    charts.plotly_chart(
                        plotting.period_amplitude_plot(
                            spectra,
                            axes,
                            ultradian_band=bands,
                            title=f"Period vs. amplitude — {cwt_group}",
                        ),
                        width="stretch",
                    )

if tab_ultra.open:
    with tab_ultra:
        st.subheader("Ultradian rhythm amplitude and its circadian gating")
        st.markdown(
            "Mean normalised amplitude inside each state's ultradian band "
            "(1-4 h for short and intermediate sleep, 2-6 h for long sleep) over "
            "time, then a periodogram of that amplitude series. A ~24 h peak "
            "means the strength of the ultradian rhythm itself waxes and wanes "
            "with the circadian day."
        )
        # This tab gets its OWN genotype selector rather than inheriting one
        # from the Scalograms tab. Its options are the genotypes already run,
        # so switching is always immediate and can never start a transform from
        # a tab that has no Run button; each run record carries the period
        # range it was run at, so this tab never has to read the period inputs
        # from a tab that is not currently rendered.
        _available = _runs_here()
        cwt = None
        req_group = None
        if not _available:
            st.info("Run the wavelet analysis on the **Scalograms** tab first.")
        else:
            req_group = st.selectbox(
                "Genotype",
                _available,
                key="sleep_states_ultra_group",
                persist_state="page",
                help=(
                    "The genotypes already run on the **Scalograms** tab. Run "
                    "another one there to add it here."
                ),
            )
            _range = _cwt_runs()[(fp, req_group, phase_used)]
            _fly_ids = _fly_ids_for(req_group)
            # Usually a cache hit and instant. It can miss — the cache holds
            # only the last few runs — and then this recomputes, so say so.
            with st.spinner(f"Loading wavelet results for {req_group}…"):
                cwt = _cwt_for(req_group, _range)

        if cwt is None:
            pass  # the "run it first" message above is the whole story
        elif not len(cwt.data_vars):
            st.error(CWT_EMPTY_MESSAGE, icon=":material/error:")
        else:
            st.caption(
                f"{req_group} · {len(_fly_ids)} flies · "
                f"{_range[0]:g}-{_range[1]:g} h · {phase_used} epoch"
            )
            amp = {
                state: cwt[f"sleep_cwt_{state}_ultradian_amplitude"].values
                for state in states_present
                if f"sleep_cwt_{state}_ultradian_amplitude" in cwt.data_vars
            }
            if not amp:
                st.info("No ultradian amplitude series available.")
            else:
                # The scalogram CROPPED to each state's ultradian band sits
                # directly above the amplitude trace, so the trace can be read
                # as the band average it is. Same surfaces as the Scalograms
                # tab, just sliced to the band's rows.
                cropped, cropped_axes = {}, {}
                for state in amp:
                    surf_key = f"sleep_cwt_{state}_full_avg_surface"
                    if surf_key not in cwt.data_vars:
                        continue
                    periods = cwt[f"sleep_cwt_{state}_full_period_axis"].values
                    lo, hi = ULTRADIAN_BANDS.get(state, (1, 4))
                    rows = (periods >= lo) & (periods <= hi)
                    if not rows.any():
                        continue
                    cropped[state] = cwt[surf_key].values[rows]
                    cropped_axes[state] = periods[rows]
                if cropped:
                    charts.plotly_chart(
                        plotting.sleep_state_scalogram(
                            cropped,
                            cropped_axes,
                            bin_size_min=CWT_BIN_MIN,
                            phase_label=phase_used,
                            title=f"Ultradian band only — {req_group}",
                        ),
                        width="stretch",
                    )
                charts.plotly_chart(
                    plotting.ultradian_amplitude_plot(
                        amp,
                        bin_size_min=CWT_BIN_MIN,
                        phase_label=phase_used,
                        bands={s: ULTRADIAN_BANDS.get(s, (1, 4)) for s in amp},
                        title=f"Ultradian amplitude over time — {req_group}",
                    ),
                    width="stretch",
                )
                st.divider()
                # Lomb-Scargle leads and is the default: it gives calibrated
                # false-alarm probabilities and tolerates the gaps a real
                # recording has, neither of which the chi-squared periodogram
                # does. Chi-squared stays available because its numbers are the
                # ones comparable to previously published results.
                #
                # Key renamed alongside the option labels — a session that
                # hot-reloads this file would otherwise still hold
                # "Chi-squared (as published)", which is no longer an option.
                test = st.segmented_control(
                    "Rhythmicity test",
                    ["Lomb-Scargle", "Chi-squared"],
                    default="Lomb-Scargle",
                    key="sleep_states_rhythmicity_test",
                    help=(
                        "Lomb-Scargle is the better test on its merits: "
                        "calibrated false-alarm probabilities and tolerant of "
                        "gaps. Chi-squared reports a per-fly periodogram and "
                        "a % rhythmic, and its values are the ones comparable "
                        "to older published numbers."
                    ),
                )
                if test == "Lomb-Scargle":
                    from clockwork.core.periodograms import ultradian_rhythmicity_ls

                    ls = ultradian_rhythmicity_ls(
                        cwt, states=tuple(states_present), **ssm.ULTRADIAN_LS_SETTINGS
                    )
                    rows = [
                        {
                            "state": state,
                            "median period (h)": round(
                                float(np.nanmedian(ls[f"ultra_ls_period_{state}"].values)), 2
                            ),
                            "% FAP < 0.05": round(
                                100.0
                                * float(
                                    np.nanmean(ls[f"ultra_ls_fap_{state}"].values < 0.05)
                                ),
                                2,
                            ),
                        }
                        for state in states_present
                        if f"ultra_ls_period_{state}" in ls.data_vars
                    ]
                    if rows:
                        st.markdown(
                            "Dominant period of each state's ultradian-amplitude "
                            "series, and the fraction of flies whose peak is "
                            "significant at a false-alarm probability below 0.05."
                        )
                        st.dataframe(rows, width="stretch", hide_index=True)
                        ls_per_fly = pd.DataFrame(
                            {
                                "id": ls["id"].values,
                                **{
                                    f"{quantity}_{state}": ls[
                                        f"ultra_ls_{quantity}_{state}"
                                    ].values
                                    for state in states_present
                                    for quantity in ("period", "power", "fap")
                                    if f"ultra_ls_{quantity}_{state}" in ls.data_vars
                                },
                            }
                        )
                        st.download_button(
                            "Download per-fly Lomb-Scargle results (.xlsx)",
                            ex.excel_bytes([("lomb_scargle", ls_per_fly)]),
                            file_name=(
                                f"ultradian_ls_{req_group}_{phase_used}.xlsx"
                            ),
                            mime=ex.XLSX_MIME,
                            icon=":material/download:",
                        )
                    else:
                        st.info("No Lomb-Scargle result could be computed.")
                else:
                    chi = _cached_chi_sq(
                        fp, req_group, cwt, tuple(states_present)
                    )
                    if not len(chi.data_vars):
                        st.info("No periodogram could be computed.")
                    else:
                        charts.plotly_chart(
                            plotting.chi_sq_periodogram_plot(
                                chi,
                                states=tuple(states_present),
                                title=(
                                    "Chi-squared periodogram of ultradian "
                                    f"amplitude — {req_group}"
                                ),
                            ),
                            width="stretch",
                        )
                        rows = []
                        for state in states_present:
                            var = f"ultra_chisq_rhythmic_{state}"
                            if var not in chi.data_vars:
                                continue
                            rows.append(
                                {
                                    "state": state,
                                    "% rhythmic": round(
                                        100.0 * float(np.mean(chi[var].values)), 2
                                    ),
                                    "median period (h)": round(
                                        float(
                                            np.nanmedian(
                                                chi[
                                                    f"ultra_chisq_peak_period_{state}"
                                                ].values
                                            )
                                        ),
                                        2,
                                    ),
                                    "median adj. power": round(
                                        float(
                                            np.nanmedian(
                                                chi[
                                                    f"ultra_chisq_peak_adjusted_{state}"
                                                ].values
                                            )
                                        ),
                                        1,
                                    ),
                                }
                            )
                        if rows:
                            st.dataframe(rows, width="stretch", hide_index=True)
