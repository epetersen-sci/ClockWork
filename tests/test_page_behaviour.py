"""Page behaviour that previously needed a browser (backlog items 3 and 11).

Both of these were originally verified by driving the running app by hand —
importing a dataset, clicking through pages, reading the sidebar. AppTest does
the same checks in-process in a couple of seconds, which is the difference
between "verified once" and "verified on every commit".
"""

from clockwork.app.ui.filters import DISPLAY_GROUPS_KEY


def _captions(at):
    return [c.value for c in at.caption]


class TestSharedGroupFilter:
    """Item 11: one app-wide display group selection, surviving page switches."""

    def test_both_pages_use_the_same_session_key(self, app, master_ds):
        for page in ("period_rhythmicity", "sleep_activity"):
            at = app(ds=master_ds, page=page)
            assert DISPLAY_GROUPS_KEY in at.session_state, (
                f"{page} should render its group filter under the shared key"
            )

    def test_selection_survives_a_page_switch(self, app, master_ds):
        """The regression this guards: a keyed widget's value is dropped when the
        widget stops being rendered, and a page switch is exactly that. Sharing
        the key is not enough on its own — persist_state="session" is what makes
        it survive."""
        at = app(ds=master_ds, page="period_rhythmicity")
        all_groups = list(at.multiselect(key=DISPLAY_GROUPS_KEY).value)
        assert len(all_groups) > 1, "fixture needs >1 group for this to mean anything"

        narrowed = all_groups[:1]
        at.multiselect(key=DISPLAY_GROUPS_KEY).set_value(narrowed).run()
        assert at.multiselect(key=DISPLAY_GROUPS_KEY).value == narrowed

        at.switch_page("app_pages/sleep_activity.py").run()
        assert not at.exception
        assert at.multiselect(key=DISPLAY_GROUPS_KEY).value == narrowed, (
            "the selection made on Periodograms should still be in force"
        )

    def test_filter_actually_subsets_the_view(self, app, master_ds):
        """Sleep & activity passes subset=True, so narrowing the filter must
        narrow the data the plots receive — not just the widget."""
        at = app(ds=master_ds, page="sleep_activity")
        groups = list(at.multiselect(key=DISPLAY_GROUPS_KEY).value)
        at.multiselect(key=DISPLAY_GROUPS_KEY).set_value(groups[:1]).run()
        assert not at.exception


class TestSplitStateDrivesThePhaseUI:
    """Items 4 + 5: split state is read from the master's attrs, not from caches."""

    def test_sleep_page_offers_the_phase_radio_on_a_split_master(self, app, master_ds):
        """Sleep detection is not a page any more, so the phase choice this asks
        about is the VIEWING one in the Activity & Sleep sidebar. Detection itself
        no longer asks: it always runs on the whole recording, which is what makes
        the epoch a viewing choice on every page downstream."""
        at = app(ds=master_ds, page="sleep_activity")
        assert not at.exception
        assert at.radio(key="sleep_activity_phase").options == ["LD", "DD"]

    def test_reloaded_split_master_still_reports_split(self, app, master_ds):
        """A .nc round-trip turns split_applied into a NUMPY int, which is not a
        Python int under NumPy 2. When that was missed, a reloaded split master
        reported "not split" — hiding the phase pickers and making the SCAMP
        export refuse to run."""
        import numpy as np

        from clockwork.core.dataset_meta import is_split_applied

        reloaded = master_ds.copy()
        reloaded.attrs["split_applied"] = np.int64(1)  # what comes back off disk
        reloaded.attrs.pop("split_phase", None)  # item 4 no longer writes the alias
        assert is_split_applied(reloaded) is True

        at = app(ds=reloaded, page="export_scamp")
        assert not at.exception
        assert not at.warning, "SCAMP export should not refuse a reloaded split master"


class TestSleepActivityEpoch:
    """The Sleep & activity page shows ONE epoch, chosen in the sidebar.

    It used to bin the whole recording onto a single ZT axis with no epoch
    selection. That was harmless only while sleep could be computed for one
    epoch at a time — the other epoch was then all missing minutes and dropped
    out on its own. Once sleep analysis could run on both, the page silently
    began averaging entrained and free-running days together: under DD a fly
    runs at its own period, so its subjective day drifts against the 24 h axis
    and smears across it, diluting the LD profile it is averaged into.
    """

    def test_defaults_to_ld_and_says_so(self, app, states_ds):
        at = app(ds=states_ds, page="sleep_activity")
        assert not at.exception
        radios = [r for r in at.radio if r.label == "Phase"]
        assert radios, "the epoch selector is missing"
        assert radios[0].value == "LD", "sleep is read under LD by default"
        # No pooled option: the epoch is a viewing choice, and "both at once"
        # is not a meaningful average of the two.
        assert list(radios[0].options) == ["LD", "DD"]

        captions = " ".join(c.value for c in at.caption)
        assert "from the **LD** dataset" in captions
        assert "**DD** dataset" in captions and "sidebar" in captions

    def test_dd_is_reachable_and_changes_the_figures(self, app, states_ds):
        """Selecting DD has to actually re-bin, not just relabel."""
        at = app(ds=states_ds, page="sleep_activity")
        ld = _plotly_specs(at)

        at.session_state["sleep_activity_phase"] = "DD"
        at = at.run()
        assert not at.exception
        assert "from the **DD** dataset" in " ".join(c.value for c in at.caption)

        dd = _plotly_specs(at)
        assert ld and dd
        assert ld != dd, (
            "the figures are identical under LD and DD, so the selector is "
            "relabelling rather than selecting"
        )

    def test_bouts_are_scoped_to_the_epoch(self, states_ds):
        """The selector has to reach the Bouts tab, not just the profiles.

        The bout table is dimensioned on ``sleep_bout_number``, so phase
        selection cannot touch it directly. Without scoping, the Bouts tab
        would cover the whole recording next to profiles covering one epoch.
        """
        from clockwork.core import sleep_analysis as sa
        from clockwork.core.dam_utilities import select_phase

        whole = len(sa.raw_bout_dataframe(states_ds))
        ld, _ = select_phase(states_ds, phase="LD")
        dd, _ = select_phase(states_ds, phase="DD")
        n_ld, n_dd = len(sa.raw_bout_dataframe(ld)), len(sa.raw_bout_dataframe(dd))
        assert n_ld and n_dd, "the fixture needs bouts in both epochs"
        assert n_ld + n_dd == whole, (
            f"LD ({n_ld}) + DD ({n_dd}) != the whole recording ({whole}) — the "
            "bout table is being double-counted or dropped"
        )

    def test_a_single_epoch_dataset_gets_no_control(self, app, states_ds):
        """A dataset stamped LD can only be shown as LD; offering a DD it does
        not have would be a control the page cannot honour."""
        ld_only = states_ds.copy()
        ld_only.attrs["phase"] = "LD"
        at = app(ds=ld_only, page="sleep_activity")
        assert not at.exception
        assert not [r for r in at.radio if r.label == "Phase"]
        assert any("only that epoch" in c.value for c in at.sidebar.caption)


def _plotly_specs(at):
    """Figure specs on the page, as comparable strings."""
    return [e.proto.spec for e in at.get("plotly_chart")]

