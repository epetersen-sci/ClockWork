"""Each group against its control, the Statistics sidebar block, and the group
filter on the Period & rhythmicity tabs.

The expected p-values come straight from scipy and statsmodels (the two-group
tests and Holm's procedure), computed independently of group_stats.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests

from clockwork.core import dam_utilities, facets, plotting
from clockwork.core import group_stats as gs

RNG = np.random.default_rng(7)
CTRL = list(RNG.normal(24.0, 0.4, 12))
MUT1 = list(RNG.normal(24.9, 0.5, 11))  # differs
MUT2 = list(RNG.normal(24.05, 0.4, 10))  # does not
MUT3 = list(RNG.normal(23.2, 0.8, 9))  # differs, unequal variance


def _expected(groups, control, test):
    raw = [test(groups[g], groups[control]) for g in groups if g != control]
    return dict(zip([g for g in groups if g != control], multipletests(raw, method="holm")[1]))


def _welch(a, b):
    return sps.ttest_ind(a, b, equal_var=False).pvalue


def _mwu(a, b):
    return sps.mannwhitneyu(a, b, alternative="two-sided").pvalue


VALUES = {"ctrl": CTRL, "m1": MUT1, "m2": MUT2, "m3": MUT3}
ALL_TO_CTRL = dict.fromkeys(VALUES, "ctrl")


class TestCompareToControl:
    @pytest.mark.parametrize("family, test", [(gs.WELCH, _welch), (gs.RANK, _mwu)])
    def test_matches_scipy_then_holm(self, family, test):
        r = gs.compare_to_control(VALUES, family, ALL_TO_CTRL, control_label="ctrl")
        want = _expected(VALUES, "ctrl", test)
        got = {g: p for g, c, p in r.pairs}
        assert set(got) == {"m1", "m2", "m3"}
        for g in want:
            assert got[g] == pytest.approx(want[g], rel=1e-10)
        assert all(c == "ctrl" for _, c, _ in r.pairs)
        assert r.marks == "control"
        assert r.controls == ["ctrl"]
        assert r.pvalue == pytest.approx(min(want.values()))

    def test_unadjusted_p_and_statistic_are_kept(self):
        r = gs.compare_to_control(VALUES, gs.WELCH, ALL_TO_CTRL)
        res = sps.ttest_ind(MUT1, CTRL, equal_var=False)
        stat, df, raw = r.pair_details["m1"]
        assert stat == pytest.approx(res.statistic)
        assert df[0] == pytest.approx(res.df)
        assert raw == pytest.approx(res.pvalue)

    def test_one_group_and_its_control(self):
        r = gs.compare_to_control({"ctrl": CTRL, "m1": MUT1}, gs.WELCH, {"m1": "ctrl"})
        (pair,) = r.pairs
        assert pair[2] == pytest.approx(_welch(MUT1, CTRL))  # one test: Holm changes nothing

    def test_group_without_a_control_is_not_tested(self):
        r = gs.compare_to_control(VALUES, gs.WELCH, {"m1": "ctrl", "m2": None, "m3": "absent"})
        assert [g for g, _, _ in r.pairs] == ["m1"]
        assert "m2" not in r.groups and "m3" not in r.groups

    def test_control_with_too_few_flies(self):
        values = {"ctrl": CTRL[:2], "m1": MUT1}
        assert gs.compare_to_control(values, gs.WELCH, {"m1": "ctrl"}) is None

    def test_holm_is_per_control(self):
        """Two matched sets (say two temperatures): each is corrected on its own."""
        values = {"c25": CTRL, "a25": MUT1, "b25": MUT2, "c29": CTRL, "a29": MUT3}
        cmap = {"a25": "c25", "b25": "c25", "a29": "c29"}
        r = gs.compare_to_control(values, gs.WELCH, cmap)
        got = {g: p for g, _, p in r.pairs}
        set25 = multipletests([_welch(MUT1, CTRL), _welch(MUT2, CTRL)], method="holm")[1]
        assert got["a25"] == pytest.approx(set25[0])
        assert got["b25"] == pytest.approx(set25[1])
        assert got["a29"] == pytest.approx(_welch(MUT3, CTRL))  # alone in its set

    def test_compare_frame_routes_to_control(self):
        df = pd.DataFrame(
            [(g, v) for g, vals in VALUES.items() for v in vals], columns=["Group", "x"]
        )
        r = gs.compare_frame(df, "x", "Group", gs.WELCH, control=ALL_TO_CTRL, control_label="ctrl")
        assert r.marks == "control"
        assert r.label == "Welch's t-test vs ctrl, Holm-adjusted per control"
        assert "each group vs its control" in gs.combined_notice([r])

    def test_stats_table_rows(self):
        r = gs.compare_to_control(VALUES, gs.WELCH, ALL_TO_CTRL)
        table = gs.stats_table([r])
        assert list(table["Comparison"]) == ["m1 vs ctrl", "m2 vs ctrl", "m3 vs ctrl"]
        assert (table["Test"] == "Welch's t-test vs control (Holm)").all()
        assert (table["p value"] >= table["Unadjusted p"]).all()


class TestProportionsToControl:
    def test_fisher_then_holm(self):
        counts = {"ctrl": (18, 20), "m1": (6, 20), "m2": (17, 19)}
        r = gs.compare_proportions(counts, control={"m1": "ctrl", "m2": "ctrl"})
        raw = [
            sps.fisher_exact([[6, 14], [18, 2]]).pvalue,
            sps.fisher_exact([[17, 2], [18, 2]]).pvalue,
        ]
        want = multipletests(raw, method="holm")[1]
        got = {g: p for g, _, p in r.pairs}
        assert got["m1"] == pytest.approx(want[0])
        assert got["m2"] == pytest.approx(want[1])
        assert r.family == gs.PROPORTION
        assert r.label.startswith("Fisher's exact test vs")


class TestPerPanel:
    def test_each_panel_tests_against_its_own_control_level(self):
        rows = []
        for temp, shift in (("25C", 0.0), ("29C", 1.0)):
            for g, vals in VALUES.items():
                rows += [(f"{g}-{temp}-{i}", g, temp, v + shift) for i, v in enumerate(vals)]
        per_fly = pd.DataFrame(rows, columns=["ID", "genotype", "temperature", "x"])
        table = per_fly.set_index("ID")[["genotype", "temperature"]].assign(
            group=per_fly["genotype"].values + "-" + per_fly["temperature"].values
        )
        spec = facets.FacetSpec(compare_by="genotype", panel_by=("temperature",))
        panels = facets.resolve_panels(table, spec)
        results = gs.per_panel(per_fly, "x", panels, gs.WELCH, control="ctrl")
        assert [r.panel for r in results] == ["25C", "29C"]
        want = _expected(VALUES, "ctrl", _welch)
        for r in results:
            got = {g: p for g, _, p in r.pairs}
            for g in want:
                assert got[g] == pytest.approx(want[g])  # the shift cancels within a panel


class TestMatchedControls:
    META = {
        f"{g}-{s}-{t}": {"genotype": g, "sex": s, "temperature": t}
        for g in ("WT", "m1", "m2")
        for s in ("F", "M")
        for t in ("19C", "25C")
    }

    def test_matched_on_every_other_column(self):
        out = dam_utilities.matched_controls(self.META, "genotype", "WT")
        assert out["m1-F-19C"] == "WT-F-19C"
        assert out["m2-M-25C"] == "WT-M-25C"
        assert out["WT-F-25C"] == "WT-F-25C"

    def test_a_temperature_control(self):
        out = dam_utilities.matched_controls(self.META, "temperature", "25C")
        assert out["m1-F-19C"] == "m1-F-25C"

    def test_missing_control_is_none(self):
        meta = {k: v for k, v in self.META.items() if k != "WT-M-19C"}
        assert dam_utilities.matched_controls(meta, "genotype", "WT")["m1-M-19C"] is None

    def test_ambiguous_raises(self):
        with pytest.raises(ValueError, match="More than one"):
            dam_utilities.matched_controls(self.META, "genotype", "WT", match_on=["sex"])


class TestSidebarHelpers:
    TABLE = pd.DataFrame(
        {
            "genotype": ["WT", "WT", "m1", "m1", "m2", "m2"],
            "temperature": ["19C", "25C"] * 3,
        },
        index=[f"f{i}" for i in range(6)],
    ).assign(group=lambda t: t["genotype"] + "-" + t["temperature"])

    def _settings(self, **kw):
        from clockwork.app.ui import stats as stats_ui

        base = dict(
            mode=stats_ui.VS_CONTROL, column="genotype", value="WT",
            group_columns=("genotype", "temperature"),
        )
        return stats_ui.StatsSettings(**{**base, **kw})

    def test_control_map_and_order(self):
        from clockwork.app.ui import stats as stats_ui

        cmap = stats_ui.control_map(self._settings(), self.TABLE)
        assert cmap["m1-19C"] == "WT-19C"
        order = stats_ui.control_order(sorted(self.TABLE["group"]), cmap)
        assert order == ["WT-19C", "m1-19C", "m2-19C", "WT-25C", "m1-25C", "m2-25C"]

    def test_hidden_control_is_added(self):
        from clockwork.app.ui import stats as stats_ui

        groups, added = stats_ui.with_controls(self._settings(), self.TABLE, ["m1-25C"])
        assert groups == ["m1-25C", "WT-25C"] and added == ["WT-25C"]

    def test_hidden_control_is_added_in_panels(self):
        from clockwork.app.ui import stats as stats_ui

        spec = facets.FacetSpec(compare_by="genotype", panel_by=("temperature",))
        _, added = stats_ui.with_controls(
            self._settings(in_panels=True), self.TABLE, ["m1-19C", "m2-19C"], spec
        )
        assert added == ["WT-19C"]

    def test_no_control_chosen_changes_nothing(self):
        from clockwork.app.ui import stats as stats_ui

        s = self._settings(value=None)
        assert not s.vs_control
        assert stats_ui.control_map(s, self.TABLE) is None
        assert stats_ui.with_controls(s, self.TABLE, ["m1-25C"]) == (["m1-25C"], [])


class TestFigure:
    def _fig(self):
        df = pd.DataFrame(
            [(g, v) for g, vals in VALUES.items() for v in vals], columns=["Group", "x"]
        )
        r = gs.compare_frame(df, "x", "Group", gs.WELCH, control=ALL_TO_CTRL, control_label="ctrl")
        fig, _ = plotting.group_violins(df, "x", groups=["ctrl", "m1", "m2", "m3"], stats=r)
        return fig, r

    def test_stars_on_differing_groups_and_the_test_named(self):
        fig, r = self._fig()
        texts = [a.text for a in fig.layout.annotations if a.name == plotting.STATS_MARK]
        n_sig = sum(1 for _, _, p in r.pairs if p < gs.ALPHA)
        assert sum(1 for t in texts if t.startswith("*")) == n_sig
        assert "<i>control</i>" in texts
        assert fig.layout.title.subtitle.text == r.label

    def test_without_stats_removes_marks_and_label(self):
        fig, _ = self._fig()
        plotting.without_stats(fig)
        assert not [a for a in fig.layout.annotations if a.name == plotting.STATS_MARK]
        assert not fig.layout.title.subtitle.text

    def test_all_pairs_figure_is_labelled_too(self):
        df = pd.DataFrame(
            [(g, v) for g, vals in VALUES.items() for v in vals], columns=["Group", "x"]
        )
        r = gs.compare_frame(df, "x", "Group", gs.WELCH)
        fig, _ = plotting.group_violins(df, "x", stats=r)
        assert fig.layout.title.subtitle.text == "Welch ANOVA + Games-Howell"


class TestPeriodTabsFilter:
    """The Period length and Rhythmicity violins draw and test only the groups
    the sidebar filter keeps (they used to ignore it)."""

    def test_by_condition_tests_only_selected_groups(self, monkeypatch):
        from types import SimpleNamespace

        from clockwork.app.period_views import by_condition

        per_fly = pd.DataFrame(
            [(f"{g}{i}", g, v) for g, vals in VALUES.items() for i, v in enumerate(vals)],
            columns=["fly_id", "group", "period"],
        )
        table = per_fly.set_index("fly_id").assign(genotype=per_fly["group"].values)[
            ["genotype", "group"]
        ]
        seen = {}

        def _spy(df, *a, **k):
            seen["groups"] = sorted(df["group"].unique())
            return None

        monkeypatch.setattr(by_condition.group_stats, "compare_frame", _spy)
        monkeypatch.setattr(by_condition.charts, "plotly_chart", lambda *a, **k: None)
        ctx = SimpleNamespace(
            facet_spec=facets.FacetSpec(), facet_table=table, selected_groups=["m1", "m2"],
            stats=None, period_ds=None,
        )
        by_condition.render(
            ctx, per_fly, "period", title="Period", y_title="h", key="k", y_from_zero=False
        )
        assert seen["groups"] == ["m1", "m2"]


def test_workbook_tests_against_the_control():
    """The export applies the same control as the pages, and says so."""
    from clockwork.pipeline import workbooks as wb
    from conftest import _build

    ds = _build(n_per_group=8)  # four flies per genotype and temperature
    opts = wb.ExportOptions(control=("genotype", "ctrl"))
    pairs = dict(wb.control_map_for(ds, opts.control))
    assert pairs["mut-25C"] == "ctrl-25C" and pairs["mut-29C"] == "ctrl-29C"
    sheets = dict(wb.build_workbook(ds, "activity", opts))
    params = " ".join(sheets[wb.PARAMETERS_SHEET].astype(str).to_numpy().ravel())
    assert "each group vs its control (genotype = ctrl" in params
    stats = sheets[wb.STATISTICS_SHEET]
    assert set(stats["Comparison"]) == {"mut-25C vs ctrl-25C", "mut-29C vs ctrl-29C"}
    assert stats["Test"].str.contains("vs control").all()


def test_brackets_spaced_for_an_axis_from_zero():
    """Sleep of 600-700 min on an axis from zero: the brackets are spaced by the
    axis, so each sits well clear of the label below it."""
    rng = np.random.default_rng(1)
    df = pd.concat(
        [pd.DataFrame({"Group": g, "x": rng.normal(m, 25, 30)})
         for g, m in [("18", 640), ("25", 690), ("29", 655)]]
    )
    r = gs.compare_frame(df, "x", "Group", gs.RANK, order=["18", "25", "29"])
    assert r.marks == "brackets"
    fig, _ = plotting.group_violins(df, "x", groups=["18", "25", "29"], stats=r)
    levels = sorted({s.y0 for s in fig.layout.shapes if s.y0 == s.y1})
    assert len(levels) == 3
    hi = df["x"].max()
    assert min(np.diff(levels)) > 0.15 * hi


def test_groups_picked_by_column(app, master_ds):
    from clockwork.app.ui.filters import BY_COLUMN, DISPLAY_GROUPS_KEY

    at = app(ds=master_ds, page="sleep_activity")
    at = at.segmented_control(key=f"{DISPLAY_GROUPS_KEY}__mode").set_value(BY_COLUMN).run()
    assert not at.exception
    pills = at.pills(key=f"{DISPLAY_GROUPS_KEY}__genotype")
    assert set(pills.value) == {"ctrl", "mut"}
    at = pills.set_value(["mut"]).run()
    assert not at.exception
    assert any(c.value == "2 of 4 groups" for c in at.sidebar.caption)
