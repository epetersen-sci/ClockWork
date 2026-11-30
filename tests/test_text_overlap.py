"""No text drawn over other text: group names, significance letters, axis titles.

Reported on narrow facet panels of 14 genotypes: the "genotype" axis title sat on
the rotated genotype names, Plotly dropped every other name, and the letters
("abde", "bcde", …) ran together into one unreadable string.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from clockwork.core import plotting
from clockwork.core.group_stats import GroupStats

GENOTYPES = [f"geno{i}" for i in range(14)]


def _violins(groups, letters, colours=None):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        [(g, rng.normal(800, 300)) for g in groups for _ in range(8)], columns=["g", "v"]
    )
    stats = GroupStats("x", list(groups), "t", 1.0, (1,), 0.01, letters=dict(zip(groups, letters)))
    fig, _ = plotting.group_violins(
        df, "v", group_col="g", groups=groups, colours=colours, x_title="genotype", stats=stats
    )
    return fig


def _letters(fig):
    return [a for a in fig.layout.annotations if a.name == "group_letters"]


class TestGroupLetters:
    def test_many_groups_stand_letters_upright(self):
        fig = _violins(GENOTYPES, ["abde", "bcde"] * 7)
        assert {a.textangle for a in _letters(fig)} == {-90}

    def test_few_short_letters_stay_side_by_side(self):
        fig = _violins(["a", "b", "c", "d"], ["a", "ab", "b", "c"])
        assert {a.textangle for a in _letters(fig)} == {0}

    def test_upright_letters_stay_inside_the_y_range(self):
        """The invisible marker that holds the letters in range must reach past
        a whole upright string, not just one line of text."""
        fig = _violins(GENOTYPES, ["abcde"] * 14)
        letters_y = max(a.y for a in _letters(fig))
        marker_top = max(
            max(t.y) for t in fig.data if t.type == "scatter" and t.marker.opacity == 0
        )
        assert marker_top > letters_y


class TestCategoryLabels:
    def test_every_group_is_labelled(self):
        for colours in (None, {g: "#888888" for g in GENOTYPES}):
            axis = _violins(GENOTYPES, ["a"] * 14, colours).layout.xaxis
            assert axis.tickmode == "linear" and axis.dtick == 1

    def test_crowded_axes_are_upright(self):
        assert plotting.category_tickangle(GENOTYPES) == -90


class TestAxisMargins:
    def test_every_axis_claims_its_margin(self):
        fig = go.Figure().set_subplots(1, 2)
        fig.update_layout(margin=dict(b=40))
        plotting.keep_text_apart(fig)
        assert fig.layout.xaxis.automargin is True
        assert fig.layout.xaxis2.automargin is True
        assert fig.layout.yaxis2.automargin is True

    def test_an_axis_that_opts_out_keeps_it(self):
        fig = go.Figure()
        fig.update_xaxes(automargin=False)
        plotting.keep_text_apart(fig)
        assert fig.layout.xaxis.automargin is False


class TestStatsSwitch:
    """The sidebar's "Show statistics on graphs": off strips the marks, nothing else."""

    def test_without_stats_removes_every_mark(self):
        fig = _violins(GENOTYPES, ["abde", "bcde"] * 7)
        n_violins = sum(t.type == "violin" for t in fig.data)
        plotting.without_stats(fig)
        assert not _letters(fig)
        assert not any(t.name == plotting.STATS_MARK for t in fig.data)
        assert sum(t.type == "violin" for t in fig.data) == n_violins

    def test_brackets_go_too(self):
        rng = np.random.default_rng(1)
        df = pd.DataFrame([(g, rng.normal(m, 10)) for g, m in (("a", 0), ("b", 100)) for _ in range(8)],
                          columns=["g", "v"])
        stats = GroupStats("x", ["a", "b"], "t", 1.0, (1,), 0.001, pairs=[("a", "b", 0.001)])
        fig, _ = plotting.group_violins(df, "v", group_col="g", stats=stats)
        assert fig.layout.shapes
        plotting.without_stats(fig)
        assert not fig.layout.shapes
        assert not [a for a in fig.layout.annotations if a.name == plotting.STATS_MARK]

    def test_rayleigh_line_leaves_the_title(self):
        fig = go.Figure()
        fig.update_layout(title="Rings<br><sup>Rayleigh: p = 0.01</sup>",
                          meta={"title_without_stats": "Rings"})
        plotting.without_stats(fig)
        assert fig.layout.title.text == "Rings"

    @pytest.mark.parametrize("shown", [True, False])
    def test_plotly_chart_follows_the_switch(self, monkeypatch, shown):
        from clockwork.app.ui import charts

        drawn = []
        monkeypatch.setattr(charts.st, "plotly_chart", lambda fig, **kw: drawn.append(fig))
        monkeypatch.setattr(charts.st, "session_state", {charts.SHOW_STATS_KEY: shown})
        charts.plotly_chart(_violins(GENOTYPES, ["abde", "bcde"] * 7))
        assert bool(_letters(drawn[0])) is shown
