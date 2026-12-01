"""Results that used to live only in session state are kept on the dataset.

Sleep deprivation, both phase-shift analyses and the ultradian tests on the Sleep
states page each kept their result in ``st.session_state``, so a ``.nc`` reload
lost it and nothing could export it (ARCHITECTURE rule 5). Each now stores its
result, with the parameters that produced it, under its own prefix (rule 6),
replaces its previous result when re-run (rule 7), and is dropped when the data
it was computed from changes (rule 8).

What is checked for each: the stored result reads back as exactly what the
analysis returned, before and after a NetCDF round trip; a re-run replaces it;
curation (and, for sleep-derived results, sleep re-detection) drops it; and
``detect_analyses`` sees it.
"""

import itertools

import numpy as np
import pandas as pd
import pytest

from clockwork.app.analysis_detection import detect_analyses
from clockwork.core import dam_utilities, result_tables, sleep_analysis, sleep_state_metrics
from clockwork.core import phase_shift as ps
from clockwork.core import sleep_deprivation as sd
from clockwork.core.load_and_save_datasets import load_dataset_from_netcdf, save_dataset_to_netcdf

_n = itertools.count()


@pytest.fixture
def reload(tmp_path):
    """Save ``ds`` as a .nc and load it back, as a person reopening it would."""

    def _reload(ds):
        name = f"saved_{next(_n)}.nc"  # one file per save: Windows locks a loaded file
        save_dataset_to_netcdf(ds, name, output_dir=str(tmp_path))
        return load_dataset_from_netcdf(str(tmp_path / name))

    return _reload


def assert_same(a, b, path="result"):
    """Deep equality for the dicts the analyses return: frames, dicts, lists, NaN."""
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), obj=path)
    elif isinstance(a, dict):
        assert [str(k) for k in a] == [str(k) for k in b], path
        for k in a:
            assert_same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and np.isnan(a):
        assert np.isnan(b), path
    else:
        assert a == b, (path, a, b)


# --------------------------------------------------------------- result tables


def test_a_table_comes_back_exactly(unsplit_ds, reload):
    df = pd.DataFrame(
        {
            "text": pd.Series(["a", None, "c"], dtype=object),
            "pandas_str": pd.Series(["x", "y", None], dtype="str"),
            "lists": [[1, 2], [], [3]],
            "dicts": [{"k": 1}, {}, {"k": None}],
            "floats": [1.5, np.nan, 2.0],
            "ints": [1, 2, 3],
            "flags": [True, False, True],
            "numbers_with_gaps": pd.Series([1, None, 3.5], dtype=object),
        }
    )
    stored = result_tables.put_table(unsplit_ds, "sd_test_table", df)
    for ds in (stored, reload(stored)):
        got = result_tables.get_table(ds, "sd_test_table")
        expected = df.assign(numbers_with_gaps=[1.0, np.nan, 3.5])
        pd.testing.assert_frame_equal(got, expected)


def test_an_empty_table_is_not_a_missing_one(unsplit_ds, reload):
    empty = pd.DataFrame({"id": pd.Series([], dtype=object), "x": pd.Series([], dtype=float)})
    stored = result_tables.put_table(unsplit_ds, "sd_empty", empty)
    assert result_tables.get_table(unsplit_ds, "sd_empty") is None
    for ds in (stored, reload(stored)):
        got = result_tables.get_table(ds, "sd_empty")
        assert got is not None and got.empty and list(got.columns) == ["id", "x"]


# --------------------------------------------------------------- sleep deprivation

SD_KW = {"sd_start_zt_minutes": 720, "sd_duration_minutes": 360, "sd_day_index": 1,
         "bin_size_minutes": 30, "phase": "LD"}


@pytest.fixture(scope="module")
def sleep_ds(example_ds):
    return sleep_analysis.sleep_analysis(
        dam_utilities._compute_moving(example_ds), phase="LD", sleep_threshold_sec=300
    )


def test_sleep_deprivation_is_stored_and_reads_back_exactly(sleep_ds, reload):
    expected = sd.compute_sd_analysis(sleep_ds, **SD_KW)
    stored = sd.add_sd_results(sleep_ds, **SD_KW)
    assert sd.sd_results(sleep_ds) is None
    for ds in (stored, reload(stored)):
        assert_same(expected, sd.sd_results(ds))
        assert ds.attrs["sd_day_number"] == 2 and ds.attrs["sd_bin_size_minutes"] == 30
    assert detect_analyses(stored)["sleep_deprivation"]
    assert not detect_analyses(sleep_ds)["sleep_deprivation"]


def test_a_sleep_deprivation_rerun_replaces_the_result(sleep_ds):
    first = sd.add_sd_results(sleep_ds, **SD_KW)
    second = sd.add_sd_results(first, **{**SD_KW, "bin_size_minutes": 60})
    assert second.sizes[sd.SD_ZT_DIM] == 24
    assert_same(sd.compute_sd_analysis(sleep_ds, **{**SD_KW, "bin_size_minutes": 60}),
                sd.sd_results(second))


def test_redetecting_sleep_drops_the_sleep_deprivation_result(sleep_ds):
    """It was computed from the old masks; keeping it would describe sleep that no
    longer exists (rule 8)."""
    stored = sd.add_sd_results(sleep_ds, **SD_KW)
    redone = sleep_analysis.sleep_analysis(stored, phase="LD", sleep_threshold_sec=600)
    assert sd.sd_results(redone) is None
    assert not any(str(k).startswith("sd_") for k in redone.attrs)


def test_curation_drops_the_stored_results(sleep_ds):
    stored = sd.add_sd_results(sleep_ds, **SD_KW)
    clean, _ = dam_utilities.drop_analysis_outputs(stored)
    assert sd.sd_results(clean) is None
    assert not [v for v in clean.variables if str(v).startswith("sd_")]


# --------------------------------------------------------------- phase shift


@pytest.fixture(scope="module")
def pulsed(pulse_ds):
    return dam_utilities.add_pulse_zt(dam_utilities.add_pulse_metadata(pulse_ds))


@pytest.mark.parametrize("matched", [True, False])
@pytest.mark.parametrize("with_response", [True, False])
def test_the_group_comparison_is_stored_and_reads_back_exactly(pulsed, reload, matched, with_response):
    by = ("genotype", "condition")
    control = ps.control_map_from_pulse(pulsed, by)[0] if matched else "A_noLP"
    gres = ps.compute_group_phase_difference(pulsed, control, group_by=by, baseline_day=2)
    pres = None
    if with_response:
        cmap = control if matched else dict.fromkeys(sorted(set(gres["per_day"]["group"])), control)
        pres = ps.compute_phase_response(pulsed, group_by=by, control_map=cmap)
    stored = ps.add_group_phase_results(pulsed, gres, pres, rhythmic_only=True)
    for ds in (stored, reload(stored)):
        got_g, got_p = ps.group_phase_results(ds)
        assert_same(gres, got_g, "gres")
        if with_response:
            assert_same(pres, got_p, "pres")
        else:
            assert got_p is None
        assert ds.attrs["phase_shift_group_rhythmic_only"] == 1
    assert detect_analyses(stored)["phase_shift"]


@pytest.mark.parametrize("method", ["peak", "onset"])
def test_the_per_fly_regression_is_stored_and_reads_back_exactly(pulsed, reload, method):
    results = ps.compute_phase_shift_analysis(pulsed, method=method)
    stored = ps.add_fly_phase_results(pulsed, results)
    for ds in (stored, reload(stored)):
        assert_same(results, ps.fly_phase_results(ds))
    assert detect_analyses(stored)["phase_shift"]


def test_the_two_phase_shift_analyses_keep_their_own_results(pulsed):
    by = ("genotype", "condition")
    control = ps.control_map_from_pulse(pulsed, by)[0]
    gres = ps.compute_group_phase_difference(pulsed, control, group_by=by)
    fly = ps.compute_phase_shift_analysis(pulsed)
    both = ps.add_fly_phase_results(ps.add_group_phase_results(pulsed, gres), fly)
    rerun = ps.add_group_phase_results(both, gres)
    assert ps.fly_phase_results(rerun) is not None, "re-running one dropped the other"
    assert ps.group_phase_results(rerun)[0] is not None
    assert ps.group_phase_results(ps.drop_group_phase_results(rerun)) == (None, None)
    assert ps.fly_phase_results(ps.drop_group_phase_results(rerun)) is not None
    assert not detect_analyses(pulsed)["phase_shift"]


# --------------------------------------------------------------- ultradian


@pytest.fixture(scope="module")
def ultradian(states_ds):
    """Both groups' wavelet runs on the LD epoch, stored in turn."""
    from clockwork.core.periodograms import sleep_cwt_analysis

    groups = sorted({str(g) for g in states_ds["group"].values})
    states = tuple(sleep_state_metrics.states_with_data(states_ds))
    out = states_ds
    runs = {}
    for g in groups:
        flies = [str(i) for i, gg in zip(states_ds["id"].values, states_ds["group"].values) if gg == g]
        cwt = sleep_cwt_analysis(states_ds, states=states, fly_ids=flies, full_range=(1, 32), phase="LD")
        runs[g] = cwt
        out = sleep_state_metrics.add_ultradian_results(
            out, cwt, group=g, phase="LD", states=states, period_range=(1, 32)
        )
    return out, runs, states


def test_ultradian_results_are_kept_per_group_and_epoch(ultradian, reload):
    stored, runs, states = ultradian
    for ds in (stored, reload(stored)):
        per_fly, run_table = sleep_state_metrics.ultradian_results(ds)
        assert sorted(run_table["group"]) == sorted(runs)
        for g, cwt in runs.items():
            ls, _ = sleep_state_metrics.ultradian_tests(cwt, states)
            tested = [s for s in states if f"ultra_ls_period_{s}" in ls.data_vars]
            assert tested, "the fixture produced no ultradian result to check"
            assert set(per_fly.loc[per_fly["group"] == g, "state"]) == set(tested)
            for state in tested:
                rows = per_fly[(per_fly["group"] == g) & (per_fly["state"] == state)]
                expected = ls[f"ultra_ls_period_{state}"].sel(id=rows["id"].tolist()).values
                np.testing.assert_allclose(
                    rows["ls_period_hours"].to_numpy(), expected, equal_nan=True
                )
    assert detect_analyses(stored)["sleep_ultradian"]


def test_rerunning_one_group_replaces_only_its_rows(ultradian):
    stored, runs, states = ultradian
    g = sorted(runs)[0]
    again = sleep_state_metrics.add_ultradian_results(
        stored, runs[g], group=g, phase="LD", states=states, period_range=(2, 30)
    )
    before, _ = sleep_state_metrics.ultradian_results(stored)
    after, run_table = sleep_state_metrics.ultradian_results(again)
    assert len(after) == len(before)
    assert run_table.set_index("group").loc[g, "min_period_hours"] == 2.0
    assert len(run_table) == len(runs)


def test_recutting_sleep_states_drops_the_ultradian_results(ultradian):
    stored, _, _ = ultradian
    recut = sleep_analysis.reclassify_sleep_states(stored, short_max_min=20, inter_max_min=50)
    assert sleep_state_metrics.ultradian_results(recut) == (None, None)
    assert not detect_analyses(recut)["sleep_ultradian"]


# --------------------------------------------------------------- the pages


def test_the_sleep_deprivation_page_shows_a_stored_result(app, sleep_ds):
    """A reloaded .nc has no session state; the page reads the dataset."""
    at = app(ds=sd.add_sd_results(sleep_ds, **SD_KW), page="sleep_deprivation")
    assert not at.exception, at.exception
    assert not [i for i in at.info if "click **Run**" in i.value]
    assert at.get("plotly_chart"), "no result figures"


def test_the_phase_shift_page_shows_a_stored_comparison(app, pulse_ds):
    at = app(ds=pulse_ds, page="phase_shift")
    at = [b for b in at.button if "Run Group Phase Comparison" in b.label][0].click().run()
    assert not at.exception, at.exception
    stored = at.session_state["dataset"]
    # A fresh session on the saved dataset: nothing carried over but the dataset.
    at2 = app(ds=stored, page="phase_shift")
    assert not at2.exception, at2.exception
    assert not [i for i in at2.info if "click **Run** to compare" in i.value]
