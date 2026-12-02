"""Large components: stored on the dataset, optional in the saved file.

Per-fly time series and spectra and the wavelet surfaces are what figures are
drawn from, and they are most of a saved file's size. Save & export lists them
and can leave them out; a file saved that way says so, keeps every smaller result,
and the pages that draw from them can tell "left out" from "never run".

Two results that used to exist only for a session are now among them: the Period
page's group-averaged scalograms and the Sleep states wavelet runs.
"""

import itertools

import numpy as np
import pytest
import xarray as xr

from clockwork.core import large_components as lc
from clockwork.core import result_tables, sleep_analysis, sleep_state_metrics
from clockwork.core.load_and_save_datasets import load_dataset_from_netcdf, save_dataset_to_netcdf
from clockwork.pipeline import scalograms

_n = itertools.count()


@pytest.fixture
def reload(tmp_path):
    def _reload(ds):
        name = f"saved_{next(_n)}.nc"
        save_dataset_to_netcdf(ds, name, output_dir=str(tmp_path))
        return load_dataset_from_netcdf(str(tmp_path / name))

    return _reload


def _with_period_outputs(ds):
    """``ds`` with the shapes a period run leaves: scalars, spectra, ridges."""
    n = ds.sizes["id"]
    rng = np.random.default_rng(0)
    out = ds.assign_coords(
        ls_periodogram_periods=np.linspace(16, 36, 50),
        ac_lag=np.arange(30),
        cwt_time=np.arange(40),
        cwt_periodogram_periods=np.linspace(16, 36, 8),
    )
    out["cwt_period"] = ("id", np.full(n, 24.0))
    out["ls_period"] = ("id", np.full(n, 24.0))
    out["ls_periodogram"] = (("id", "ls_periodogram_periods"), rng.random((n, 50)))
    out["ac_correlogram"] = (("id", "ac_lag"), rng.random((n, 30)))
    out["cwt_powerseries"] = (("id", "cwt_periodogram_periods"), rng.random((n, 8)))
    out["cwt_ridge_periods"] = (("id", "cwt_time"), rng.random((n, 40)))
    out["cwt_ridge_powers"] = (("id", "cwt_time"), rng.random((n, 40)))
    return out


def _averages(ds):
    groups = sorted({str(g) for g in ds["group"].values})
    return [
        {
            "group": g,
            "n_flies": 3,
            "mean_power": np.random.default_rng(i).random((8, 20)).astype(np.float32),
            "period_axis": np.linspace(16, 36, 8),
            "time_h": (np.arange(20) * 0.5).astype(np.float32),
            "period_range": (16.0, 36.0),
            "phase_label": "DD",
        }
        for i, g in enumerate(groups)
    ]


# --------------------------------------------------------------- the registry


def test_the_large_components_are_listed_with_their_size(unsplit_ds):
    ds = scalograms.add_group_average_scalograms(_with_period_outputs(unsplit_ds), _averages(unsplit_ds))
    found = {comp.key: size for comp, size in lc.present(ds)}
    assert set(found) == {"cwt_ridges", "spectra", "cwt_group_scalograms"}
    assert found["cwt_ridges"] == ds["cwt_ridge_periods"].nbytes + ds["cwt_ridge_powers"].nbytes
    assert lc.present(unsplit_ds) == []


def test_leaving_them_out_keeps_every_other_result(unsplit_ds, reload):
    full = scalograms.add_group_average_scalograms(_with_period_outputs(unsplit_ds), _averages(unsplit_ds))
    slim = reload(lc.drop(full))
    assert lc.present(slim) == []
    # The numbers computed from them stay.
    assert {"cwt_period", "ls_period", "activity"} <= set(slim.data_vars)
    # So do their now-unused axes go, and nothing the master itself uses.
    assert "ac_lag" not in slim.coords and "cwt_time" not in slim.coords
    assert slim.sizes["id"] == full.sizes["id"] and slim.sizes["time"] == full.sizes["time"]
    assert set(lc.omitted(slim)) == {"cwt_ridges", "spectra", "cwt_group_scalograms"}
    assert lc.was_omitted(slim, "spectra")
    assert scalograms.stored_group_average_scalograms(slim) == []


def test_the_record_follows_what_is_still_missing(unsplit_ds):
    slim = lc.drop(_with_period_outputs(unsplit_ds), ["spectra"])
    assert lc.omitted(slim) == ["spectra"]
    # Saving the reloaded file again, keeping everything, still says spectra are out.
    assert lc.omitted(lc.keep_record(slim)) == ["spectra"]
    # Re-running brings them back, and the record forgets them.
    rerun = _with_period_outputs(slim)
    assert not lc.was_omitted(rerun, "spectra")
    assert lc.omitted(lc.keep_record(rerun)) == []


def test_a_file_saved_with_hmm_results_still_loads(unsplit_ds, reload):
    """The HMM was removed. A .nc an earlier version saved with HMM results, and
    with its HMM confidence left out, loads; the HMM is ignored, and exporting the
    settings says it was left out."""
    from clockwork.pipeline.export import config_from_dataset

    old = unsplit_ds.assign(hmm_state=xr.zeros_like(unsplit_ds["activity"], dtype="int8"))
    old.attrs.update({"hmm_n_states": 4, lc.OMITTED_ATTR: '["spectra", "hmm_confidence"]'})
    ds = reload(old)
    assert lc.omitted(ds) == ["spectra"]
    _, notes = config_from_dataset(ds)
    assert any("HMM has been removed" in n for n in notes)


def test_curation_clears_the_record(unsplit_ds):
    from clockwork.core import dam_utilities

    slim = lc.drop(_with_period_outputs(unsplit_ds))
    clean, _ = dam_utilities.drop_analysis_outputs(slim)
    assert lc.omitted(clean) == []


# --------------------------------------------------------------- group scalograms


def test_group_scalograms_are_stored_and_read_back(unsplit_ds, reload):
    averages = _averages(unsplit_ds)
    stored = scalograms.add_group_average_scalograms(unsplit_ds, averages, flag=None)
    for ds in (stored, reload(stored)):
        back = scalograms.stored_group_average_scalograms(ds)
        assert [b["group"] for b in back] == [a["group"] for a in averages]
        for a, b in zip(averages, back):
            np.testing.assert_array_equal(a["mean_power"], b["mean_power"])
            np.testing.assert_allclose(a["period_axis"], b["period_axis"])
            np.testing.assert_allclose(a["time_h"], b["time_h"])
            assert b["flag"] is None and b["period_range"] == a["period_range"]
            assert len(b["flies_offered"]) == int((unsplit_ds["group"].values == a["group"]).sum())


def test_computing_a_group_again_replaces_only_that_group(unsplit_ds):
    averages = _averages(unsplit_ds)
    stored = scalograms.add_group_average_scalograms(unsplit_ds, averages)
    redo = dict(averages[0], n_flies=1, mean_power=np.zeros((8, 20), dtype=np.float32))
    again = scalograms.add_group_average_scalograms(stored, [redo], flag="ac_rhythmic")
    back = {b["group"]: b for b in scalograms.stored_group_average_scalograms(again)}
    assert len(back) == len(averages)
    assert back[redo["group"]]["n_flies"] == 1 and back[redo["group"]]["flag"] == "ac_rhythmic"
    assert back[averages[1]["group"]]["n_flies"] == 3


def test_a_new_cwt_run_drops_the_old_scalograms(unsplit_ds):
    from clockwork.pipeline.period import merge_period_outputs

    stored = scalograms.add_group_average_scalograms(unsplit_ds, _averages(unsplit_ds))
    # A run's result is computed on a copy of the master, so it carries the
    # master's own records of the stored scalograms: they must not come back.
    result = xr.Dataset({"cwt_period": ("id", np.full(unsplit_ds.sizes["id"], 24.0))},
                        coords={"id": unsplit_ds["id"].values}, attrs=dict(stored.attrs))
    merged = merge_period_outputs(stored, result)
    assert scalograms.stored_group_average_scalograms(merged) == []
    assert not [k for k in merged.attrs if str(k).startswith("cwt_scalogram_")]
    # Another method's run leaves them alone.
    ls = result.rename({"cwt_period": "ls_period"})
    assert scalograms.stored_group_average_scalograms(merge_period_outputs(stored, ls))


# --------------------------------------------------------------- sleep-state wavelets


@pytest.fixture(scope="module")
def wavelet_run(states_ds):
    from clockwork.core.periodograms import sleep_cwt_analysis

    flies = [str(i) for i, g in zip(states_ds["id"].values, states_ds["group"].values)
             if g == states_ds["group"].values[0]]
    states = tuple(sleep_state_metrics.states_with_data(states_ds))
    cwt = sleep_cwt_analysis(states_ds, states=states, fly_ids=flies, full_range=(1, 32), phase="LD")
    group = str(states_ds["group"].values[0])
    stored = sleep_state_metrics.add_wavelet_run(
        states_ds, cwt, group=group, phase="LD", period_range=(1, 32), fly_ids=flies
    )
    return stored, cwt, group, flies


def test_a_wavelet_run_is_stored_and_read_back(wavelet_run, states_ds, reload):
    stored, cwt, group, flies = wavelet_run
    for ds in (stored, reload(stored)):
        back = sleep_state_metrics.stored_wavelet_run(
            ds, group=group, phase="LD", period_range=(1, 32), fly_ids=flies
        )
        xr.testing.assert_allclose(cwt, back)
        assert back.attrs == cwt.attrs
    # The run covers one group's flies; the master keeps all of them, in order.
    assert list(stored["id"].values) == list(states_ds["id"].values)


def test_a_stored_run_is_only_used_for_the_run_it_was(wavelet_run):
    stored, _, group, flies = wavelet_run
    find = sleep_state_metrics.stored_wavelet_run
    assert find(stored, group=group, phase="DD") is None
    assert find(stored, group=group, phase="LD", period_range=(2, 30)) is None
    assert find(stored, group=group, phase="LD", fly_ids=flies[:-1]) is None


def test_rerunning_a_group_replaces_its_run(wavelet_run):
    stored, cwt, group, flies = wavelet_run
    again = sleep_state_metrics.add_wavelet_run(
        stored, cwt.isel(id=[0]), group=group, phase="LD", period_range=(1, 32), fly_ids=flies[:1]
    )
    runs = sleep_state_metrics.wavelet_runs(again)
    assert len(runs) == 1
    assert len(result_tables.dataset_names(again, "sleep_wavelet_r")) == 1


def test_recutting_sleep_states_drops_the_wavelet_runs(wavelet_run):
    stored = wavelet_run[0]
    recut = sleep_analysis.reclassify_sleep_states(stored, short_max_min=20, inter_max_min=50)
    assert sleep_state_metrics.wavelet_runs(recut) is None
    assert not result_tables.dataset_names(recut, "sleep_wavelet_")


def test_wavelet_runs_are_a_large_component(wavelet_run):
    stored = wavelet_run[0]
    assert "sleep_wavelets" in {c.key for c, _ in lc.present(stored)}
    assert sleep_state_metrics.wavelet_runs(lc.drop(stored)) is None


# --------------------------------------------------------------- the save page


def _save(app, ds, tmp_path, *, keep):
    at = app(ds=ds, page="export_data")
    at.text_input(key="export_dir").set_value(str(tmp_path))
    at.text_input(key="export_filename").set_value("out")
    at.checkbox(key="save_large_components").set_value(keep)
    at = at.button(key="save_nc").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    return at, load_dataset_from_netcdf(str(tmp_path / "out.nc"))


def test_the_save_page_lists_them_and_leaves_them_out_when_unticked(app, unsplit_ds, tmp_path):
    ds = _with_period_outputs(unsplit_ds)
    at, saved = _save(app, ds, tmp_path, keep=False)
    listing = " ".join(m.value for m in at.markdown)
    assert "CWT ridges" in listing and "Periodograms and correlograms" in listing
    assert lc.present(saved) == []
    assert "cwt_period" in saved.data_vars
    assert set(lc.omitted(saved)) == {"cwt_ridges", "spectra"}
    # The session's own dataset is untouched: only the file is slimmer.
    assert "cwt_ridge_periods" in at.session_state["dataset"].data_vars


def test_the_save_page_keeps_them_by_default(app, unsplit_ds, tmp_path):
    ds = _with_period_outputs(unsplit_ds)
    at = app(ds=ds, page="export_data")
    assert at.checkbox(key="save_large_components").value is True
    _, saved = _save(app, ds, tmp_path, keep=True)
    assert {c.key for c, _ in lc.present(saved)} == {"cwt_ridges", "spectra"}
    assert lc.omitted(saved) == []
