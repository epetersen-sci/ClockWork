"""The per-analysis Excel workbooks (pipeline.workbooks).

The numbers are checked against an independent computation straight from the
xarray dataset — not against the builders themselves — on a real analysed slice of
example_data, and the layout rules the workbooks promise are checked as rules:
missing is blank, epochs are separate sheets, group sheets are Mean/SD/N per
group with N counting flies that have a value, mean period is over rhythmic flies,
and every workbook ends with a Parameters sheet that can repeat the run.
"""

import io

import numpy as np
import openpyxl
import pandas as pd
import pytest
import xarray as xr

from clockwork import pipeline
from clockwork.core import dam_utilities, large_components, sleep_deprivation
from clockwork.pipeline import workbooks as wb
from clockwork.pipeline.period import CWT, MESA, Autocorrelation, LombScargle, Methods, PeriodConfig

FLIES = [f"20250115_{m}_{k}" for m in (17, 18) for k in (1, 2, 3, 4)]


@pytest.fixture(scope="module")
def analysed(example_ds):
    """Eight example flies through the real pipeline: curation, the split, all four
    period methods, sleep and a quick HMM."""
    ds = pipeline.curate(example_ds.sel(id=FLIES), pipeline.CurationConfig()).live
    ds = pipeline.split(ds, pipeline.SplitConfig())
    period = PeriodConfig(
        methods=Methods(
            lomb_scargle=LombScargle(), autocorrelation=Autocorrelation(), cwt=CWT(), mesa=MESA()
        )
    )
    ds = pipeline.run_period(ds, period)
    ds = pipeline.detect_sleep(ds, pipeline.SleepConfig())
    hmm = pipeline.HmmConfig(phase="LD", preset="wiggin", n_states=3, n_restarts=2, n_iter=10)
    return pipeline.run_hmm(ds, hmm).master


def _sheets(ds, key, **kw):
    return dict(wb.build_workbook(ds, key, wb.ExportOptions(**kw)))


def _ld(ds):
    return dam_utilities.select_phase(ds, "LD")[0]


# --------------------------------------------------------------- what can be exported


def test_greyed_out_analyses_say_why(analysed):
    avail = wb.availability(analysed)
    for key in ("activity", "sleep", "sleep_bouts", "sleep_states", "period", "spectra",
                "cwt_ridges", "hmm"):
        assert avail[key] is None, (key, avail[key])
    assert "Sleep deprivation has not been run" in avail["sleep_deprivation"]
    with pytest.raises(ValueError, match="Phase shift"):
        wb.build_workbook(analysed, "phase_shift")


def test_a_component_left_out_at_save_says_so(analysed):
    slim = large_components.drop(analysed, ["spectra"])
    assert "Save large components" in wb.availability(slim)["spectra"]


@pytest.mark.parametrize("key", ["activity", "sleep", "sleep_bouts", "sleep_states", "period",
                                 "rhythmicity", "spectra", "cwt_ridges", "hmm"])
def test_every_workbook_builds_and_ends_with_parameters(analysed, key):
    sheets = wb.build_workbook(analysed, key, wb.ExportOptions(other_epoch=True))
    names = [n for n, _ in sheets]
    assert names[-1] == "Parameters" and len(names) > 1
    assert len({n.lower() for n in names}) == len(names)
    assert all(len(n) <= 31 and not set(n) & set("[]:*?/\\") for n in names)
    buf = io.BytesIO()
    wb.write_workbook(buf, sheets)
    assert openpyxl.load_workbook(buf).sheetnames == names


# --------------------------------------------------------------- layout rules


def test_levels_choose_the_sheets(analysed):
    per_fly = _sheets(analysed, "sleep", level="per_fly")
    group = _sheets(analysed, "sleep", level="group")
    assert all("group" not in n for n in per_fly if n != "Parameters")
    assert all("per fly" not in n for n in group if n != "Parameters")


def test_sleep_defaults_to_ld_and_dd_is_its_own_sheet(analysed):
    assert {n for n in _sheets(analysed, "sleep") if n.endswith(" - DD")} == set()
    both = _sheets(analysed, "sleep", other_epoch=True)
    assert "Sleep ZT per fly - LD" in both and "Sleep ZT per fly - DD" in both


def test_a_recording_without_a_split_has_no_epoch_suffix(unsplit_ds):
    names = list(_sheets(unsplit_ds, "activity"))
    assert "Activity ZT per fly" in names


def test_missing_minutes_are_blank_cells(analysed):
    """-1 (not measured) must never reach the sheet as a number or a zero."""
    ds = analysed.copy(deep=True)
    fly = str(ds["id"].values[0])
    sleep = ds["sleep"].transpose("id", "time").values.copy()
    sleep[0, : 2 * 60] = -1  # ZT0-2 of day 1 unmeasured for one fly
    ds["sleep"] = (("id", "time"), sleep)
    sheets = wb.build_workbook(ds, "sleep", wb.ExportOptions(per_minute=True, bin_minutes=30))
    minute = dict(sheets)["Sleep per minute - LD"]
    assert minute.loc[minute["Minute"] < 120, fly].isna().all()
    buf = io.BytesIO()
    wb.write_workbook(buf, sheets)
    xl = openpyxl.load_workbook(buf)["Sleep per minute - LD"]
    header = [c.value for c in xl[1]]
    col = header.index(fly) + 1
    assert all(xl.cell(row=r, column=col).value is None for r in range(2, 2 + 120))
    assert xl.cell(row=2 + 200, column=col).value in (0, 1)


# --------------------------------------------------------------- numbers, independently


def test_zt_group_means_match_xarray(analysed):
    """Group Mean / N per ZT bin, recomputed with xarray from the LD view."""
    group_sheet = _sheets(analysed, "activity", bin_minutes=60)["Activity ZT group - LD"]
    view = _ld(analysed)
    act = view["activity"].astype(float)
    zt_bin = (act["time"] % 1440) // 60 * 60
    per_fly = act.groupby(zt_bin.rename("zt_bin")).mean("time", skipna=True)  # (zt_bin, id)
    for group in sorted({str(g) for g in view["group"].values}):
        flies = per_fly.sel(id=view["id"].values[view["group"].values == group])
        expected_mean = flies.mean("id", skipna=True).values
        expected_n = flies.notnull().sum("id").values
        np.testing.assert_allclose(group_sheet[(group, "Mean")].to_numpy(), expected_mean, rtol=1e-9)
        np.testing.assert_array_equal(group_sheet[(group, "N")].to_numpy(), expected_n)


def test_sleep_per_fly_bins_match_xarray(analysed):
    sheet = _sheets(analysed, "sleep", level="per_fly", bin_minutes=120)["Sleep ZT per fly - LD"]
    view = _ld(analysed)
    sl = view["sleep"].where(view["sleep"] >= 0)
    zt_bin = (sl["time"] % 1440) // 120 * 120
    expected = sl.groupby(zt_bin.rename("zt_bin")).mean("time").transpose("id", "zt_bin")
    for _, row in sheet.iterrows():
        np.testing.assert_allclose(
            # Bins are labelled by their closing edge: ZT2 is ZT0-2.
            row[[f"ZT{h:g}" for h in range(2, 25, 2)]].to_numpy(dtype=float),
            expected.sel(id=row["ID"]).values,
            rtol=1e-9,
        )


def test_mean_period_is_over_each_methods_rhythmic_flies(analysed):
    group_sheet = _sheets(analysed, "period")["Period group"]
    for label, period, flag in (
        ("Lomb-Scargle", "ls_period", "ls_rhythmic"),
        ("Autocorrelation", "ac_period", "ac_rhythmic"),
        ("CWT", "cwt_period", "cwt_rhythmic"),
        ("MESA", "mesa_period", "ac_rhythmic"),  # MESA's call is autocorrelation's
    ):
        rhythmic = analysed[period].where(analysed[flag])
        means = rhythmic.groupby("group").mean()
        counts = rhythmic.notnull().groupby("group").sum()
        row = group_sheet.loc[f"{label} period (h)"]
        for group in means["group"].values:
            n = int(counts.sel(group=group))
            assert row[(str(group), "N")] == n
            if n:
                assert row[(str(group), "Mean")] == pytest.approx(float(means.sel(group=group)))


def test_period_per_fly_is_the_dataset_values(analysed):
    per_fly = _sheets(analysed, "period")["Period per fly"].set_index("ID")
    for fly in analysed["id"].values:
        got = per_fly.loc[str(fly), "CWT period (h)"]
        want = float(analysed["cwt_period"].sel(id=fly))
        assert (np.isnan(got) and np.isnan(want)) or got == pytest.approx(want)


def test_spectra_curves_are_the_stored_curves(analysed):
    sheet = _sheets(analysed, "spectra", level="per_fly")["LS per fly"].set_index("ID")
    fly = str(analysed["id"].values[0])
    np.testing.assert_allclose(
        sheet.loc[fly].drop("Group").to_numpy(dtype=float),
        analysed["ls_periodogram"].sel(id=fly).values,
        equal_nan=True,
    )


def test_hmm_occupancy_matches_xarray(analysed):
    occ = _sheets(analysed, "hmm", level="per_fly")["Occupancy per fly"].set_index("ID")
    state = analysed["hmm_state"]
    fitted = state.where(state >= 0)
    expected = (fitted == 0).sum("time") / fitted.notnull().sum("time") * 100
    for fly in analysed["id"].values:
        if int(fitted.sel(id=fly).notnull().sum()):
            assert occ.loc[str(fly)].iloc[1] == pytest.approx(float(expected.sel(id=fly)))


# --------------------------------------------------------------- the parameters sheet


def test_parameters_hold_the_settings_and_nothing_blank(analysed):
    params = _sheets(analysed, "sleep", bin_minutes=60)["Parameters"]
    lookup = {(s, k): v for s, k, v in params.itertuples(index=False)}
    assert lookup[("Export", "ZT bin (minutes)")] == 60
    assert lookup[("Settings: analyses.sleep", "threshold_seconds")] == 300
    # An unset setting is explained or left off, never a blank cell.
    assert lookup[("Settings: groups", "keep")] == "every group (no subset)"
    assert ("Settings: inputs", "dataset") not in lookup
    assert not params["Value"].map(lambda v: isinstance(v, str) and not v.strip()).any()
    # What the sheets themselves show is not repeated, and the config file is
    # Settings (.yaml)'s job, not this sheet's.
    assert not {"Non-default epoch included", "Per-minute sheets"} & set(params["Setting"])
    assert not params["Section"].str.startswith("Config file").any()


def test_sheets_are_formatted_for_reading(analysed):
    buf = io.BytesIO()
    wb.write_workbook(buf, wb.build_workbook(analysed, "sleep"))
    book = openpyxl.load_workbook(buf)
    params = book["Parameters"]
    assert all(c.font.bold for c in params[1])
    assert params.freeze_panes == "A2"
    assert all(params.cell(row=r, column=3).alignment.horizontal == "left" for r in range(2, params.max_row + 1))
    # Columns are sized to their contents, not left at Excel's default.
    widths = {k: d.width for k, d in params.column_dimensions.items()}
    assert widths["C"] > widths["A"] > 8
    group = book["Sleep ZT group - LD"]
    assert group.freeze_panes == "A4"  # group / statistic / index-name rows


def test_gui_only_settings_are_listed(analysed):
    ds = sleep_deprivation.add_sd_results(
        analysed, sd_start_zt_minutes=720, sd_duration_minutes=360, sd_day_index=1, bin_size_minutes=60
    )
    sheets = _sheets(ds, "sleep_deprivation")
    params = sheets["Parameters"]
    rows = dict(zip(params["Setting"], params["Value"]))
    assert rows["sd_start_zt_minutes"] == 720 and rows["sd_bin_size_minutes"] == 60
    # The group baseline profile is the stored per-fly profiles' mean.
    res = sleep_deprivation.sd_results(ds)
    base = res["baseline_profile"]
    grp = str(base["group"].iloc[0])
    np.testing.assert_allclose(
        sheets["Baseline group"][(grp, "Mean")].to_numpy(),
        base[base["group"] == grp].sort_values("zt_bin_minute")["mean"].to_numpy(),
    )


# --------------------------------------------------------------- the other analyses


def test_phase_shift_workbook(pulse_ds):
    from clockwork.core import phase_shift as ps

    pulsed = dam_utilities.add_pulse_zt(dam_utilities.add_pulse_metadata(pulse_ds))
    by = ("genotype", "condition")
    cmap = ps.control_map_from_pulse(pulsed, by)[0]
    gres = ps.compute_group_phase_difference(pulsed, cmap, group_by=by)
    pres = ps.compute_phase_response(pulsed, group_by=by, control_map=cmap)
    ds = ps.add_fly_phase_results(ps.add_group_phase_results(pulsed, gres, pres),
                                  ps.compute_phase_shift_analysis(pulsed))
    sheets = _sheets(ds, "phase_shift")
    pd.testing.assert_frame_equal(sheets["Group vs control by day"], gres["per_day"].reset_index(drop=True))
    assert {"Phase response per fly", "Regression per fly", "Daily markers"} <= set(sheets)
    assert "phase_shift_group_params" in set(sheets["Parameters"]["Setting"].str.split(".").str[0])


def test_scalogram_workbook(unsplit_ds):
    from clockwork.pipeline import scalograms

    avg = {
        "group": "ctrl-25C", "n_flies": 2, "mean_power": np.arange(12.0).reshape(3, 4),
        "period_axis": np.array([20.0, 24.0, 28.0]), "time_h": np.array([0.0, 0.5, 1.0, 1.5]),
        "period_range": (20.0, 28.0), "phase_label": "DD",
    }
    ds = scalograms.add_group_average_scalograms(unsplit_ds, [avg])
    sheet = _sheets(ds, "scalograms")["Scalogram ctrl-25C"]
    np.testing.assert_array_equal(sheet.to_numpy(), avg["mean_power"])
    assert list(sheet.index) == [20.0, 24.0, 28.0]
    assert isinstance(sheet, pd.DataFrame) and xr is not None


def test_ultradian_and_sleep_state_scalogram_workbooks(states_ds):
    from clockwork.core import sleep_state_metrics as ssm
    from clockwork.core.periodograms import sleep_cwt_analysis

    group = str(states_ds["group"].values[0])
    flies = [str(i) for i, g in zip(states_ds["id"].values, states_ds["group"].values) if g == group]
    states = tuple(ssm.states_with_data(states_ds))
    cwt = sleep_cwt_analysis(states_ds, states=states, fly_ids=flies, full_range=(1, 32), phase="LD")
    ds = ssm.add_ultradian_results(states_ds, cwt, group=group, phase="LD", states=states, period_range=(1, 32))
    ds = ssm.add_wavelet_run(ds, cwt, group=group, phase="LD", period_range=(1, 32), fly_ids=flies)

    ultra = _sheets(ds, "ultradian")
    per_fly, _ = ssm.ultradian_results(ds)
    assert len(ultra["Ultradian per fly"]) == len(per_fly)
    assert {"Ultradian group", "Ultradian percent", "Wavelet runs"} <= set(ultra)

    surfaces = _sheets(ds, "sleep_wavelets")
    surface_sheets = [n for n in surfaces if n.endswith("surface")]
    assert surface_sheets
    state = surface_sheets[0].split()[-2]
    np.testing.assert_allclose(
        surfaces[surface_sheets[0]].to_numpy(),
        cwt[f"sleep_cwt_{state}_full_avg_surface"].values,
    )


def test_grouped_sheets_set_each_group_apart(analysed):
    buf = io.BytesIO()
    wb.write_workbook(buf, wb.build_workbook(analysed, "sleep"))
    book = openpyxl.load_workbook(buf)
    groups = sorted({str(g) for g in analysed["group"].values})
    zt = book["Sleep ZT group - LD"]
    # One line down the sheet at the start of each group's Mean | SD | N, and a
    # darker title over it; the leading zt_hours column is not a group.
    lines = [c.column for c in zt[zt.max_row] if c.border.left.style == "medium"]
    assert len(lines) == len(groups) and lines[0] == 3
    assert {zt.cell(row=1, column=c).value for c in lines} == set(groups)
    assert all(zt.cell(row=1, column=c).fill.start_color.rgb.endswith("B8CCE4") for c in lines)
    per_fly = book["Sleep ZT per fly - LD"]
    assert not [c for c in per_fly[2] if c.border.left.style == "medium"]
