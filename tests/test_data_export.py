"""Save & export → Export data, and the page shortcuts that write the same workbooks.

The tab and every analysis page's save button go through one builder
(pipeline.workbooks.build_workbook), so a shortcut cannot write anything the
central export does not — checked here by building both and comparing. The
statistics a page draws on its figures are on the workbook's Statistics sheet,
computed the way the page computes them.
"""

import zipfile

import numpy as np
import openpyxl
import pandas as pd
import pytest

from clockwork.core import dam_utilities, group_stats, plotting, sleep_analysis
from clockwork.pipeline import workbooks as wb


@pytest.fixture(scope="module")
def sleep_ds(master_ds):
    return sleep_analysis.sleep_analysis(
        dam_utilities._compute_moving(master_ds), phase="both", sleep_threshold_sec=300
    )


@pytest.fixture(scope="module")
def example_sleep(example_ds):
    """Real flies, enough per group for the tests to run (they need 3)."""
    return sleep_analysis.sleep_analysis(
        dam_utilities._compute_moving(example_ds), phase="both", sleep_threshold_sec=300
    )


def _book(path):
    return {name: pd.read_excel(path, sheet_name=name, header=None) for name in openpyxl.load_workbook(path).sheetnames}


# --------------------------------------------------------------- the statistics sheet


def test_the_statistics_are_the_pages_tests(example_sleep):
    """Sleep & activity tests sleep totals rank-based, one value per fly, every group."""
    sheets = dict(wb.build_workbook(example_sleep, "sleep"))
    stats = sheets["Statistics"]
    view = dam_utilities.select_phase(example_sleep, "LD")[0]
    per_fly = plotting.per_fly_summary_table(view, "sleep", bin_size_minutes=30)
    order = sorted(set(per_fly["Group"]))
    expected = group_stats.stats_table(
        [group_stats.compare_frame(per_fly, "All Day", "Group", group_stats.RANK, order=order,
                                   measure="Sleep All Day (LD)")]
    )
    got = stats[stats.iloc[:, 0].astype(str).str.contains("Sleep All Day")].reset_index(drop=True)
    assert not got.empty
    pd.testing.assert_frame_equal(got, expected.reset_index(drop=True), check_dtype=False)


def test_no_statistics_without_group_sheets(example_sleep):
    assert "Statistics" in dict(wb.build_workbook(example_sleep, "sleep"))
    per_fly = dict(wb.build_workbook(example_sleep, "sleep", wb.ExportOptions(level="per_fly")))
    assert "Statistics" not in per_fly


# --------------------------------------------------------------- writing a set


def test_export_writes_one_workbook_each_and_a_zip(sleep_ds, tmp_path):
    folder = tmp_path / "run"
    result = wb.export_workbooks(sleep_ds, ["activity", "sleep", "phase_shift"], folder=folder, make_zip=True)
    assert [p.name for p in result.files] == [wb.workbook_filename(sleep_ds, k) for k in ("activity", "sleep")]
    assert "phase_shift" in result.failed and "not been run" in result.failed["phase_shift"]
    with zipfile.ZipFile(result.zip_path) as zf:
        assert sorted(zf.namelist()) == sorted(f"run/{p.name}" for p in result.files)
    assert openpyxl.load_workbook(result.files[0]).sheetnames[-1] == "Parameters"


# --------------------------------------------------------------- the tab


def _tab(app, ds, tmp_path, **state):
    return app(ds=ds, page="export_data", export_tab="Export data", working_dir=str(tmp_path), **state)


def test_the_tab_greys_out_what_has_not_run(app, sleep_ds, tmp_path):
    at = _tab(app, sleep_ds, tmp_path)
    assert not at.exception, at.exception
    boxes = {c.label: c for c in at.checkbox if c.key and c.key.startswith("data_export_")}
    assert boxes["Sleep"].value is True and not boxes["Sleep"].disabled
    assert boxes["Sleep deprivation"].disabled and boxes["Sleep deprivation"].value is False
    assert boxes["CWT over time"].disabled  # not run here
    assert any("Sleep deprivation has not been run" in c.value for c in at.caption)
    assert [t.label for t in at.tabs][:3] == ["Save session (.nc)", "Export data", "Settings (.yaml)"]


def test_the_tab_writes_the_ticked_workbooks(app, sleep_ds, tmp_path):
    at = _tab(app, sleep_ds, tmp_path, data_export_level="group")
    at.checkbox(key="data_export_activity").uncheck()
    at.checkbox(key="data_export_zip").check()
    at.session_state["export_tab"] = "Export data"
    at = at.button(key="data_export_run").click().run()
    assert not at.exception, at.exception
    result = at.session_state["_data_export_result"]
    names = {p.name.split("_")[0].split(".")[0] for p in result.files}
    assert "Activity" not in names and "Sleep" in names
    assert result.zip_path is not None and result.zip_path.is_file()
    book = openpyxl.load_workbook(next(p for p in result.files if p.name.startswith("Sleep_") or p.name == "Sleep.xlsx"))
    assert all("per fly" not in n for n in book.sheetnames)
    params = pd.read_excel(result.files[0], sheet_name="Parameters")
    assert "group averages" in set(params["Value"].astype(str))


# --------------------------------------------------------------- the shortcuts


def test_a_page_shortcut_writes_the_central_workbook(app, sleep_ds, tmp_path):
    """Sleep & activity's Sleep button: the central builder on the page's view."""
    at = app(ds=sleep_ds, page="sleep_activity", working_dir=str(tmp_path), sleep_activity_tab="Sleep")
    assert not at.exception, at.exception
    buttons = [b for b in at.button if b.key == "dl_sleep"]
    assert buttons, "the Sleep workbook button is missing"
    at = buttons[0].click().run()
    assert not at.exception, at.exception
    written = sorted(tmp_path.rglob("Sleep*.xlsx"))
    assert written, "nothing was written"
    shortcut = openpyxl.load_workbook(written[0]).sheetnames
    view = dam_utilities.select_phase(sleep_ds, "LD")[0]
    central = [n for n, _ in wb.build_workbook(view, "sleep")]
    assert shortcut == central


def test_only_groups_narrows_to_the_selection(sleep_ds):
    from clockwork.app.export_helpers import only_groups

    group = str(sleep_ds["group"].values[0])
    narrowed = only_groups(sleep_ds, [group])
    assert set(np.asarray(narrowed["group"].values).astype(str)) == {group}
    assert only_groups(sleep_ds, []) is sleep_ds
