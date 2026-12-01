"""Save & export: the dataset (.nc), the settings that repeat it (.yaml), and the
data of every analysis (Excel), each on its own tab.
"""

import os

import streamlit as st

from clockwork.app import data_export_view, export_helpers
from clockwork.app.ui import experiment
from clockwork.app.ui.guards import require_dataset
from clockwork.core import dam_utilities, large_components
from clockwork.core.dataset_meta import is_split_applied
from clockwork.core.load_and_save_datasets import save_dataset_to_netcdf
from clockwork.pipeline.export import settings_yaml

ds = require_dataset()

# Renaming the experiment here renames the folder every "save to working folder"
# button on every page writes into, including the ones on Sleep & activity and
# Periodograms. It is offered on this page as well as at import because a dataset
# reloaded from .nc never passes through the import field, and because this is
# where someone goes when they want to know where their files went.
experiment.name_control()

# Three kinds of output, three tabs: the session's dataset, the data of every
# analysis as Excel workbooks, and the settings that repeat the run.
# Lazy tabs: only the open tab runs on a rerun (Export data checks every analysis
# for what it can write). Keyed so a button's rerun keeps the tab open.
tab_dataset, tab_export, tab_settings = st.tabs(
    ["Save session (.nc)", "Export data", "Settings (.yaml)"],
    key="export_tab",
    on_change="rerun",
)

if tab_dataset.open:
    with tab_dataset:
        # ============================================================
        # Save NetCDF
        # ============================================================
        st.subheader("Save Dataset (NetCDF)")

        save_dir = st.text_input(
            "Output directory",
            value=dam_utilities.resolve_export_dir(ds, st.session_state.get("working_dir")),
            key="export_dir",
        )
        save_filename = st.text_input(
            "Filename (without .nc)",
            value="analyzed_dataset",
            key="export_filename",
        )

        # Offer the per-phase save whenever the master records an applied split —
        # not when pre-sliced session copies happen to exist. The slices are made
        # below, at save time, from the parameters on the master.
        _has_phase_datasets = is_split_applied(ds) and (
            "first_DD_day" in ds.coords or "split_minute" in ds.coords
        )
        if _has_phase_datasets:
            save_phase_datasets = st.checkbox(
                "Also save DD and LD phase datasets separately",
                # Off by default: the master carries both phases and every analysis page
                # derives the view it needs, so the split files are a convenience for
                # taking a phase elsewhere rather than something the app itself reads.
                # Writing three files when one was asked for is the surprising default.
                value=False,
                key="save_phase_datasets",
                persist_state="session",
                help="Saves each phase as its own NetCDF file (e.g. analyzed_dataset_DD.nc, analyzed_dataset_LD.nc) "
                "alongside the master dataset.",
            )
        else:
            save_phase_datasets = False

        # The large parts of the dataset — per-fly time series and spectra, wavelet
        # surfaces — are what figures are drawn from, not numbers anyone reports.
        # Listed with their size so leaving them out is an informed choice.
        _large = large_components.present(ds)
        if _large:
            save_large = st.checkbox(
                "Save large components",
                value=True,
                key="save_large_components",
                persist_state="session",
                help="Untick to leave these out of the file. Every period, call, table "
                "and per-fly result is kept either way; what goes is the material "
                "figures are drawn from, so the pages that draw it ask for a re-run.",
            )
            st.caption(
                f"About {large_components.describe_size(sum(n for _, n in _large))} "
                "before compression:"
            )
            st.markdown(
                "\n".join(
                    f"- **{comp.label}** ({large_components.describe_size(n)}): "
                    f"{comp.description} *Needed for:* {comp.needed_for}"
                    for comp, n in _large
                )
            )
        else:
            save_large = True

        def _for_file(dataset):
            """The dataset as it goes into the file: the large components left out
            when unticked, and the record of what is missing kept current."""
            if save_large:
                return large_components.keep_record(dataset)
            return large_components.drop(dataset)

        if st.button("Save NetCDF", key="save_nc"):
            if not save_dir:
                st.error("Please provide an output directory.")
            else:
                os.makedirs(save_dir, exist_ok=True)
                full_path = os.path.join(save_dir, f"{save_filename}.nc")
                with st.spinner(f"Saving to {full_path}..."):
                    try:
                        save_dataset_to_netcdf(
                            _for_file(ds), f"{save_filename}.nc", output_dir=save_dir
                        )
                        st.session_state.dataset_path = full_path
                        st.success(f"Saved master dataset to {full_path}")

                        if save_phase_datasets:
                            # Sliced here, from the master, using the split
                            # parameters it carries — rather than read from session
                            # caches that a reload or a group filter could have
                            # emptied while the master stayed split.
                            for _phase in ("DD", "LD"):
                                _phase_path = os.path.join(
                                    save_dir, f"{save_filename}_{_phase}.nc"
                                )
                                with st.spinner(f"Slicing {_phase} phase…"):
                                    _phase_ds = export_helpers.phase_slice(ds, _phase)
                                save_dataset_to_netcdf(
                                    _for_file(_phase_ds),
                                    f"{save_filename}_{_phase}.nc",
                                    output_dir=save_dir,
                                )
                                st.success(f"Saved {_phase} dataset to {_phase_path}")
                    except Exception as e:
                        st.error(f"Error saving: {e}")


if tab_settings.open:
    with tab_settings:
        # ============================================================
        # Export settings (docs/cli-config.md)
        # ============================================================
        st.subheader("Export settings (YAML)")
        st.caption(
            "A config file for the analyses this dataset records, with the settings "
            "they actually ran with. Run it with `clockwork run <file>` to repeat this "
            "analysis exactly, or point it at the next experiment's files. Only "
            "analyses that have run are included, and only settings that differ "
            "from the defaults are listed."
        )
        # Saved beside the metadata (the working folder), so the file's input
        # paths are short and the folder can be moved as a whole.
        _settings_dir = dam_utilities.resolve_export_dir(ds, st.session_state.get("working_dir"))
        _settings_name = f"clockwork_settings{dam_utilities.experiment_suffix(ds)}.yaml"
        try:
            _settings_text = settings_yaml(ds, relative_to=_settings_dir, filename=_settings_name)
        except Exception as e:
            st.error(f"These settings could not be read off the dataset: {e}")
            _settings_text = None
        if _settings_text:
            st.code(_settings_text, language="yaml")
            _c1, _c2 = st.columns(2)
            with _c1:
                if st.button("Save to working folder", key="save_settings_yaml"):
                    _path = os.path.join(_settings_dir, _settings_name)
                    try:
                        with open(_path, "w", encoding="utf-8", newline="\n") as fh:
                            fh.write(_settings_text)
                        st.success(f"Saved to `{_path}`")
                    except OSError as e:
                        st.error(f"Could not save: {e}")
            with _c2:
                # A download lands somewhere unknown, so its paths are absolute.
                st.download_button(
                    "Download",
                    settings_yaml(ds, filename=_settings_name),
                    _settings_name,
                    "text/yaml",
                    key="dl_settings_yaml",
                )


if tab_export.open:
    with tab_export:
        data_export_view.render(ds)
