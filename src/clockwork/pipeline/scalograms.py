"""CWT group-averaged scalograms: one PNG + CSV per group, written to disk.

A CWT run can average each group's scalogram (period x time x power), optionally
over only the flies autocorrelation calls rhythmic. ``periodograms.wavelet_analysis``
returns the arrays; this writes them, so the analysis never decides where files
go. The Period page's Scalograms tab (into ``Averaged Scalograms/`` in the
working folder) and ``clockwork run`` (into ``scalograms/`` in the run's output
folder) both call it.

The Scalograms tab computes its averages after the run, with
:func:`compute_group_average_scalograms`, so the flies averaged can follow a
rhythmic call made after the CWT ran.
"""

from __future__ import annotations

import datetime
import json
import os
import re

#: The rhythmic calls a scalogram average can be restricted to, in the order
#: offered: ``{flag coord: label}``.
RHYTHMIC_FLAGS = {
    "ac_rhythmic": "Autocorrelation-rhythmic",
    "cwt_rhythmic": "CWT-rhythmic",
    "ls_rhythmic": "Lomb-Scargle-rhythmic",
}


def compute_group_average_scalograms(master, *, groups=None, flag=None, progress=None):
    """Group-averaged CWT scalograms for a dataset the CWT has already run on.

    The transform is recomputed for the chosen flies only, with the settings the
    CWT run recorded on ``master`` (phase, period range, wavelet resolution,
    reduction, preprocessing, gap bridging), so it is the same calculation as
    the run's own averages. ``master`` is not changed.

    Parameters
    ----------
    groups : iterable of str, optional
        ``group`` labels to average; every group when None.
    flag : str, optional
        A boolean per-fly coord from :data:`RHYTHMIC_FLAGS`; only flies where it
        is True are averaged. None averages every fly.
    progress : callable, optional
        ``progress(done, total)``.

    Returns
    -------
    (list of dict, dict)
        The averages as :func:`periodograms.wavelet_analysis` returns them, and
        ``{group: (n flies averaged, n flies in the group)}``.

    Raises
    ------
    ValueError
        When the CWT has not run on ``master``, ``flag`` is not on it, or no fly
        is left to average.
    """
    import numpy as np

    from clockwork.pipeline import period as _period

    config = _period.PeriodConfig.from_attrs(master.attrs, master.coords)
    if config is None or config.methods.cwt is None:
        raise ValueError("The CWT has not been run on this dataset. Run it on the Analysis tab first.")
    if flag is not None and flag not in master.coords:
        raise ValueError(f"No '{flag}' call on this dataset. Classify it on the Rhythmicity cutoff tab.")

    labels = np.asarray(master["group"].values).astype(str)
    keep = np.ones(labels.size, dtype=bool)
    if groups is not None:
        keep &= np.isin(labels, [str(g) for g in groups])
    in_group = {str(g): int(np.sum(keep & (labels == g))) for g in np.unique(labels[keep])}
    if flag is not None:
        keep &= np.asarray(master[flag].values, dtype=bool)
    if not keep.any():
        raise ValueError("No fly is left to average with these groups and this rhythmic call.")

    cwt = config.methods.cwt.model_copy(update={"group_scalograms": True, "scalogram_flies": "all"})
    config = config.model_copy(update={"methods": config.methods.model_copy(update={"cwt": cwt})})
    _, averages = _period.run_period_method(
        master.isel(id=np.flatnonzero(keep)), config, "cwt", progress
    )
    counts = {
        a["group"]: (int(a["n_flies"]), in_group.get(a["group"], int(a["n_flies"])))
        for a in averages
    }
    return averages, counts


def save_group_average_scalograms(group_averages, out_dir, ds=None, *, timestamp=True):
    """Write one PNG + CSV per group-averaged scalogram, and return the manifest.

    ``ds``, if given, gets the manifest stamped onto its attrs, so the record of
    where the files went travels with the dataset.

    ``timestamp`` adds the time to each file name, so re-running on the Period
    page never overwrites an earlier average. A CLI run has a folder of its own,
    and plain names are easier to find there.
    """
    import pandas as pd

    from clockwork.core import plotting

    os.makedirs(out_dir, exist_ok=True)
    suffix = "_" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S") if timestamp else ""
    saved = []
    for avg in group_averages:
        # Group labels come from user metadata and end up in filenames.
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(avg["group"])).strip("_") or "group"
        stem = f"averaged_scalogram_{safe}_{avg['phase_label']}{suffix}"
        png_path = os.path.join(out_dir, stem + ".png")
        csv_path = os.path.join(out_dir, stem + ".csv")

        plotting.save_group_average_scalogram_png(
            avg["mean_power"],
            avg["period_axis"],
            avg["time_h"],
            group_label=str(avg["group"]),
            n_flies=avg["n_flies"],
            out_png_path=png_path,
            period_range=avg["period_range"],
            phase_label=avg["phase_label"],
        )
        # CSV: rows are periods (h), columns are time (h).
        frame = pd.DataFrame(avg["mean_power"], index=avg["period_axis"], columns=avg["time_h"])
        frame.index.name = "period_h"
        frame.columns.name = "time_h"
        frame.to_csv(csv_path)

        saved.append(
            {
                "group": str(avg["group"]),
                "n": avg["n_flies"],
                "png": png_path,
                "csv": csv_path,
                "phase": avg["phase_label"],
            }
        )

    if saved and ds is not None:
        ds.attrs["cwt_group_average_paths"] = json.dumps(saved)
        ds.attrs["cwt_group_average_dir"] = out_dir
    return saved


# ---------------------------------------------------------------------------
# Kept on the dataset (a large component)
# ---------------------------------------------------------------------------
#
# The PNG + CSV files are for looking at; the arrays are kept on the dataset too,
# so a saved .nc carries the averages it was shown and the Excel export can read
# them. Each group keeps its latest average; computing a group again replaces it.

SCALOGRAM_PREFIX = "cwt_scalogram_"
SCALOGRAM_INDEX = SCALOGRAM_PREFIX + "index"


def _averaged_ids(master, group, flag):
    import numpy as np

    labels = np.asarray(master["group"].values).astype(str)
    keep = labels == str(group)
    if flag is not None and flag in master.coords:
        keep &= np.asarray(master[flag].values, dtype=bool)
    return [str(i) for i in np.asarray(master["id"].values)[keep]]


def add_group_average_scalograms(master, group_averages, *, flag=None):
    """``master`` with each group's averaged scalogram stored on it.

    ``group_averages`` is what :func:`compute_group_average_scalograms` (or the
    CWT run) returned; ``flag`` the rhythmic call that chose the flies, None for
    all of them. A group computed before is replaced; other groups are kept.
    """
    import pandas as pd
    import xarray as xr

    from clockwork.core import result_tables as rt

    index = rt.get_table(master, SCALOGRAM_INDEX)
    rows = [] if index is None else index.to_dict("records")
    out = master
    for avg in group_averages:
        group = str(avg["group"])
        old = next((r for r in rows if r["group"] == group), None)
        if old is not None:
            name = old["name"]
            rows.remove(old)
        else:
            taken = {r["name"] for r in rows}
            name = next(
                f"{SCALOGRAM_PREFIX}g{i}" for i in range(len(taken) + 1)
                if f"{SCALOGRAM_PREFIX}g{i}" not in taken
            )
        sub = xr.Dataset(
            {"mean_power": (("period", "time"), avg["mean_power"])},
            coords={"period_h": ("period", avg["period_axis"]), "time_h": ("time", avg["time_h"])},
        )
        out = rt.put_dataset(out, name, sub, description=f"Group-averaged CWT scalogram: {group}")
        rows.append(
            {
                "group": group,
                "n_flies": int(avg["n_flies"]),
                "flies_offered": _averaged_ids(master, group, flag),
                "flag": "" if flag is None else str(flag),
                "phase_label": str(avg["phase_label"]),
                "min_period_hours": float(avg["period_range"][0]),
                "max_period_hours": float(avg["period_range"][1]),
                "name": name,
            }
        )
    table = pd.DataFrame(rows)
    for col in ("group", "flies_offered", "flag", "phase_label", "name"):
        table[col] = table[col].astype(object)
    return rt.put_table(out, SCALOGRAM_INDEX, table, description="The stored group-averaged scalograms")


def stored_group_average_scalograms(ds):
    """The stored averages, in the shape :func:`compute_group_average_scalograms`
    returns them plus ``flag`` and ``flies_offered``; an empty list when none."""
    from clockwork.core import result_tables as rt

    index = rt.get_table(ds, SCALOGRAM_INDEX)
    if index is None:
        return []
    out = []
    for row in index.to_dict("records"):
        sub = rt.get_dataset(ds, row["name"])
        if sub is None:
            continue
        out.append(
            {
                "group": row["group"],
                "n_flies": int(row["n_flies"]),
                "mean_power": sub["mean_power"].values,
                "period_axis": sub["period_h"].values,
                "time_h": sub["time_h"].values,
                "period_range": (float(row["min_period_hours"]), float(row["max_period_hours"])),
                "phase_label": row["phase_label"],
                "flag": row["flag"] or None,
                "flies_offered": list(row["flies_offered"]),
            }
        )
    return out
