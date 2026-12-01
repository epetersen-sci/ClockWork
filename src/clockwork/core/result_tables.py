"""Tables kept ON the dataset, so a result that is naturally a table survives a save.

Most analyses write arrays on the dataset's own axes (``id``, ``time``, a period
axis). Some results are tables whose rows are not flies or minutes — a phase
difference per group per day, a list of daily markers — and until now those lived
only in ``st.session_state``, so they were gone after a ``.nc`` reload
(ARCHITECTURE rule 5).

:func:`put_table` stores a DataFrame as one variable per column along a row
dimension of its own, and :func:`get_table` gives back the same DataFrame — same
columns, order, dtypes and missing values — including after a NetCDF round trip:

- ``<name>_row``           the row dimension
- ``<name>__<i>``          column ``i`` (its real name is the variable's ``column`` attr)
- attr ``<name>__table``   JSON: column names, how each is stored, the row count

``name`` must start with the owning analysis's prefix (rule 6), so curation's
:func:`dam_utilities.drop_analysis_outputs` drops the table with the rest of the
analysis's results. A column holding ``None`` beside strings is stored as text with
the missing cells recorded, and a column of lists or dicts as JSON text, because
NetCDF has no object type.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xarray as xr

_TABLE_ATTR = "__table"


def jsonable(value):
    """``value`` with numpy scalars and arrays turned into plain Python, for json."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [jsonable(v) for v in value.tolist()]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, np.str_):
        return str(value)
    return value


def dumps(value) -> str:
    """JSON text for an attr: a dict of parameters, a group-to-control map."""
    return json.dumps(jsonable(value), sort_keys=False)


def loads(text):
    return json.loads(text) if isinstance(text, str) and text else None


def _row_dim(name):
    return f"{name}_row"


def _var(name, i):
    return f"{name}__{i}"


def _is_missing(v):
    return v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA


def _encode(series: pd.Series):
    """``(values, kind, missing)`` for one column. ``kind`` says how to decode it."""
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return series.to_numpy(dtype=bool), "bool", None
    if pd.api.types.is_integer_dtype(dtype):
        return series.to_numpy(dtype=np.int64), "int", None
    if pd.api.types.is_float_dtype(dtype):
        return series.to_numpy(dtype=float), "float", None
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return series.to_numpy(dtype="datetime64[ns]"), "datetime", None
    values = list(series.to_numpy(dtype=object))
    if any(isinstance(v, (list, tuple, dict, np.ndarray)) for v in values):
        return np.array([json.dumps(jsonable(v)) for v in values], dtype=str), "json", None
    missing = [i for i, v in enumerate(values) if _is_missing(v)]
    present = [v for v in values if not _is_missing(v)]
    if present and all(isinstance(v, (bool, np.bool_)) for v in present) and not missing:
        return np.array(values, dtype=bool), "bool", None
    if present and all(
        isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
        for v in present
    ):
        # Numbers with gaps: an object column pandas did not narrow.
        return np.array([np.nan if _is_missing(v) else float(v) for v in values]), "float", None
    text = np.array(["" if _is_missing(v) else str(v) for v in values], dtype=str)
    # pandas' own string dtype keeps its missing values as NaN; anything else that
    # held None gets None back.
    kind = "str" if isinstance(dtype, pd.StringDtype) else "object_str"
    return text, kind, missing


def _decode(values: np.ndarray, kind: str, missing, dtype_name: str):
    if kind == "bool":
        return pd.Series(values.astype(bool))
    if kind == "int":
        return pd.Series(values.astype(np.int64))
    if kind == "float":
        return pd.Series(values.astype(float))
    if kind == "datetime":
        return pd.Series(pd.to_datetime(values))
    if kind == "json":
        return pd.Series([json.loads(str(v)) for v in values], dtype=object)
    cells = [str(v) for v in values]
    if kind == "str":
        out = pd.Series(cells, dtype=dtype_name)
        if missing:
            out.iloc[list(missing)] = pd.NA
        return out
    for i in missing or ():
        cells[i] = None
    return pd.Series(cells, dtype=object)


def drop_table(ds: xr.Dataset, name: str) -> xr.Dataset:
    """``ds`` without the table ``name`` (a no-op when it has none)."""
    meta = ds.attrs.get(name + _TABLE_ATTR)
    names = [v for v in ds.variables if str(v).startswith(f"{name}__")]
    if _row_dim(name) in ds.variables:
        names.append(_row_dim(name))
    out = ds.drop_vars(names) if names else ds
    if meta is not None or _row_dim(name) in ds.dims:
        out = out.copy()
        out.attrs = {k: v for k, v in out.attrs.items() if k != name + _TABLE_ATTR}
    return out


def put_table(ds: xr.Dataset, name: str, df: pd.DataFrame | None, *, description: str = "") -> xr.Dataset:
    """``ds`` with ``df`` stored as the table ``name``, replacing any earlier one.

    ``None`` stores nothing (and drops the earlier table), so "this run produced no
    such table" and "an empty table" stay different answers.
    """
    out = drop_table(ds, name)
    if df is None:
        return out
    df = df.reset_index(drop=True)
    columns, kinds, missing, dtypes = [], [], [], []
    new_vars = {}
    for i, col in enumerate(df.columns):
        values, kind, miss = _encode(df[col])
        columns.append(str(col) if not isinstance(col, str) else col)
        kinds.append(kind)
        missing.append(miss)
        dtypes.append(str(df[col].dtype))
        if len(df):
            new_vars[_var(name, i)] = xr.Variable(
                _row_dim(name), values, attrs={"column": str(col)}
            )
    out = out.copy()
    if new_vars:
        out = out.assign(new_vars)
    out.attrs[name + _TABLE_ATTR] = json.dumps(
        {
            "columns": columns,
            "kinds": kinds,
            "missing": missing,
            "dtypes": dtypes,
            "n_rows": int(len(df)),
            "description": description,
        }
    )
    return out


def get_table(ds: xr.Dataset, name: str) -> pd.DataFrame | None:
    """The table ``name`` as it was stored, or None when ``ds`` holds none."""
    meta = loads(ds.attrs.get(name + _TABLE_ATTR))
    if meta is None:
        return None
    cols = {}
    for i, (col, kind, miss, dtype_name) in enumerate(
        zip(meta["columns"], meta["kinds"], meta["missing"], meta["dtypes"])
    ):
        if meta["n_rows"]:
            cols[col] = _decode(np.asarray(ds[_var(name, i)].values), kind, miss, dtype_name)
        else:
            cols[col] = pd.Series([], dtype=dtype_name if kind != "object_str" else object)
    return pd.DataFrame(cols, columns=meta["columns"])


def table_names(ds: xr.Dataset, prefix: str = "") -> list[str]:
    """The tables stored on ``ds`` whose name starts with ``prefix``."""
    return [
        str(k)[: -len(_TABLE_ATTR)]
        for k in ds.attrs
        if str(k).endswith(_TABLE_ATTR) and str(k).startswith(prefix)
    ]


# ---------------------------------------------------------------------------
# Whole result datasets
# ---------------------------------------------------------------------------
#
# Some results are a small dataset of their own, on axes the master does not have:
# a wavelet run's averaged surfaces (period x time bin), or a group's averaged
# scalogram. put_dataset stores one under a name, every variable and dimension
# renamed ``<name>__<original>`` so two runs never share an axis, and get_dataset
# gives it back under its own names. An ``id`` axis is renamed too: such a result
# covers some of the flies, and sharing the master's ``id`` would reindex one onto
# the other.

_DATASET_ATTR = "__dataset"
#: Where a stored variable's "units" attr is kept (see put_dataset).
_UNITS_KEPT = "stored_units"


def _sub(name, item):
    return f"{name}__{item}"


def drop_dataset(ds: xr.Dataset, name: str) -> xr.Dataset:
    """``ds`` without the stored dataset ``name`` (a no-op when it has none)."""
    meta = loads(ds.attrs.get(name + _DATASET_ATTR))
    if meta is None:
        return ds
    names = [_sub(name, v) for v in meta["variables"] if _sub(name, v) in ds.variables]
    out = ds.drop_vars(names).copy()
    out.attrs = {k: v for k, v in out.attrs.items() if k != name + _DATASET_ATTR}
    return out


def put_dataset(ds: xr.Dataset, name: str, sub: xr.Dataset, *, description: str = "") -> xr.Dataset:
    """``ds`` with ``sub`` stored as the dataset ``name``, replacing any earlier one."""
    out = drop_dataset(ds, name)
    renamed = sub.rename(
        {**{d: _sub(name, d) for d in sub.dims}, **{v: _sub(name, v) for v in sub.variables if v not in sub.dims}}
    )
    renamed.attrs = {}
    # A variable's "units" is CF metadata that NetCDF readers act on: older xarray
    # (2025.8) decodes "hours" as a time duration, so a period axis came back as
    # timedelta64. Kept under a name no reader interprets, restored on read.
    for var in renamed.variables.values():
        if "units" in var.attrs:
            var.attrs[_UNITS_KEPT] = var.attrs.pop("units")
    out = xr.merge([out, renamed], compat="no_conflicts", join="exact", combine_attrs="override")
    out.attrs[name + _DATASET_ATTR] = json.dumps(
        {
            "variables": [str(v) for v in sub.variables],
            "coords": [str(c) for c in sub.coords],
            "attrs": jsonable(dict(sub.attrs)),
            "description": description,
        }
    )
    return out


def get_dataset(ds: xr.Dataset, name: str) -> xr.Dataset | None:
    """The dataset stored as ``name``, under its own names, or None."""
    meta = loads(ds.attrs.get(name + _DATASET_ATTR))
    if meta is None:
        return None
    prefix = _sub(name, "")
    stored = [_sub(name, v) for v in meta["variables"]]
    part = ds[[v for v in stored if v in ds.data_vars]]
    extra = [c for c in stored if c in ds.coords and c not in part.variables]
    if extra:
        part = part.assign_coords({c: ds[c] for c in extra})
    # Only the stored dataset's own variables: drop the master's coords it picked up.
    part = part.drop_vars([v for v in part.variables if not str(v).startswith(prefix)])
    out = part.rename(
        {
            **{d: str(d)[len(prefix):] for d in part.dims},
            **{v: str(v)[len(prefix):] for v in part.variables},
        }
    )
    out = out.set_coords([c for c in meta["coords"] if c in out.variables])
    for var in out.variables.values():
        if _UNITS_KEPT in var.attrs:
            var.attrs["units"] = var.attrs.pop(_UNITS_KEPT)
    out.attrs = dict(meta["attrs"])
    return out


def dataset_names(ds: xr.Dataset, prefix: str = "") -> list[str]:
    """The datasets stored on ``ds`` whose name starts with ``prefix``."""
    return [
        str(k)[: -len(_DATASET_ATTR)]
        for k in ds.attrs
        if str(k).endswith(_DATASET_ATTR) and str(k).startswith(prefix)
    ]
