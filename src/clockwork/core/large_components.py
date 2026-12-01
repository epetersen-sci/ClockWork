"""The large parts of a dataset, which Save & export can leave out of the file.

Every analysis keeps its result on the dataset (ARCHITECTURE rule 5). Most of it
is small: a period per fly, a sleep mask, a table. A few results are big — a
value per fly per time point of the CWT, a spectrum per fly, a wavelet surface per
group — and are what figures are drawn from rather than numbers anybody reports.
Those are listed here, so the save can offer to leave them out and the pages can
say why one is missing.

A file saved without them records which in the ``large_components_omitted`` attr.
Everything else in it is complete: the periods, calls and tables computed from
these components are kept.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import xarray as xr

#: On a dataset saved without some large components: the keys left out (JSON).
OMITTED_ATTR = "large_components_omitted"


@dataclass(frozen=True)
class LargeComponent:
    key: str
    label: str
    description: str
    #: What a page cannot show without it.
    needed_for: str
    #: Data variables that belong to it, by name.
    variables: tuple[str, ...] = ()
    #: ...or every variable, table and stored dataset under these prefixes.
    prefixes: tuple[str, ...] = ()
    #: Axis coordinates only these variables use.
    axes: tuple[str, ...] = ()


COMPONENTS = (
    LargeComponent(
        key="cwt_ridges",
        label="CWT ridges",
        description="Each fly's dominant period and its power at every time point of the CWT.",
        needed_for="Nothing drawn on the pages; it is the CWT period of each fly over time.",
        variables=("cwt_ridge_periods", "cwt_ridge_powers"),
        axes=("cwt_time",),
    ),
    LargeComponent(
        key="spectra",
        label="Periodograms and correlograms",
        description="Each fly's Lomb-Scargle, MESA and CWT power spectrum and autocorrelation curve.",
        needed_for="The Periodograms tab and the spectrum exports.",
        variables=(
            "ls_periodogram",
            "mesa_periodogram",
            "mesa_display_periodogram",
            "cwt_powerseries",
            "ac_correlogram",
        ),
        axes=("ls_periodogram_periods", "mesa_periodogram_periods", "cwt_periodogram_periods", "ac_lag"),
    ),
    LargeComponent(
        key="cwt_group_scalograms",
        label="Group-averaged CWT scalograms",
        description="Each group's averaged period-by-time power, from the Scalograms tab.",
        needed_for="Showing the averages again without recomputing them.",
        prefixes=("cwt_scalogram_",),
    ),
    LargeComponent(
        key="sleep_wavelets",
        label="Sleep-state wavelet runs",
        description="Each group's sleep-state scalograms, spectra and ultradian amplitude series.",
        needed_for="The Sleep states Scalograms and Ultradian tabs without re-running "
        "(the per-fly ultradian results are kept either way).",
        prefixes=("sleep_wavelet_",),
    ),
    LargeComponent(
        key="hmm_confidence",
        label="HMM state confidence",
        description="The decoder's confidence in each fly's state at every minute.",
        needed_for="Nothing drawn on the pages; the states themselves are kept.",
        variables=("hmm_confidence",),
    ),
)
BY_KEY = {c.key: c for c in COMPONENTS}


def _names(ds: xr.Dataset, comp: LargeComponent) -> list[str]:
    names = [v for v in comp.variables if v in ds.variables]
    if comp.prefixes:
        names += [str(v) for v in ds.variables if str(v).startswith(comp.prefixes)]
    return names


def present(ds: xr.Dataset) -> list[tuple[LargeComponent, int]]:
    """The large components ``ds`` holds, each with its size in memory (bytes)."""
    out = []
    for comp in COMPONENTS:
        names = _names(ds, comp)
        if names:
            out.append((comp, int(sum(ds[n].nbytes for n in names))))
    return out


def omitted(ds: xr.Dataset) -> list[str]:
    """The keys of the components left out when ``ds`` was saved."""
    try:
        return list(json.loads(ds.attrs.get(OMITTED_ATTR) or "[]"))
    except ValueError:
        return []


def was_omitted(ds: xr.Dataset, key: str) -> bool:
    """True when ``ds`` lacks ``key`` because a save left it out (not because the
    analysis never ran)."""
    return key in omitted(ds) and not _names(ds, BY_KEY[key])


def drop(ds: xr.Dataset, keys=None) -> xr.Dataset:
    """``ds`` without the large components ``keys`` (all of them by default).

    The result records what is missing in :data:`OMITTED_ATTR`: what was dropped
    now plus anything an earlier save left out that is still absent, so saving a
    reloaded file again does not forget it.
    """
    from clockwork.core.dam_utilities import drop_outputs_with_prefix

    keys = [c.key for c in COMPONENTS] if keys is None else list(keys)
    out = ds
    dropped = []
    for key in keys:
        comp = BY_KEY[key]
        names = [v for v in comp.variables if v in out.variables]
        if not names and not (comp.prefixes and _names(out, comp)):
            continue
        if names:
            out = out.drop_vars(names)
        if comp.prefixes:
            out = drop_outputs_with_prefix(out, comp.prefixes)
        used = {d for v in out.data_vars for d in out[v].dims}
        axes = [a for a in comp.axes if a in out.variables and a not in used]
        if axes:
            out = out.drop_vars(axes)
        dropped.append(key)
    return _record(out, dropped)


def keep_record(ds: xr.Dataset) -> xr.Dataset:
    """``ds`` for a save that keeps every large component: only the earlier
    omissions that are still absent stay recorded."""
    return _record(ds, [])


def _record(ds: xr.Dataset, dropped) -> xr.Dataset:
    still_missing = [k for k in omitted(ds) if k in BY_KEY and not _names(ds, BY_KEY[k])]
    keys = sorted(set(still_missing) | set(dropped), key=list(BY_KEY).index)
    out = ds.copy()
    if keys:
        out.attrs[OMITTED_ATTR] = json.dumps(keys)
    else:
        out.attrs.pop(OMITTED_ATTR, None)
    return out


def describe_size(n_bytes: int) -> str:
    if n_bytes >= 1e9:
        return f"{n_bytes / 1e9:.1f} GB"
    if n_bytes >= 1e6:
        return f"{n_bytes / 1e6:.1f} MB"
    return f"{max(n_bytes, 0) / 1e3:.0f} kB"
