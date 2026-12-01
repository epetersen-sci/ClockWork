"""Draw the README figures from the example data.

Run from the repository root, in the clockwork environment:

    python tools/make_readme_figures.py

It analyses ``example_data/`` with ``clockwork run`` (Lomb-Scargle and
autocorrelation for period, plus sleep), then draws three figures into
``docs/images/`` with the same plotting code the app uses. Re-run it after a
change to the analyses or the plots so the README keeps showing what the code
actually draws.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from clockwork.core import actograms as act
from clockwork.core import dam_utilities, plotting
from clockwork.core.load_and_save_datasets import load_dataset_from_netcdf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"

CONFIG = """\
clockwork_config: 1
experiment: readme
inputs:
  metadata: {root}/example_data/metadata.xlsx
  monitors: {root}/example_data
groups:
  by: [genotype]
curation: {{}}
split: {{}}
analyses:
  period:
    phase: DD
    methods:
      lomb_scargle:
      autocorrelation:
  sleep:
outputs:
  dir: results
  qc_report: false
"""

#: The two genotypes the actogram and the sleep profile compare.
PAIR = ["dsmcherry", "dsOpa1(67159)"]
LD_COLOUR, DD_COLOUR = "#e8a33d", "#3b4f7a"


def analyse(workdir: Path) -> Path:
    cfg = workdir / "readme.yaml"
    cfg.write_text(CONFIG.format(root=ROOT.as_posix()))
    exe = Path(sys.executable).parent / (
        "Scripts/clockwork.exe" if sys.platform == "win32" else "clockwork"
    )
    subprocess.run([str(exe), "run", str(cfg), "--force"], check=True)
    return workdir / "results" / "readme" / "readme.nc"


def save(fig, name, width, height):
    fig.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Arial", size=13, color="black"),
    )
    path = OUT / f"{name}.png"
    fig.write_image(str(path), width=width, height=height, scale=2)
    print("wrote", path.relative_to(ROOT))


def actogram_figure(ds):
    """Double-plotted group actograms, LD bins in orange, as on the Actograms page."""
    res = act.compute_group_actograms(ds, ["genotype"], bin_minutes=30)
    splits, _ = act.group_split_minutes(ds, ["genotype"])
    bins_per_day = res["_params"]["bins_per_day"]
    fig = make_subplots(
        rows=1,
        cols=len(PAIR),
        horizontal_spacing=0.08,
        subplot_titles=[f"{g}   (n={res[g]['n_flies']})" for g in PAIR],
    )
    for c, grp in enumerate(PAIR, start=1):
        matrix = res[grp]["matrix"]
        rows = act.actogram_rows(matrix, reps=2)
        vmin, shift = act.actogram_scale(matrix)
        n_days = matrix.shape[0]
        x = (np.arange(rows.shape[1]) + 0.5) * 0.5
        ld = act.ld_bin_mask(n_days, bins_per_day, 2, 30, splits.get(grp))
        for i in range(n_days):
            fig.add_trace(
                go.Bar(
                    x=x,
                    y=rows[i] - vmin,
                    base=-i * shift,
                    width=0.5,
                    marker=dict(
                        color=np.where(ld[i], LD_COLOUR, DD_COLOUR).tolist(), line=dict(width=0)
                    ),
                    showlegend=False,
                ),
                row=1,
                col=c,
            )
        fig.update_yaxes(
            tickvals=[-i * shift for i in range(n_days)],
            ticktext=[str(i + 1) for i in range(n_days)],
            title_text="day" if c == 1 else None,
            row=1,
            col=c,
        )
        fig.update_xaxes(
            range=[0, 48],
            tickvals=list(range(0, 49, 6)),
            ticktext=[str(h % 24) for h in range(0, 49, 6)],
            title_text="time of day (h)",
            row=1,
            col=c,
        )
    for name, colour in (("LD", LD_COLOUR), ("DD", DD_COLOUR)):
        fig.add_trace(
            go.Bar(x=[None], y=[None], name=name, marker=dict(color=colour)), row=1, col=1
        )
    fig.update_layout(
        bargap=0,
        barmode="overlay",
        margin=dict(t=50, b=50, l=50, r=20),
        legend=dict(orientation="h", x=1, xanchor="right", y=1.12),
    )
    return fig


def sleep_figure(ds):
    """Sleep across the LD day, mean ± SEM, as on the Activity & Sleep page."""
    ld, _ = dam_utilities.select_phase(ds, "LD")
    ld = ld.sel(id=ld["genotype"].isin(PAIR))
    zt = dam_utilities.get_zt_binned_dataframe(ld, "sleep", 30)
    labels = dict(zip(map(str, ld["id"].values), map(str, ld["genotype"].values)))
    agg = plotting.zt_profile_agg(zt, "sleep", labels, 30)
    fig = plotting.profile_lines(
        agg,
        "sleep",
        "Sleep across the day (LD)",
        phase_label="LD",
        bin_size_minutes=30,
        order=PAIR,
        show_n=True,
    )
    fig.update_layout(margin=dict(t=60, b=50, l=60, r=20))
    return fig


def periodogram_figure(ds):
    """Group-averaged Lomb-Scargle periodograms in DD, as on the Periodograms tab."""
    x = np.asarray(ds["ls_periodogram_periods"].values, dtype=float)
    mat = np.asarray(
        ds["ls_periodogram"].transpose("id", "ls_periodogram_periods").values, dtype=float
    )
    with np.errstate(invalid="ignore"):
        peaks = np.nanmax(mat, axis=1, keepdims=True)
    mat = mat / np.where(np.isfinite(peaks) & (peaks != 0), peaks, np.nan)
    ids = [str(i) for i in ds["id"].values]
    groups = [str(g) for g in ds["genotype"].values]
    order = list(
        dict.fromkeys(g for _, g in sorted(zip(ds["Monitor"].values, groups)))
    )  # monitor order
    per_group = plotting.curves_by_label(ids, mat, dict(zip(ids, groups)), order=order)
    fig = plotting.group_spectrum_plot(
        per_group,
        x,
        xlabel="Period (hours)",
        ylabel="Normalised LS power",
        title="Lomb-Scargle periodogram (DD), group averages",
        x_log=True,
        ref_period=24.0,
        group_order=order,
    )
    fig.update_layout(margin=dict(t=60, b=50, l=60, r=20))
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        ds = load_dataset_from_netcdf(str(analyse(Path(tmp))))
        ds.load()
        ds.close()  # Windows will not delete the temp folder while the .nc is open
        save(actogram_figure(ds), "actograms", 1000, 520)
        save(sleep_figure(ds), "sleep_profile", 900, 450)
        save(periodogram_figure(ds), "ls_periodogram", 900, 480)


if __name__ == "__main__":
    main()
