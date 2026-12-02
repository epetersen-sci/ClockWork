# ClockWork

ClockWork analyses *Drosophila* activity recordings from Trikinetics DAM
monitors. It reads the files the monitors write, removes flies that died during
the experiment, and produces actograms, sleep measurements, and circadian period
and rhythmicity. It also covers less routine analyses: sleep states, phase
shifts after a light pulse, and sleep deprivation.

ClockWork was written for the people who run the experiments. It is used
through an app in a web browser, and no programming is needed.

![Double-plotted actograms of a control and an Opa1 knockdown line from the example data. LD days are orange and DD days are blue.](https://raw.githubusercontent.com/epetersen-sci/ClockWork/main/docs/images/actograms.png)

## Contents

1. [Installation](#installation)
2. [Required files for analysis](#required-files-for-analysis)
3. [Starting the app](#starting-the-app)
4. [Example analysis](#example-analysis)
5. [Saving sessions and exporting data](#saving-sessions-and-exporting-data)
6. [Help and citation](#help-and-citation)

---

## Installation

A Python environment manager, [Anaconda](https://www.anaconda.com/docs/getting-started/anaconda/install)
or [Miniforge](https://github.com/conda-forge/miniforge#install), is suggested
to help with the installation of ClockWork. Installation instructions can be
found on their respective websites. If one of them is already installed, it can
be used as it is.

Open a prompt: **Anaconda Prompt** or **Miniforge Prompt** from the Start menu
on Windows, or **Terminal** on macOS and Linux. Type each line below and press
Enter.

Make a separate environment for ClockWork, and type `y` when asked to proceed:

```
conda create -n clockwork python=3.11
```

Switch to the new environment:

```
conda activate clockwork
```

Install ClockWork:

```
pip install https://github.com/epetersen-sci/ClockWork/archive/refs/heads/main.zip
```

Check the installation:

```
clockwork --version
```

This should print `clockwork 0.1.0` or a later version.

`conda activate clockwork` has to be run in every new prompt before ClockWork
can be used. An error such as "clockwork is not recognized" or "command not
found" almost always means this step was missed.

Saving figures as PNG files requires Chrome. If Chrome is not installed, run
`plotly_get_chrome` once, after `conda activate clockwork`.

### Updating ClockWork

Switch to the ClockWork environment:

```
conda activate clockwork
```

Remove the installed version:

```
pip uninstall -y clockwork-sci
```

Install the latest version:

```
pip install https://github.com/epetersen-sci/ClockWork/archive/refs/heads/main.zip
```

Data, metadata files and saved `.nc` files are not affected by an update.

---

## Required files for analysis

An analysis needs two kinds of file: the DAM monitor files, and a metadata file
that describes the experiment. Most problems at import come from the metadata
file, so it is worth setting up carefully.

### DAM monitor files

These are the `Monitor17.txt`-style files written by the DAMSystem software, one
per monitor. Put all the files for an experiment in one folder. ClockWork works
on 1-minute readings, which is the usual DAMSystem setting.

The files do not need to be trimmed to the days of the experiment. ClockWork
reads only the window given in the metadata file and ignores the rest, so the
files can be used exactly as the monitors wrote them.

### Metadata file

The metadata file is a spreadsheet, either Excel (`.xlsx`) or `.csv`. It tells
ClockWork which monitors to read, when the experiment started and stopped, when
constant darkness began, and which flies belong to which group. In the simplest
case, each row is one monitor.

The easiest way to make one is to copy an example and change it. This is the
metadata file for the example data,
[`example_data/metadata.xlsx`](https://github.com/epetersen-sci/ClockWork/blob/main/example_data/metadata.xlsx):

| Monitor | start_datetime | stop_datetime | first_DD_day | genotype | temperature |
|---|---|---|---|---|---|
| 17 | 1/15/2025 9:00 | 1/27/2025 9:00 | 1/18/2025 9:00 | dsmcherry | 25C |
| 18 | 1/15/2025 9:00 | 1/27/2025 9:00 | 1/18/2025 9:00 | dsmcherry+Ldhmut | 25C |
| 19 | 1/15/2025 9:00 | 1/27/2025 9:00 | 1/18/2025 9:00 | dsOpa1(67159) | 25C |
| 20 | 1/15/2025 9:00 | 1/27/2025 9:00 | 1/18/2025 9:00 | dsOpa1(67159)+Ldhmut | 25C |
| 21 | 1/15/2025 9:00 | 1/27/2025 9:00 | 1/18/2025 9:00 | dsOpa1(32358) | 25C |
| 22 | 1/15/2025 9:00 | 1/27/2025 9:00 | 1/18/2025 9:00 | dsOpa1(32358)+Ldhmut | 25C |

The columns are:

- **`Monitor`**: the monitor number. `17` means the file `Monitor17.txt`.
- **`start_datetime`**: when the analysis starts. This must be a lights-on
  time, because ClockWork uses it as ZT 0 and lines up every time-of-day plot
  from it. In the example the lights came on at 9 AM, so the analysis starts at
  9:00 on January 15.
- **`stop_datetime`**: when the analysis ends. It must be before the last
  reading in the monitor file.
- **`first_DD_day`**: the start of the first full day of constant darkness,
  written as the time the lights *would* have come on that morning (not the
  time they went off the night before). In the example the flies had light:dark
  cycles on the 15th, 16th and 17th, the lights went off at 9 PM on the 17th and
  stayed off, so `first_DD_day` is 9:00 on January 18.
- **`genotype`**: the genotype of the flies in that monitor.

`Monitor`, `start_datetime`, `stop_datetime` and `genotype` are required.
`first_DD_day` is needed for anything that separates the light:dark (LD) days
from the constant-darkness (DD) days, which is most analyses.

Any other column, such as `temperature` above, can be used to group flies.
Common additions are `sex`, `food`, `incubator` and `replicate`, but any name
works.

Things to check:

- Column names must be spelled exactly as shown. `Monitor` has a capital M and
  `first_DD_day` has a capital DD; the rest are lowercase.
- Dates are read month first, so `3/4/2025` is March 4. Writing
  `2025-01-15 09:00` avoids any confusion.
- If `stop_datetime` is after the end of a monitor file, that monitor is left
  out without an error. Check the number of flies after import, and if it is
  lower than expected, check the stop dates first.
- Do not add a column called `id`. ClockWork makes one for each fly.

### Using region_id to subset a monitor

A `region_id` column selects which tubes in a monitor a row describes. This is
how one monitor is split between groups, for example males and females, two
genotypes, or two treatments.

In this example, monitor 5 has `w1118` males in tubes 1 to 16 and `w1118`
females in tubes 17 to 32, and monitor 6 holds only `per01` males:

| Monitor | region_id | start_datetime | stop_datetime | first_DD_day | genotype | sex |
|---|---|---|---|---|---|---|
| 5 | 1..16 | 3/2/2025 8:00 | 3/14/2025 8:00 | 3/5/2025 8:00 | w1118 | M |
| 5 | 17..32 | 3/2/2025 8:00 | 3/14/2025 8:00 | 3/5/2025 8:00 | w1118 | F |
| 6 |  | 3/2/2025 8:00 | 3/14/2025 8:00 | 3/5/2025 8:00 | per01 | M |

A blank `region_id` means all 32 tubes, so monitor 6 needs only one row.

Write tube ranges with two dots, as in `1..16`. Excel turns `1-16` into the date
16 January. A single tube (`5`) or a list (`1,3,5`) also works, and tubes that
are not listed are left out, so `1..30` skips two empty tubes.

At import, select both `genotype` and `sex` under **Group-defining metadata
columns** (see [Importing data](#1-importing-data)). This makes three groups,
`w1118-M`, `w1118-F` and `per01-M`, which are compared separately on every
page.

### Metadata for light-pulse experiments

For phase-shift experiments, the metadata file also records when each group
received a light pulse and how long it lasted. An example is in
[`example_data/metadata_light_pulse.xlsx`](https://github.com/epetersen-sci/ClockWork/blob/main/example_data/metadata_light_pulse.xlsx).
Unpulsed controls have a blank `pulse_datetime` and a `pulse_duration` of 0.

---

## Starting the app

Switch to the ClockWork environment:

```
conda activate clockwork
```

Start the app:

```
clockwork gui
```

The app opens in a web browser at <http://localhost:8501>. The prompt window
must stay open while the app is in use; closing it stops the app.

The pages are listed in the sidebar in four sections. **Data** reads in the
experiment and always comes first. **Circadian analysis** and **Activity &
Sleep** are independent of each other, so only the ones needed have to be run.
**Export** saves the results.

---

## Example analysis

The [`example_data`](https://github.com/epetersen-sci/ClockWork/tree/main/example_data) folder holds a complete experiment: six
monitors, 192 flies, one genotype per monitor, recorded for 3 days in LD and
then 9 days in DD. The recordings are from Richhariya et al. (2025) and are
included with the authors' permission;
[`example_data/README.md`](https://github.com/epetersen-sci/ClockWork/blob/main/example_data/README.md) describes the genotypes.

To download it, click the green **Code** button at the top of this page, choose
**Download ZIP**, and unzip the file. The data is in
`ClockWork-main/example_data`.

The steps below import the experiment, remove dead flies, and then produce
actograms, sleep profiles and circadian periods.

### 1. Importing data

Go to **Data → Import**. On the **Path A: Fresh Start** tab, browse to
`example_data/metadata.xlsx` for the metadata file and to the `example_data`
folder for the data directory. Click **Load & Validate Data**.

ClockWork checks the metadata against the monitor files and reports the number
of flies found, 192 for the example data. With new data, compare this number
with the number of flies loaded into the monitors.

**Group-defining metadata columns** sets which flies are compared with which.
For the example data, keep `genotype`. Click **Create Dataset**.

The folder holding the metadata file becomes the working folder, where saved
files and exports go by default.

### 2. Removing dead flies and splitting LD from DD

Go to **Data → Curate & split** and click **Run Curation**. ClockWork finds
flies that stopped moving and never started again, and cuts each record off at
the point the fly died. Flies with too little data left are removed. In the
example data, 3 flies are removed and 29 are trimmed.

The default settings suit most experiments. For unusually inactive flies, check
the result with **Generate Heatmap** before going on.

Click **Apply LD/DD Split**. This uses `first_DD_day` to divide each fly's
record into LD and DD days, which the later pages need.

### 3. Actograms

Go to **Circadian analysis → Actograms**. The page shows one actogram per group,
averaged over its flies, as in the figure at the top of this page.

The actograms are double-plotted: each row shows two days side by side, and each
day appears twice, at the right of one row and the left of the next, so a rhythm
can be followed from one day into the next. LD days are orange and DD days are
blue.

Both genotypes in the figure have clear morning and evening peaks in LD, and
keep a daily pattern after the lights stay off. A band of activity that leans
right going down the actogram means a period longer than 24 hours; leaning left
means shorter. Step 5 measures this.

### 4. Sleep analysis

Go to **Activity & Sleep → Activity & Sleep**, open the **Sleep** tab, and click
**Detect sleep**. Sleep is scored with the standard definition for flies: 5 or
more minutes without movement. The Sleep states and Sleep deprivation pages
both use this result, so run it before visiting them.

The first plot shows the percentage of each half hour spent asleep across the
day:

![Percent of time asleep across the LD day for dsmcherry and dsOpa1(67159) flies](https://raw.githubusercontent.com/epetersen-sci/ClockWork/main/docs/images/sleep_profile.png)

ZT 0 is lights on and ZT 12 is lights off. The shaded band is the standard error
across flies. Both genotypes show a long midday siesta, little sleep in the
hours before lights off, and sleep through most of the night. The *Opa1*
knockdown flies are slower to settle after lights on and wake earlier towards
the end of the night.

Below this plot are total, daytime and night-time sleep per fly, by group.

### 5. Circadian period (Lomb-Scargle)

ClockWork estimates period with four methods. Lomb-Scargle is widely used and is
a good place to start.

Go to **Circadian analysis → Period & rhythmicity**. The controls at the top are
already set to analyse the DD days and to search for periods between 16 and 36
hours. On the **Analysis** tab, tick **Lomb-Scargle**, untick the other
methods, and click **Run analysis**.

Open the **Periodograms** tab. A periodogram shows how strongly each period
length is present in the activity; each line is the average for one group:

![Group-averaged Lomb-Scargle periodograms for the six example genotypes](https://raw.githubusercontent.com/epetersen-sci/ClockWork/main/docs/images/ls_periodogram.png)

Four genotypes have a sharp peak near 24 hours, so their flies share a strong
rhythm. The two `+Ldhmut` *Opa1* lines have no real peak, because nearly all of
those flies are arrhythmic in DD: only 3 of their 64 flies pass Lomb-Scargle's
rhythmicity cutoff.

The **Period length** tab lists each fly's period. Arrhythmic flies get a value
there too, which has little meaning, so use the **Rhythmicity cutoff** tab to
decide which flies count as rhythmic before reporting periods.

---

## Saving sessions and exporting data

Go to **Export → Save & export**. The page has three tabs.

**Save session (.nc)** saves the experiment with every analysis that has been
run. To reopen it, go to **Data → Import**, open the **Path B: Load NetCDF**
tab, and choose the file. Nothing has to be run again.

**Export data** writes Excel workbooks, one per analysis, for graphing and
statistics in Prism, Excel or other programs.

1. Under **Data**, choose a row per fly, group averages (mean, SD and N), or
   both.
2. Tick the analyses to export. Analyses that have not been run are greyed out.
3. Click **Export data**. The workbooks are written to a new, dated folder
   inside `Data Exports` in the working folder. Tick **Also make a ZIP file**
   to get a single file for sharing.

The last sheet of each workbook, **Parameters**, lists the settings the analysis
used.

**Settings (.yaml)** saves the analysis settings so they can be repeated on
another experiment. It is not needed for a first analysis.

Figures are saved with the button below the figures on each page, into a
`Graph Exports` folder in the working folder.

---

## Help and citation

Report problems or unexpected behaviour on the
[Issues](https://github.com/epetersen-sci/ClockWork/issues) page. Including a
screenshot and the metadata file makes problems easier to track down.

If the example data is used for anything other than learning ClockWork, cite:

> Richhariya, S., Shin, D., Schlichting, M. & Rosbash, M. (2025) Metabolic
> rewiring prevents neurodegeneration caused by chronic mitochondrial
> dysfunction. *Current Biology* 35(22):5443–5459.
> <https://doi.org/10.1016/j.cub.2025.09.063>

ClockWork is free software, released under the GNU General Public License
v3.0 or later. The full terms are in [LICENSE](https://github.com/epetersen-sci/ClockWork/blob/main/LICENSE).
