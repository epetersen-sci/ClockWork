# Contributing to ClockWork

This document sets out what ClockWork is for, the rules every change to it
follows, and what may and may not be committed to this public repository.

## Scope

### What ClockWork is

ClockWork analyses behavioural time series: counts of movement or activity,
recorded over days, from individual animals. It currently reads Trikinetics DAM
monitors and FlyBox exports. From those it measures activity, sleep, circadian
period and rhythmicity, sleep states, phase shifts after a light pulse, and
sleep deprivation and rebound.

Each experiment is one xarray dataset. Import builds it from the recordings and
the metadata file; every analysis reads that dataset and writes its results back
onto it, with the settings it used.

### What ClockWork is not

- **Not for molecular rhythms.** Gene expression, omics and luminescence
  reporter data are out of scope; tools such as MetaCycle and BioDare cover them.
- **Not a raw-signal processor.** High-rate accelerometry, video and other raw
  signals are converted to epoch counts upstream (for example by GGIR,
  pyActigraphy or the tracking software) before ClockWork reads them.
- **Not acquisition software.** ClockWork reads files that recording systems
  have already written; it does not control monitors or cameras.
- **Not a home for unvalidated methods.** An analysis is included only once its
  results have been checked against real data where the right answer is known.
  The hidden Markov model was removed for this reason, and will return when data
  to validate it is available. Requests for it are welcome as issues.

### Where ClockWork can grow

- **New input formats** for behavioural recordings, such as rodent wheel and PIR
  systems, human actigraphy epochs, other insect monitors, zebrafish larval
  tracking, and rodent telemetry. A new format is an importer that produces the
  same dataset; the analyses then work on it unchanged.
- **New analyses** of behavioural time series, added as modules that follow the
  design rules below, with tests and validation data.

Anything outside these bounds should be raised as an issue first.

## Design rules

These rules keep results correct and reproducible as ClockWork grows. A change
that cannot follow one says so in its pull request, with the reason.

1. **Data flows one way.** Import builds the dataset from the recordings and the
   metadata. Analyses read it and add their results to it. An analysis never
   changes what Import recorded.
2. **Old datasets keep working.** A saved `.nc` file still loads, and every name
   on it still means what it meant when it was saved. A name is never reused for
   a different quantity; a variant gets a new name.
3. **Each analysis owns its names, and records its settings.** Every variable an
   analysis writes starts with its own prefix, and the settings that produced a
   result are stored beside it, so any figure or number can be traced back to how
   it was made.
4. **The dataset is the record.** Anything needed to show or export a result is
   stored on the dataset, so a reloaded `.nc` shows exactly what was there before
   it was saved.
5. **Running an analysis again replaces its result.** There is one result per
   analysis, and anything computed from an earlier result is cleared when that
   result changes.
6. **Groups are chosen by the user.** The groups compared on every page are the
   ones chosen at import, or later on the Groups page. No analysis regroups flies
   on its own.
7. **Missing is never zero.** A gap in the recording, a minute outside the
   analysed window and a fly that did not move are different things. Zero is a
   measurement; missing data stays missing.
8. **Computing and drawing are separate.** Analyses compute in `core/`; pages and
   plotting functions only draw what was computed. A figure and the spreadsheet
   exported beside it always come from the same numbers.
9. **Changes to results are deliberate.** The tests check the example data's
   results against stored values. A change that moves them is a scientific
   decision: the pull request explains what changed and why, and updates the
   stored values.

Several of these are enforced by tests, including rules 8 and 9.

## What belongs in this repository

Everything committed here, including commit messages, pull request descriptions
and every past version of every file, can be read by anyone.

**In:** the program (source code, tests, and the files needed to build and
install it), the example data in `example_data/` (published with the authors'
permission), and the README with the figures it shows in `docs/images/`.

**Out:**

- Internal notes, such as design notes, backlogs, changelog drafts and research
  notes. These are kept outside this repository.
- Recordings and datasets other than the example data, including unpublished
  lab data.
- Analysis output, saved `.nc` datasets, and anything containing a password,
  key or token.

`.gitignore` lists the internal paths. Ignoring a file does not stop
`git add -f`, so CI also runs a `public files` check that fails a pull request if
any of its commits added or changed an ignored file. A pull request cannot be
merged until that check passes.

If a private file is committed by mistake, removing it in a later commit is not
enough, because the earlier commit still contains it. Rewrite the branch so that
no commit contains the file (for example, squash the branch) before it is
merged.

## Commits and pull requests

- **Commit with a GitHub noreply email address**, not a personal or university
  one. The address is shown under GitHub **Settings → Emails**, and is set for
  this repository with:

  ```
  git config user.email "ID+username@users.noreply.github.com"
  ```

- **Commit messages and pull request descriptions are public.** Describe what
  changed and why. Leave out internal discussion, unpublished results and
  personal information.
- Every change to `main` goes through a pull request and needs a review from
  the maintainer.

## Before opening a pull request

Run the tests, the linter and the private-file check:

```
python -m pytest
```

```
python -m ruff check src/ tests/ tools/
```

```
python ci/check_public_files.py --base origin/main
```

## Copies made before the history rewrite

The history of this repository was rewritten on 2 December 2026 to remove internal
files. Copies cloned before that date cannot be used: download a fresh copy, and
do not push branches from an older copy, because their commits still contain
the removed files.
