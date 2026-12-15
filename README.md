# craft-pd-evaluation

Statistical analysis code for the evaluation of two CRAFT professional development workshops for K–12 STEM
teachers. The evaluation is reported in an article that is under review. Its citation will be added here when the
article is published.

The code is public so that the analysis can be read and checked. The survey data are not public, and a synthetic
data set is provided so that every script can be run.

## What is in this repository

| Path | What it does |
|---|---|
| `analysis/build_dataset.py` | Reads the four survey exports and the attendance roster, applies the consent and linkage rules, and writes de-identified files (study IDs only). |
| `analysis/stats_lib.py` | Exact Wilcoxon signed-rank test by full enumeration (Pratt's treatment of zero differences), Hedges' *g* for paired data, percentile bootstrap intervals (20,000 resamples), Holm's adjustment, and a permutation rank-sum test (200,000 relabelings). |
| `analysis/analyze.py` | Reads the de-identified files and writes every reported table as a CSV file, with a summary in `results.md`. |
| `analysis/gen_tables.py` | Writes the article's result tables in LaTeX from those CSV files. |
| `analysis/make_figures.py` | Draws the article's two data figures from those CSV files. |
| `synthetic/make_synthetic_data.py` | Writes a synthetic set of survey exports and a synthetic roster in the layout the scripts expect. |
| `requirements.txt` | The package versions the scripts were last run with. |

## What is not in this repository, and why

No participant data is here: no survey export, no roster, no response, and no file with one row per person.
Participants were told that the information collected would not be used or distributed for future research
studies, even with identifiers removed, so the data cannot be shared in any form.

The scripts that prepared the open-ended responses for coding are also left out, because they exist to read and
lay out what participants wrote.

## Run the analysis on synthetic data

Tested with Python 3.13 and the package versions in `requirements.txt`.

    python3 -m pip install -r requirements.txt

    python3 synthetic/make_synthetic_data.py
    python3 analysis/build_dataset.py synthetic/exports synthetic/exports/SYNTHETIC-attendance-roster.xlsx out/data
    python3 analysis/analyze.py out/data out
    mkdir -p out/latex_tables
    python3 analysis/gen_tables.py out/tables out/latex_tables
    python3 analysis/make_figures.py out/tables out/figures

Most of the run time is in the bootstrap and permutation steps. Results land in `out/`, which `.gitignore`
keeps out of the repository.

### About the synthetic data

- Nothing in it comes from the study's participants. No real response, name, email address, or time stamp was used
  to write the generator or to choose its settings.
- Every rating is an independent draw from 1 to 5 with equal chances, before and after alike. The results computed
  from it show no workshop effect and **do not reproduce the numbers in the article**.
- The names are nonsense words (the first one generated is "Synthetic Kenatox"), and the email addresses use `example.org`.
- It has 14 analyzable pairs in the first workshop and 22 in the second. Those two sizes are the ones the article
  reports. `gen_tables.py` and `make_figures.py` print them in table heads and figure titles, and `gen_tables.py`
  stops if the second workshop has any other number.
- It includes the cases the linkage rules have to handle, in numbers picked for the generator: respondents who
  declined research use, a repeated pre-survey, a name that is not on the roster, blank names, a name typed with a
  middle initial, a name typed as one word, post-surveys with no email address, and pre-surveys finished after the
  session began.
- The generated export files are named so that `build_dataset.py` finds them. They are written to
  `synthetic/exports/`, which is not committed.

## Notes for readers of the code

- **Rules applied by `build_dataset.py`.** Only respondents who chose to consent on that workshop's pre-survey are
  kept. A pre-survey and a post-survey form a pair only when both resolve to the same roster entry (the post-survey
  by email address, otherwise by name; the pre-survey by name). There is no fuzzy matching and no matching by IP
  address. The first record with responses is used for each person, and the pre-survey must be finished before the
  post-survey is started.
- **The restricted folder.** With real data, `build_dataset.py` also writes `out/restricted/`, which holds the key
  from study IDs to the roster. It must stay with the research team.
- **Fixed seeds.** The bootstrap, the permutation tests, and the assignment of study IDs use fixed seeds, so a run
  on the same input gives the same output.
- **Fixed sample sizes.** `gen_tables.py` and `make_figures.py` were written for this study and carry its sample
  sizes in their labels.
- **Subject flags.** `build_dataset.py` sets the Science flag when the subjects answer contains the word
  "Science", so an answer of "Computer Science / Technology" alone would also set it. No respondent in the study
  gave that answer without also selecting Science, so the reported counts are not affected.
- **This release.** The opening comment of three scripts was reworded for release, and `build_dataset.py` now
  finds the four export files and three roster fields by the endings of their names, so the code does not name the
  teacher network. Nothing else was changed, and on the same input the scripts here and the scripts as run for the
  article give identical output files.

## How the code was written

The scripts were written and run with a generative AI assistant (Claude, Anthropic) under the authors' direction.
The authors take responsibility for them, as the article states.

## License

GNU General Public License v3.0. See `LICENSE`.
