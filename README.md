# Likelihood-based inference for Dirichlet mixture models

This directory contains the numerical code and frozen simulation designs for likelihood-based inference for a Dirichlet mixture model (DMM). It includes likelihood fitting, observed information, nuisance-adjusted score tests, Wald tests, likelihood-ratio tests, parameter intervals, component-number selection and the high-dimensional scalar precision correction. The scientific modules are recorded in `SOURCE_MANIFEST.json`.

The public study code is on the `publication/reproducible-study-20261128` branch. The default `main` branch preserves the earlier repository. Clone the study branch and enter it before running the commands:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --branch publication/reproducible-study-20261128 https://github.com/samyajoypal/dmm_inference.git
cd dmm_inference
```

Use the commands below from this directory. The older repository files and their results are retained separately. Outputs are created in new directories; existing files are never replaced. Numerical differences can arise across library versions, processors and optimisation implementations. Failed fits, unavailable intervals and incomplete candidate grids must be retained when summarising a run.

## Environment and quick check

Use Linux and Python 3.11. The original implementation uses process alarms; Windows is not supported. Create an isolated environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_check.py
python reproduce.py --help
```

`smoke_check.py` uses small synthetic arrays only. It checks imports, source fingerprints, frozen task counts, efficient information calculations and the precision-correction derivatives. It does not launch a study. The bundled historical `fmvmm` subset is MIT-licensed and is used only for the original mean/precision fitting baseline; do not replace it with a different installed version.

All commands use one numerical thread. For long runs, use a scheduler or a detached process. For example:

```bash
nohup .venv/bin/python reproduce.py original --reported-only --output runs/original > original.log 2>&1 &
tail -f original.log
```

A run directory must not already exist. `--limit 1` limits a simulation command to its first planned dataset for an execution check; such checks are not Monte Carlo results.

## Original simulation design

```bash
python reproduce.py original --reported-only --output runs/original
```

This runs the four estimation scenarios, the original consistency sample sizes **500, 1000, 5000 and 10000**, all four null-size experiments, and test T4 power, including its six-point curve. The complete original 8,000-dataset design, including the diagnostic T1–T3 power experiments, is available by omitting `--reported-only`. Only T4 is used for the paper's power presentation. Seeds, sample sizes and generating parameters come from `revision/campaign_design.py`. T4 uses the saved-data component-assignment search in `revision/run_power_retry.py`; initial records and subsequent search records are both retained.

Each dataset produces JSON containing fitting diagnostics, parameter estimates, standard errors, interval endpoints and test results. `summary.json` reports bias, root mean squared error, empirical standard deviation, mean standard error, coverage and valid denominators. The historical sampling scheme and mean/precision starting fit are preserved; constrained models are maximised under their actual restrictions.

## Smaller-sample consistency and uncertainty

The complete Scenario 1 sample-size study uses **100, 200, 500, 1000, 5000 and 10000 observations**, with **100 datasets at each size**. The following command adds the two smallest sizes to the four original sizes; it does not change or rerun their results:

```bash
python reproduce.py consistency-small-n --output runs/consistency-small-n
```

This runs 200 production datasets at `N=100` and `N=200`. It retains Scenario 1's three components, three compositional parts, weights, means and precisions, and the same five-start fit and numerical acceptance rules. Data and fitting seeds are fixed separately in `revision/consistency_extension.py` and match the recorded production study; the four engineering-pilot datasets are excluded. There is no selection on bias, coverage or any favourable result.

The output contains the task definitions, raw fitting records, paired Louis/outer-product-of-gradients (OPG) assessments, and `summary.json`/`summary.csv`. Both information calculations use the same point estimates. The summaries give bias, root mean squared error, empirical standard deviation, mean standard error, raw-scale 95% coverage and valid denominators for every parameter, with marginal transformed-interval sensitivities stored separately. Failures are retained and are never replaced. As elsewhere, `--limit 1` is an execution check only and must not be reported as a Monte Carlo study. The `original` command above and this extension together reproduce all six sample sizes.

The recorded 200-dataset extension summaries are available as [JSON](results/consistency-small-n/summary.json) and [CSV](results/consistency-small-n/summary.csv). These are the saved production results, not outputs from an execution check. All results for the four larger sample sizes remain unchanged.

## Moderate-separation comparisons and component-number selection

The frozen design has two settings, each with 100 fresh datasets of size 500. It evaluates the candidate component counts 1–6 and retains the prespecified finite-interior policy and its sensitivity analyses. It includes fixed-component parameter and density comparisons and under-/over-fitted DMM diagnostics.

Install R, development tools required by its packages, and the unchanged `Compositional` 8.5 source release into a separate library. Obtain `Compositional_8.5.tar.gz` from the [CRAN package archive](https://cran.r-project.org/src/contrib/Archive/Compositional/) if it is no longer the current release. Then:

```bash
mkdir -p Rlibrary
Rscript --vanilla revision/setup_realdata_compositional.R Rlibrary Compositional_8.5.tar.gz
python reproduce.py moderate --r-library Rlibrary --without-native --output runs/moderate
```

This command runs DMM, `Compositional::mix.diri`, Gaussian mixtures, K-means, Ward and spectral clustering. The log-ratio transformations, start budgets and numerical tolerances are fixed in the supplied modules/configuration. The output explicitly records that the four separately sourced historical implementations are excluded. Common observed-information and outer-product-of-gradients intervals at returned DMM estimates are evaluation procedures; they are not intervals supplied by the comparator packages.

To include all four historical implementations, first follow [COMPARATORS.md](COMPARATORS.md), then omit `--without-native`:

```bash
python reproduce.py import-native --source /path/to/provided/native/source/tree
python reproduce.py moderate --r-library Rlibrary --output runs/moderate-all
```

The native sources are not bundled because no redistribution licence was identified for three upstream repositories. Their historical compatibility adaptations and exact file hashes are documented. The importer refuses different source bytes; it never patches another author's implementation. Fresh upstream downloads alone do not reproduce these historical interfaces.

## High-dimensional precision and test calibration

These are substantial computations. Production workers require a Slurm compute allocation; the preparation command performs no fitting:

```bash
python reproduce.py highdim-prepare --output runs/highdim
```

The four settings use 100 datasets each, sample size 500, two equally weighted components, dimension 10,000 or 15,000, and reversed half-block shape values `(2,4)` or `(2,6)`. Each task fits four starts. Ordinary and corrected scalar precision intervals are saved together with all diagnostics. The correction is evaluated for these separated simulation settings; it is not automatically applied to the real data.

Submit this template from the code directory after activating the environment. Add your institution's partition/account options when required:

```bash
sbatch --array=0-399%2 --cpus-per-task=1 --mem=16G --time=04:00:00 \
  --export=ALL --wrap='export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1; python -m revision.precision_validation_production_worker --task-index "$SLURM_ARRAY_TASK_ID" --output-dir runs/highdim/results'
```

After those tasks finish, run the global-null calibration on exactly their saved data and unrestricted fits:

```bash
sbatch --array=0-399%2 --cpus-per-task=1 --mem=16G --time=04:00:00 \
  --export=ALL --wrap='export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1; python -m revision.highdim_global_validation_worker --task-index "$SLURM_ARRAY_TASK_ID" --source-run-dir runs/highdim --output-dir runs/highdim-tests'
```

The test worker authenticates its input and numerical source files. Do not edit the source between estimation and calibration. Summarise the complete studies with:

```bash
python -m revision.summarize_precision_validation --results runs/highdim --output-dir runs/highdim-summary --expected-tasks 400
python -m revision.summarize_highdim_global_validation --results-dir runs/highdim-tests --output-dir runs/highdim-tests-summary
```

These summaries retain every planned task and distinguish numerical availability from coverage and test calibration.

Monitor with `squeue -u "$USER"`, `sacct -j JOB_ID --format=JobID,State,Elapsed,MaxRSS`, and the per-task `progress.json`/`result.json` files. `%2` limits simultaneous tasks; choose it according to your allocation.

## LUNG and COAD applications

The exact public expression-input files can be downloaded with hash verification:

```bash
python download_data.py --output data/downloads
python reproduce.py realdata-prepare --data data/downloads --output data/prepared
```

Preparation removes genes containing any zero and closes each remaining row to sum to one. It performs no fitting. This gives LUNG (`luad` in filenames): 594 observations and 15,536 genes; COAD: 521 observations and 13,111 genes. Class labels are retained for external evaluation, never passed to the optimiser. The source expression collection is openly available from [Zenodo](https://zenodo.org/records/61982); raw sequencing files are not included here. The processed data and analysis code are also available from the authors upon request. See [DATA.md](DATA.md) for the source and exact-input distinction.

Run the following commands inside a Slurm compute job with one CPU, 16 GiB memory and a one-hour limit. Repeat selection for `--K 1` through `--K 6` and for both dataset names; use separate output directories:

```bash
python reproduce.py realdata selection --dataset luad --K 2 --inputs data/prepared --output runs/luad-K2
python reproduce.py realdata comparison --dataset luad --method compositional --r-library Rlibrary --inputs data/prepared --output runs/luad-compositional
python reproduce.py realdata inference --dataset luad --fit runs/luad-K2/result.json --inputs data/prepared --output runs/luad-inference
```

The K=2 search uses the unchanged archived parameter starting values supplied in `data/starting_values/` plus five fresh starts. Other K use their fixed fresh-start budgets. Comparison methods and their two-start budgets are listed by `python reproduce.py realdata --help`; these are feasibility comparisons. The Gaussian-mixture options use diagonal covariance after a log-ratio transformation. No full-covariance high-dimensional Gaussian mixture is claimed.

Inference reads the selected K=2 fit without re-optimising it, calculates ordinary weight/precision intervals, and fits the equal-weight and equal-precision restrictions. It is conditional on K and the selected local solution; the computation does not establish real-data high-dimensional coverage. Gene-specific intervals can be calculated with `revision.realdata_inference.scalar_targets(..., gene_indices=[...])`; use the preserved gene order and state how genes were selected. `revision.realdata_silhouette.distance_matrices` and `summarize_silhouette` evaluate saved assignments using Aitchison and raw-composition Euclidean distances without refitting.

Only the portable entry points documented here are supported for this release. Some retained modules also contain internal archival freeze/report commands whose original private run directories are not distributed. Their numerical functions are included for traceability; use `reproduce.py` rather than those internal preparation commands.
