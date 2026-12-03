# Scenario 1: sample sizes 100 and 200

These are the saved summaries of 100 independent production datasets at each
sample size. The four engineering pilot datasets are excluded. All 200 fits
and both Louis and outer-product-of-gradients (OPG) interval calculations were
numerically available. No datasets were replaced or selected by their results.

The original consistency experiment uses sample sizes 500, 1000, 5000 and
10000. These additional cells give the complete grid **100, 200, 500, 1000,
5000, 10000**, with 100 datasets per size. The earlier results are unchanged.

From the repository root, reproduce these two cells with:

```bash
python reproduce.py consistency-small-n --output runs/consistency-small-n
```

The command refuses an existing output directory. It uses the original
Scenario 1 generating parameters and five-start fitting settings, with the
recorded production seeds. The OPG calculation reuses each fitted estimate;
it does not refit the model. The output retains every attempted dataset,
including any failed fit or unavailable interval.

`summary.json` retains parameter-level bias, root mean squared error, empirical
standard deviation, mean standard error, coverage, interval lengths and valid
denominators for both information estimators. `summary.csv` provides the same
parameter summaries in tabular form. Raw-scale intervals are the primary
summaries; log/logit intervals are separate sensitivity summaries. Coverage is
not uniformly nominal. Both the coverage rates and their Monte Carlo intervals
should be considered when interpreting these results.

The recorded environment used Python 3.11, NumPy 1.25.2 and SciPy 1.10.1.
Exact numerical results can depend on numerical libraries and hardware.
Elapsed times in the JSON file describe the recorded execution and are not
expected to be reproduced on another machine.
