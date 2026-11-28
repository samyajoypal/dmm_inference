"""Validated revision utilities, separate from the submitted experiment runners.

Importing this package never fits a model or writes a result. The low-dimensional
reference fitter is for validation; it does not replace the historical
meanprecision estimator used for the submitted real-data analyses.
"""
