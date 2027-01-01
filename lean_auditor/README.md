# Lean Policy Auditor

This directory contains a small Lean model of provenance and gradient-adapter
policy. It proves three properties of the model itself:

- format-only receipts cannot certify;
- missing divergence diagnostics quarantine;
- exact-MH settings mark exact-MH isolation.

These proofs do not prove JSON parsing, float/NaN behavior, NumPyro field names,
or that the Python implementation reproduces the model. Those remain
correspondence hypotheses.
