# Run record schema

One JSON per adjustment in `results/<experiment>/records/`, written by
`scripts/run_record.py`. Format follows Leo's stacking records, with
train and test matrices referenced by dataset hash instead of copied
into every file.

Each record holds schema version, experiment, creation time, dataset
name, file and SHA256, target, model, seed, feature names, selected
features, model parameters, exact train and test row indices,
observed and predicted values, metrics, residual uncertainty with
median, MAD, mean percentage error and 95% residual interval,
feature importance when available, runtime and environment.

Aggregated CSVs remain the analysis entry point. Records are the
audit layer: any table, figure or test can be rebuilt from them
without refitting a model.
