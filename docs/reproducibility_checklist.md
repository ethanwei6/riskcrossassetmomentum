# Reproducibility Checklist

Use this checklist before publishing or sharing a research run.

- Run `make test`.
- Run the offline demo pipeline.
- Run the dashboard export path and confirm `dashboard_data.json` is produced.
- Confirm generated data and report outputs are ignored by Git.
- Confirm no private files, local paths, credentials, or notebook checkpoints are committed.
- Confirm commands in `README.md` work from a clean clone.
- Confirm any included results are clearly labeled as public-data or synthetic-demo results.
- Confirm the methodology discusses limitations and avoids unsupported performance claims.
