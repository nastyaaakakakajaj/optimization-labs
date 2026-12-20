# Reproducible run

A GitHub Actions workflow runs the unit tests and the full pipeline when files in this folder change. On success it commits generated CSV summaries, JSON metrics and PNG charts to `support-routing/results/`. The source CSV is excluded from version control because it contains direct customer identifiers.
