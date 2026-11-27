# Manuscript source

`main.tex` is the editable manuscript entry point. It references the section files, tables, bibliography and vector-only charts in this directory. The original compiled PDF is not included because it embeds satellite-tile imagery. The two tile-based qualitative figure panels are also omitted from this public bundle.

The quantitative tables reflect historical recorded evaluations: 622 DeepGlobe tiles and a 48-tile SpaceNet 3 reserve. Their provenance and limitations are documented in `AUDIT.md`, `sections/evaluation.tex`, and `../results/spacenet_reserve_summary.json`. The included plots are aggregate or vector diagrams and do not contain satellite images.

To refresh tables, review the expected input schema before running `update_results.py`; do not import smoke-run, previously inspected test, or unverified measurements as independent final results.
