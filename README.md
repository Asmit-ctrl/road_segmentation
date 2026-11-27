# Road Network Refinement Research

This repository contains the implementation and selected measured outputs for a Mamba-UNet road segmentation and counterfactual utility-guided graph refinement study. It includes the training/evaluation source, manuscript source, aggregated result tables and vector charts. It does not contain a Kaggle notebook.

## Project layout

- `src/` — portable local training runner and model, graph, metrics, and pipeline source. The embedded VMamba implementation and its upstream license notice are included.
- `paper/` — LaTeX manuscript source, bibliography, sections, tables, update helper, and vector-only workflow/result figures.
- `results/` — aggregated JSON results, comparison tables, and non-imagery charts used by the manuscript.

## Run the local experiment

Install a CUDA-compatible PyTorch and torchvision build for the target machine first. Then install the remaining dependencies and run from the repository root:

```bash
python -m pip install -r requirements.txt
python src/run_local.py --data /path/to/DeepGlobe --output ./runs/full
```

A bounded diagnostic run is available with `--smoke`. It is not a substitute for the full experiment. The runner uses random initialization for this project’s segmentation model, then trains the segmentation, graph scorer, and utility predictors on disjoint image cohorts. It checkpoints progress under the output directory.

For Windows PowerShell, use the same command with Windows paths, for example:

```powershell
python .\src\run_local.py --data 'D:\datasets\DeepGlobe' --output 'D:\road_runs\full'
```

## Existing results and interpretation

The included tables summarize the recorded 622-tile DeepGlobe evaluation and a 48-tile SpaceNet 3 reserve evaluation. DeepGlobe connectivity labels are derived from raster masks, not surveyed road graphs. The DeepGlobe split is image-disjoint, not proven geographically disjoint, and the dataset has been inspected during earlier development. Treat these results as research-development evidence rather than a pristine independent benchmark. SpaceNet is reported separately by city; its reserve is limited and city overlap with earlier exploration is documented in `paper/AUDIT.md` and `results/spacenet_reserve_summary.json`.

No claim of state-of-the-art performance is made. The full paper PDF and figures containing satellite tiles are intentionally omitted so the repository does not redistribute imagery. The manuscript source retains the vector-only figures and can be built with a LaTeX installation.

## Data and outputs

Download DeepGlobe through its official Kaggle dataset page and attach it locally; do not commit dataset files. Run outputs and learned checkpoints are written to the chosen `--output` path and are excluded by `.gitignore`. Only the aggregated, paper-reported result files are tracked here.

## License and attribution

The project has no repository-wide license yet. The embedded VMamba code retains its upstream MIT notice at `src/c2_scratch_study/vendor/VMAMBA_LICENSE.txt`. Choose a project license before public redistribution.
