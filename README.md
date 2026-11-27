# Mamba-UNet Road Segmentation and Connectivity Refinement

Research code and recorded outputs for a road-extraction pipeline that first predicts a road mask with Mamba-UNet, then uses candidate roads and counterfactual outcome estimates to select possible connectivity edits.

![Workflow: Mamba-UNet road segmentation and utility-guided graph refinement](results/figures/architecture_workflow.svg)

## Method

The segmentation network predicts road probability and junction evidence from a satellite tile. A Path GNN scores candidate links from visual, geometric, and graph context. Four lightweight histogram-gradient-boosting predictors estimate pixel-IoU change, recovered reference pairs, probability of topology damage, and conditional damage severity. A validation-selected utility rule ranks candidate edits:

$$ U(e)=\frac{d_e}{0.005}+\ln(1+r_e)-\ln(1+p_e s_e), $$

where $d_e$ is predicted IoU change, $r_e$ is predicted recovered-pair benefit, $p_e$ is predicted damage probability, and $s_e$ is conditional damage severity. The current policy requires Path GNN confidence $\ge 0.30$, predicted damage $p_es_e\le0.25$, and selects no more than 16 routes per tile. Validation constrained additional false reference-pair connections to 0.10 per tile. Inference uses imagery and model predictions only; ground truth is used for training labels and later measurement.

The comparison is controlled: raw Mamba-UNet, confidence-selected Path GNN edits, and counterfactual utility selection. The graph arms share candidates and rendering. On the recorded DeepGlobe evaluation, the confidence-only policy selected no edits.

## Recorded results

| Dataset / policy | Tiles | Road IoU | Dice / F1 | clDice | Restored sampled pairs | Extra false sampled pairs | APLS |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepGlobe · Mamba-UNet | 622 | 45.085% | 62.150% | 69.956% | 0 | 0 | — |
| DeepGlobe · Path confidence (no edits) | 622 | 45.085% | 62.150% | 69.956% | 0 | 0 | — |
| **DeepGlobe · Counterfactual utility** | **622** | **45.133%** | **62.195%** | **70.010%** | **14,703** | **1,023** | — |
| SpaceNet 3 · Mamba-UNet | 48 | 19.335% | 32.404% | 34.656% | 0 | 0 | 0.10572 |
| SpaceNet 3 · Path confidence (no edits) | 48 | 19.335% | 32.404% | 34.656% | 0 | 0 | 0.10572 |
| **SpaceNet 3 · Counterfactual utility** | **48** | **19.373%** | **32.457%** | **34.701%** | **805** | **40** | **0.11033** |

![Measured differences from the baseline](results/figures/results_delta.svg)

DeepGlobe changes were **+0.048 percentage points IoU**, **+0.045 points Dice**, and **+0.054 points clDice**. The utility policy restored 14,703 of 2,722,251 sampled positive pairs missed by baseline (**0.54%**) and introduced 1,023 extra false sampled pairs. The paired tile-bootstrap interval for mean per-image IoU change crossed zero, so the small pixel-IoU increase is not established as statistically reliable.

On the 48-tile SpaceNet 3 reserve (12 tiles per city), mean APLS rose from **0.10572 to 0.11033** (**+0.00461 absolute**, about **4.36% relative**). It restored 805 of 246,160 sampled missing pairs and introduced 40 extra false sampled pairs. City results were mixed: APLS increased in Las Vegas and Khartoum, was nearly unchanged in Shanghai, and decreased slightly in Paris.

## Limitations and interpretation

- DeepGlobe connectivity pairs come from raster masks, not surveyed road vectors; pair counts do not equal physical junction counts.
- The 622-tile DeepGlobe test partition was held out within that run, but some public-dataset imagery was inspected in earlier development. Treat these figures as development evidence, not a pristine independent test.
- SpaceNet is a 48-tile reserve across four previously studied cities; it does not establish transfer to unseen cities.
- SpaceNet raster IoU uses centerlines with a 2 m buffer, so it is not directly comparable to DeepGlobe road-surface IoU.
- This is not a matched SAM-Road++ benchmark and makes no state-of-the-art claim. APLS is a separate vector-routing metric.

## Repository contents

- `src/` — local training runner, Mamba-UNet implementation, Path GNN, utility predictors, metrics, and evaluation pipeline.
- `results/` — aggregate JSON/CSV/LaTeX result tables and vector diagrams/charts.
- `requirements.txt` — dependencies other than CUDA-matched PyTorch and torchvision.
- `THIRD_PARTY_NOTICES.md` — upstream code attribution.

## Run the training pipeline

Install CUDA-compatible PyTorch and torchvision for your system, then run from the repository root:

```bash
python -m pip install -r requirements.txt
python src/run_local.py --data /path/to/DeepGlobe --output ./runs/full
```

Add `--smoke` for a bounded diagnostic, not a full experiment. The full configuration uses 256×256 tiles, batch size 4, 24 segmentation epochs, and 10 Path GNN epochs. Checkpoints and run outputs are written only to the chosen `--output` folder. Do not commit those files or the source dataset.

The notebook, manuscript source, compiled paper PDF, satellite imagery, dataset, trained weights, logs, and intermediate caches are not included. The README figures are vector diagrams/charts and contain no satellite-tile imagery.

## References

- Wang et al., “Mamba-UNet: UNet-Like Pure Visual Mamba for Medical Image Segmentation,” 2024. [arXiv:2402.05079](https://arxiv.org/abs/2402.05079).
- Demir et al., “DeepGlobe 2018: A Challenge to Parse the Earth through Satellite Images,” 2018. [arXiv:1805.06561](https://arxiv.org/abs/1805.06561).
- Van Etten et al., “SpaceNet: A Remote Sensing Dataset and Challenge Series,” 2018. [arXiv:1807.01232](https://arxiv.org/abs/1807.01232).
- He et al., “Sat2Graph: Road Graph Extraction through Graph-Tensor Encoding,” 2020. [arXiv:2007.09547](https://arxiv.org/abs/2007.09547).
- Shit et al., “clDice: A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation,” 2021. [arXiv:2003.07311](https://arxiv.org/abs/2003.07311).
