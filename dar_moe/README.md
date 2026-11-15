# DAR-MoE: matched-protocol audit of sparse MoE on the TDC ADMET benchmark

Follow-up to the MoE-ADMET manuscript (see the repository root README). Status: **work in progress, not peer reviewed.**
Question: does a sparse top-k MoE after global pooling beat a parameter-matched dense network on TDC ADMET, and does
descriptor-anchored routing (DAR) change that?

## Files
| File | Role |
|---|---|
| `common.py` | TDC loading, featurisation, official `admet_group` splits, metrics |
| `models.py` | GCN/GINE backbone and variants: `plain`, `dense_wide`, `moe_legacy`, `moe_res`, `dar`, ablations `dar_noshared/nodesc/noprior/nogate`, controls `dar_frozen`, `dar_frozenrand` |
| `train.py` | resumable runner (finished dataset/variant/seed cells are skipped) |
| `analyze.py` | paired tests, dataset-level tests, collapse counts |
| `README_RUN.md` | run commands (Windows CMD, conda env `moe_admet`) |
| `../results/dar_moe/results_full22_gcn.json` | main run: 22 datasets x 5 variants x 5 seeds, GCN backbone |

## Reproduce the main run
```
conda activate moe_admet
cd dar_moe
python train.py --datasets <all 22 TDC ADMET names> --backbone gcn --variants plain dense_wide moe_legacy moe_res dar --seeds 1 2 3 4 5 --out results_full22_gcn.json
python analyze.py results_full22_gcn.json
```
Protocol: official TDC `admet_group` split (fixed test set); seeds 1-5 vary the train/valid split; model selection and early
stopping on valid only; the same shared hyper-parameters for every variant; parameter counts are logged per run.
Because the five seeds share one test set, within-dataset intervals reflect training/split noise, not test-set sampling
noise; cross-endpoint claims use the dataset as the unit.

## Results: 5-seed mean test metric, GCN backbone
MAE: lower is better; AUROC (and other correlation metrics): higher is better.

| Dataset | Metric | plain | dense_wide | moe_legacy | moe_res | DAR |
|---|---|---|---|---|---|---|
| caco2_wang | mae | 0.455 | 0.383 | 0.429 | 0.408 | 0.434 |
| hia_hou | auroc | 0.959 | 0.954 | 0.954 | 0.936 | 0.967 |
| pgp_broccatelli | auroc | 0.901 | 0.897 | 0.896 | 0.894 | 0.907 |
| bioavailability_ma | auroc | 0.602 | 0.603 | 0.594 | 0.650 | 0.605 |
| lipophilicity_astrazeneca | mae | 0.483 | 0.503 | 0.498 | 0.490 | 0.483 |
| solubility_aqsoldb | mae | 0.888 | 0.897 | 0.891 | 0.897 | 0.845 |
| bbb_martins | auroc | 0.849 | 0.876 | 0.836 | 0.872 | 0.889 |
| ppbr_az | mae | 8.228 | 8.268 | 8.317 | 8.279 | 8.005 |
| vdss_lombardo | spearman | 0.667 | 0.644 | 0.651 | 0.629 | 0.641 |
| cyp2c9_veith | auprc | 0.735 | 0.728 | 0.730 | 0.729 | 0.747 |
| cyp2d6_veith | auprc | 0.647 | 0.609 | 0.610 | 0.641 | 0.636 |
| cyp3a4_veith | auprc | 0.857 | 0.851 | 0.843 | 0.850 | 0.855 |
| cyp2c9_substrate_carbonmangels | auprc | 0.392 | 0.379 | 0.373 | 0.371 | 0.354 |
| cyp2d6_substrate_carbonmangels | auprc | 0.606 | 0.598 | 0.535 | 0.566 | 0.607 |
| cyp3a4_substrate_carbonmangels | auroc | 0.634 | 0.613 | 0.594 | 0.602 | 0.611 |
| half_life_obach | spearman | 0.436 | 0.455 | 0.415 | 0.426 | 0.451 |
| clearance_hepatocyte_az | spearman | 0.456 | 0.437 | 0.360 | 0.453 | 0.423 |
| clearance_microsome_az | spearman | 0.596 | 0.586 | 0.572 | 0.549 | 0.565 |
| ld50_zhu | mae | 0.626 | 0.624 | 0.631 | 0.617 | 0.614 |
| herg | auroc | 0.747 | 0.758 | 0.750 | 0.744 | 0.757 |
| ames | auroc | 0.816 | 0.822 | 0.817 | 0.824 | 0.827 |
| dili | auroc | 0.873 | 0.872 | 0.854 | 0.878 | 0.884 |

## What the table supports (and what it does not)
- DAR had the best mean on 11 of 22 datasets, a better mean than `plain` on 15 of 22, and a better mean than `moe_res` on 17 of 22.
- No individual dataset comparison against `plain` is significant by a paired test over seeds, and no multiple-comparison
  correction has been applied yet. These results do **not** show that DAR beats a plain or parameter-matched dense network.
- Frozen-router controls, ablations, a GINE backbone and seeds 6-10 are still to be run; this table will be updated when they are.

## Data availability
All data are public: Therapeutics Data Commons ADMET benchmark group (https://tdcommons.ai), loaded through PyTDC.
No proprietary data are used.
