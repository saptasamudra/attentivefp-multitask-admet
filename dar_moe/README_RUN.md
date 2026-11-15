# DAR-MoE pilot (matched protocol)

Files: common.py (data/features/splits/metrics), models.py (backbone + variants), train.py (runner), analyze.py (stats + H1-H3).

## Run (Windows CMD, conda env moe_admet; needs PyTDC, rdkit, torch_geometric, scikit-learn)
1. Pilot, GCN backbone (4 datasets x 5 variants x 5 seeds):
   python train.py --datasets caco2_wang half_life_obach clearance_hepatocyte_az ppbr_az --variants plain dense_wide moe_legacy moe_res dar --seeds 1 2 3 4 5 --out results_pilot_gcn.json
2. Same with the stronger backbone (bond features used):
   python train.py --datasets caco2_wang half_life_obach clearance_hepatocyte_az ppbr_az --backbone gine --out results_pilot_gine.json
3. python analyze.py results_pilot_gcn.json
4. Ablations only AFTER the pilot passes: --variants dar dar_noshared dar_nodesc dar_noprior dar_nogate
5. Fair HPO (same search space for every variant): add --hpo 20

Resumable: rerun the same command; finished (dataset, variant, seed) cells are skipped.

## Status
Verified (synthetic smoke test, CPU): all 9 variants train, losses/aux finite, n_active logged, analyze.py runs.
NOT verified: TDC loading (PyTDC would not install in my sandbox), any real result, TDC metric choices
(check TASKS in common.py against your PyTDC leaderboard metadata), GPU speed.

## Protocol
Official TDC ADMET-group split: fixed test set; seeds 1-5 = 5 train/valid splits. Selection and early stopping on valid only.
Same shared hyper-parameters for every variant. Parameter counts are logged per run (dense_wide matches dar / moe_res;
moe_legacy is the old architecture and is smaller).
