"""
train.py - matched-protocol runner.

Every variant gets: same split per seed (official TDC: fixed test set, seeds 1-5 = 5 train/valid splits),
same shared hyper-parameters (or the same Optuna search space via --hpo), same early stopping on VALID.
Test is evaluated once at the best-valid epoch. Test is never used for selection.

Pilot (H1-H3 check):
  python train.py --datasets caco2_wang half_life_obach clearance_hepatocyte_az ppbr_az ^
      --variants plain dense_wide moe_legacy moe_res dar --seeds 1 2 3 4 5 --out results_pilot.json
Smoke test (no TDC needed):
  python train.py --datasets synthetic_reg synthetic_clf --seeds 1 2 --epochs 3 --out smoke.json
Resumes automatically: finished (dataset, variant, seed) entries in --out are skipped.
"""
import argparse, copy, json, time, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from common import TASKS, build_split, metric_value, to_score, NODE_DIM, EDGE_DIM
from models import Net, VARIANTS

DESC_DIM = 8


@torch.no_grad()
def evaluate(model, loader, sp, device):
    model.eval()
    P, Y, W, A = [], [], [], []
    for b in loader:
        b = b.to(device)
        out, _, info = model(b)
        P.append(out.cpu().numpy()); Y.append(b.y.view(-1).cpu().numpy())
        if "w" in info:
            W.append((info["w"] > 0).float().cpu().numpy())
        if "alpha" in info:
            A.append(info["alpha"].view(-1).cpu().numpy())
    P, Y = np.concatenate(P), np.concatenate(Y)
    if sp.kind == "reg":
        P, Y = P * sp.y_std + sp.y_mean, Y * sp.y_std + sp.y_mean
    val = metric_value(P, Y, sp.metric)
    stats = {}
    if W:
        share = np.concatenate(W).mean(0)                 # fraction of molecules dispatched to each expert
        stats["n_active"] = int((share >= 0.01).sum())
        stats["load"] = [round(float(s), 4) for s in share]
    if A:
        stats["alpha_mean"] = float(np.concatenate(A).mean())
    return val, stats


def run_one(variant, key, seed, args, device, hp):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    sp = build_split(key, seed, args.data_root)
    model = Net(variant, NODE_DIM, EDGE_DIM, DESC_DIM, hidden=hp["hidden"], layers=hp["layers"],
                dropout=hp["dropout"], K=args.experts, top_k=args.top_k, backbone=args.backbone).to(device)
    if hasattr(model.mid, "set_prior") and model.mid.use_prior:
        model.mid.set_prior(sp.desc_train)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=5, factor=0.5)
    drop_last = len(sp.train) % args.bs == 1
    tl = DataLoader(sp.train, batch_size=args.bs, shuffle=True, drop_last=drop_last)
    vl = DataLoader(sp.valid, batch_size=256)
    sl = DataLoader(sp.test, batch_size=256)
    best, best_state, bad = -1e18, None, 0
    t0 = time.time()
    for ep in range(args.epochs):
        if hasattr(model.mid, "set_epoch"):
            model.mid.set_epoch(ep)
        model.train()
        for b in tl:
            b = b.to(device)
            opt.zero_grad()
            out, aux, _ = model(b)
            loss = F.mse_loss(out, b.y.view(-1)) if sp.kind == "reg" else F.binary_cross_entropy_with_logits(out, b.y.view(-1))
            (loss + aux).backward()
            opt.step()
        v, _ = evaluate(model, vl, sp, device)
        s = to_score(v, sp.metric)
        sched.step(s)
        if s > best:
            best, bad, best_state = s, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    val, _ = evaluate(model, vl, sp, device)
    test, stats = evaluate(model, sl, sp, device)
    return {"test": test, "val": val, "metric": sp.metric, "n_params": n_params,
            "epochs_run": ep + 1, "minutes": round((time.time() - t0) / 60, 2),
            "n_train": len(sp.train), "n_test": len(sp.test), **stats}


def tune(variant, key, args, device):
    """Same search space for every variant; selection on seed-1 VALID score only."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    a = copy.copy(args); a.epochs = min(args.epochs, 60)

    def obj(trial):
        hp = {"hidden": trial.suggest_categorical("hidden", [128, 256]),
              "layers": trial.suggest_int("layers", 2, 4),
              "dropout": trial.suggest_float("dropout", 0.0, 0.3),
              "lr": trial.suggest_float("lr", 1e-4, 1e-3, log=True),
              "wd": trial.suggest_float("wd", 1e-6, 1e-4, log=True)}
        r = run_one(variant, key, 1, a, device, hp)
        return to_score(r["val"], r["metric"])
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    st.optimize(obj, n_trials=args.hpo)
    return st.best_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=["plain", "dense_wide", "moe_legacy", "moe_res", "dar"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--backbone", default="gcn", choices=["gcn", "gine"])
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--top_k", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--hpo", type=int, default=0, help="Optuna trials per (dataset, variant); 0 = fixed shared hp")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()
    for v in args.variants:
        assert v in VARIANTS, v
    for k in args.datasets:
        assert k in TASKS, k
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print("device:", device)
    out = Path(args.out)
    R = json.loads(out.read_text()) if out.exists() else {}
    fixed_hp = {"hidden": 256, "layers": 3, "dropout": 0.1, "lr": 1e-3, "wd": 1e-5}
    for key in args.datasets:
        for var in args.variants:
            hp = fixed_hp
            if args.hpo > 0:
                hp = R.get(key, {}).get(var, {}).get("hp") or {**fixed_hp, **tune(var, key, args, device)}
            cell = R.setdefault(key, {}).setdefault(var, {"hp": hp, "backbone": args.backbone, "seeds": {}})
            for seed in args.seeds:
                if str(seed) in cell["seeds"]:
                    continue
                r = run_one(var, key, seed, args, device, hp)
                cell["seeds"][str(seed)] = r
                out.write_text(json.dumps(R, indent=1))
                print(f"{key:32s} {var:13s} seed{seed} {r['metric']}={r['test']:.4f} "
                      f"val={r['val']:.4f} n_active={r.get('n_active','-')} params={r['n_params']} ({r['minutes']}m)")
    print("saved", out)


if __name__ == "__main__":
    main()
