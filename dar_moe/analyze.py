"""
analyze.py - paired per-seed comparisons, dataset-level tests, and the pre-registered H1-H3 checks.

  python analyze.py results_pilot.json

Notes on what the numbers can and cannot support:
  * seeds share the TDC test set, so within-dataset CIs capture training/split noise, NOT test-set sampling noise.
  * the unit for any claim across endpoints is the DATASET (never seeds x datasets).
"""
import sys, json
import numpy as np
from scipy import stats

PHYSCHEM = ["caco2_wang", "lipophilicity_astrazeneca", "solubility_aqsoldb"]
METAB = ["half_life_obach", "clearance_hepatocyte_az", "clearance_microsome_az",
         "cyp2c9_substrate_carbonmangels", "cyp2d6_substrate_carbonmangels", "cyp3a4_substrate_carbonmangels"]
COLLAPSE = ["ppbr_az", "clearance_hepatocyte_az", "clearance_microsome_az"]


def score(r):                       # higher = better
    return -r["test"] if r["metric"] == "mae" else r["test"]


def seeds_of(R, ds, v):
    return R.get(ds, {}).get(v, {}).get("seeds", {})


def mean_score(R, ds, v):
    s = seeds_of(R, ds, v)
    return np.mean([score(r) for r in s.values()]) if s else None


def paired(R, ds, a, b):
    sa, sb = seeds_of(R, ds, a), seeds_of(R, ds, b)
    common = sorted(set(sa) & set(sb))
    return np.array([score(sa[k]) - score(sb[k]) for k in common])


def main(path):
    R = json.load(open(path))
    variants = sorted({v for d in R.values() for v in d}, key=lambda x: ["plain", "dense_wide", "moe_legacy", "moe_res", "dar"].index(x) if x in ["plain", "dense_wide", "moe_legacy", "moe_res", "dar"] else 99)
    print("\n== test metric, mean +- sd over seeds (MAE: lower better; others: higher better) ==")
    print(f"{'dataset':32s}" + "".join(f"{v:>16s}" for v in variants))
    for ds in R:
        row = f"{ds:32s}"
        for v in variants:
            s = seeds_of(R, ds, v)
            if s:
                t = np.array([r["test"] for r in s.values()])
                row += f"{t.mean():>9.3f}+-{t.std():<5.3f}"
            else:
                row += f"{'-':>16s}"
        print(row)

    print("\n== DAR vs each control: paired per-seed score difference (positive = DAR better), 95% CI ==")
    for ds in R:
        for b in ["plain", "dense_wide", "moe_legacy", "moe_res"]:
            d = paired(R, ds, "dar", b)
            if len(d) >= 2:
                h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
                print(f"{ds:32s} dar-{b:11s} {d.mean():+.4f} [{d.mean()-h:+.4f}, {d.mean()+h:+.4f}] n={len(d)}")

    print("\n== dataset-level Wilcoxon on mean score differences (the only valid unit across endpoints) ==")
    for a in ["dar"]:
        for b in ["plain", "dense_wide", "moe_legacy", "moe_res"]:
            diffs = [mean_score(R, ds, a) - mean_score(R, ds, b) for ds in R
                     if mean_score(R, ds, a) is not None and mean_score(R, ds, b) is not None]
            if len(diffs) >= 2:
                wins = sum(x > 0 for x in diffs)
                try:
                    p = stats.wilcoxon(diffs).pvalue
                except ValueError:
                    p = float("nan")
                print(f"{a} vs {b:11s}: wins {wins}/{len(diffs)}  Wilcoxon p={p:.3f}  (n={len(diffs)} datasets; min attainable p={2/2**len(diffs):.3f})")

    print("\n== PRE-REGISTERED PILOT CHECKS ==")
    # H1: keeps physchem gains: DAR beats BOTH plain and dense_wide on every physchem dataset present
    h1 = []
    for ds in PHYSCHEM:
        d, p, w = (mean_score(R, ds, v) for v in ("dar", "plain", "dense_wide"))
        if None not in (d, p, w):
            h1.append(d > p and d > w)
            print(f"H1 {ds}: dar={d:.4f} plain={p:.4f} dense_wide={w:.4f} -> {'ok' if h1[-1] else 'FAIL'}")
    print("H1:", "NA (no physchem dataset run)" if not h1 else ("PASS" if all(h1) else "FAIL"))

    # H2: recovers >= 50% of MoE-legacy's deficit vs plain on metabolic endpoints (where legacy < plain)
    rec = []
    for ds in METAB:
        d, p, l = (mean_score(R, ds, v) for v in ("dar", "plain", "moe_legacy"))
        if None not in (d, p, l) and p > l:
            rec.append((d - l) / (p - l))
            print(f"H2 {ds}: legacy deficit vs plain={p-l:.4f}; dar recovers {rec[-1]*100:.0f}%")
    print("H2:", "NA (legacy did not lose to plain on any metabolic dataset run)" if not rec
          else ("PASS" if np.mean(rec) >= 0.5 else "FAIL") + f" (mean recovery {np.mean(rec)*100:.0f}%)")

    # H3: no collapse: DAR dispatches to >= 2 experts (>=1% of molecules) on every seed of collapse-prone datasets
    h3 = []
    for ds in COLLAPSE:
        s = seeds_of(R, ds, "dar")
        if s:
            na = [r.get("n_active", 0) for r in s.values()]
            lg = [r.get("n_active", 0) for r in seeds_of(R, ds, "moe_legacy").values()]
            h3.append(min(na) >= 2)
            print(f"H3 {ds}: dar n_active per seed={na}  legacy={lg}")
    print("H3:", "NA" if not h3 else "PASS" if all(h3) else "FAIL")
    print("\nKILL RULE: if H2 and H3 both FAIL on the pilot, stop and fall back to the controls/mechanism paper.")
    print("Reminder: H1 must also hold against dense_wide - otherwise the 'gain' is capacity, not routing.")


if __name__ == "__main__":
    main(sys.argv[1])
