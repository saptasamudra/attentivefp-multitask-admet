"""
common.py - data, featurization, official TDC ADMET-group splits, metrics.

Fixes vs the old runner:
  * rich one-hot atom/bond features (old: 9 raw integers)
  * OFFICIAL TDC ADMET-group splits: fixed benchmark test set, seeds 1-5 give
    5 different train/valid splits (old: one scaffold split, seed=42)
  * 8 RDKit physchem descriptors attached to every graph (used only by DAR variants)
  * log10 transform for VDss / half-life / clearance (TDC recommendation), z-scored targets
"""
import random
import numpy as np
import torch
from torch_geometric.data import Data
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score

RDLogger.DisableLog("rdApp.*")

# key -> (TDC name, kind, metric).  Metrics follow the TDC ADMET leaderboard.
# VERIFY once against your installed PyTDC: tdc.benchmark_group.admet_group metadata.
TASKS = {
    "caco2_wang":                     ("Caco2_Wang", "reg", "mae"),
    "hia_hou":                        ("HIA_Hou", "clf", "auroc"),
    "pgp_broccatelli":                ("Pgp_Broccatelli", "clf", "auroc"),
    "bioavailability_ma":             ("Bioavailability_Ma", "clf", "auroc"),
    "lipophilicity_astrazeneca":      ("Lipophilicity_AstraZeneca", "reg", "mae"),
    "solubility_aqsoldb":             ("Solubility_AqSolDB", "reg", "mae"),
    "bbb_martins":                    ("BBB_Martins", "clf", "auroc"),
    "ppbr_az":                        ("PPBR_AZ", "reg", "mae"),
    "vdss_lombardo":                  ("VDss_Lombardo", "reg", "spearman"),
    "cyp2c9_veith":                   ("CYP2C9_Veith", "clf", "auprc"),
    "cyp2d6_veith":                   ("CYP2D6_Veith", "clf", "auprc"),
    "cyp3a4_veith":                   ("CYP3A4_Veith", "clf", "auprc"),
    "cyp2c9_substrate_carbonmangels": ("CYP2C9_Substrate_CarbonMangels", "clf", "auprc"),
    "cyp2d6_substrate_carbonmangels": ("CYP2D6_Substrate_CarbonMangels", "clf", "auprc"),
    "cyp3a4_substrate_carbonmangels": ("CYP3A4_Substrate_CarbonMangels", "clf", "auroc"),
    "half_life_obach":                ("Half_Life_Obach", "reg", "spearman"),
    "clearance_hepatocyte_az":        ("Clearance_Hepatocyte_AZ", "reg", "spearman"),
    "clearance_microsome_az":         ("Clearance_Microsome_AZ", "reg", "spearman"),
    "ld50_zhu":                       ("LD50_Zhu", "reg", "mae"),
    "herg":                           ("hERG", "clf", "auroc"),
    "ames":                           ("AMES", "clf", "auroc"),
    "dili":                           ("DILI", "clf", "auroc"),
    # smoke-test only (no network / TDC needed)
    "synthetic_reg":                  ("synthetic_reg", "reg", "mae"),
    "synthetic_clf":                  ("synthetic_clf", "clf", "auroc"),
}
LOG_TARGETS = {"vdss_lombardo", "half_life_obach", "clearance_hepatocyte_az", "clearance_microsome_az"}

ATOMS = [5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53, -1]          # B C N O F Si P S Cl Br I other
DEGREES = [0, 1, 2, 3, 4, 5, -1]
CHARGES = [-1, 0, 1, -99]
NUMHS = [0, 1, 2, 3, 4, -1]
HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3,
       Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2, None]
CHIRAL = [Chem.ChiralType.CHI_UNSPECIFIED, Chem.ChiralType.CHI_TETRAHEDRAL_CW,
          Chem.ChiralType.CHI_TETRAHEDRAL_CCW, None]
BONDS = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
STEREO = [Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOE, None]
DESC_NAMES = ["MW", "LogP", "HBA", "HBD", "TPSA", "RotBonds", "RingCount", "ArRings"]


def _oh(x, choices):
    v = [0.0] * len(choices)
    v[choices.index(x) if x in choices[:-1] else len(choices) - 1] = 1.0
    return v


def atom_feat(a):
    return (_oh(a.GetAtomicNum(), ATOMS) + _oh(a.GetDegree(), DEGREES) +
            _oh(a.GetFormalCharge(), CHARGES) + _oh(a.GetTotalNumHs(), NUMHS) +
            _oh(a.GetHybridization(), HYB) + _oh(a.GetChiralTag(), CHIRAL) +
            [float(a.GetIsAromatic()), float(a.IsInRing()), a.GetMass() / 100.0])


def bond_feat(b):
    return (_oh(b.GetBondType(), BONDS) + _oh(b.GetStereo(), STEREO) +
            [float(b.GetIsConjugated()), float(b.IsInRing())])


def descriptors(mol):
    return [Descriptors.MolWt(mol), Crippen.MolLogP(mol), rdMolDescriptors.CalcNumHBA(mol),
            rdMolDescriptors.CalcNumHBD(mol), rdMolDescriptors.CalcTPSA(mol),
            rdMolDescriptors.CalcNumRotatableBonds(mol), rdMolDescriptors.CalcNumRings(mol),
            rdMolDescriptors.CalcNumAromaticRings(mol)]


_CACHE = {}


def featurize(smiles):
    """Returns (x, edge_index, edge_attr, raw_desc) or None. Cached per process."""
    if smiles in _CACHE:
        return _CACHE[smiles]
    out = None
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None and mol.GetNumAtoms() > 0:
        x = torch.tensor([atom_feat(a) for a in mol.GetAtoms()], dtype=torch.float)
        ei, ea = [], []
        for b in mol.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            f = bond_feat(b)
            ei += [[i, j], [j, i]]
            ea += [f, f]
        n_bf = len(BONDS) + len(STEREO) + 2
        if ei:
            ei = torch.tensor(ei, dtype=torch.long).t().contiguous()
            ea = torch.tensor(ea, dtype=torch.float)
        else:
            ei = torch.zeros((2, 0), dtype=torch.long)
            ea = torch.zeros((0, n_bf), dtype=torch.float)
        out = (x, ei, ea, np.array(descriptors(mol), dtype=np.float32))
    _CACHE[smiles] = out
    return out


EDGE_DIM = len(BONDS) + len(STEREO) + 2
NODE_DIM = len(ATOMS) + len(DEGREES) + len(CHARGES) + len(NUMHS) + len(HYB) + len(CHIRAL) + 3


class Split:
    pass


def _make_list(smiles, y, d_mean, d_std, y_mean, y_std, kind):
    out, raw = [], []
    for s, t in zip(smiles, y):
        f = featurize(s)
        if f is None:
            continue
        x, ei, ea, d = f
        d = np.clip((d - d_mean) / d_std, -5, 5)
        yy = (t - y_mean) / y_std if kind == "reg" else t
        out.append(Data(x=x, edge_index=ei, edge_attr=ea,
                        desc=torch.tensor(d, dtype=torch.float).unsqueeze(0),
                        y=torch.tensor([float(yy)], dtype=torch.float)))
        raw.append(d)
    return out, np.array(raw)


_GROUP = {}


def _tdc_frames(name, seed, root):
    from tdc.benchmark_group import admet_group
    if root not in _GROUP:
        _GROUP[root] = admet_group(path=root)
    group = _GROUP[root]
    bench = group.get(name)
    train, valid = group.get_train_valid_split(benchmark=bench["name"], split_type="default", seed=seed)
    return train, valid, bench["test"]


def _synthetic_frames(name, seed):
    rng = random.Random(0)
    frags = ["C", "CC", "CCC", "c1ccccc1", "c1ccncc1", "O", "N", "C(=O)O", "C(=O)N", "Cl", "F", "S", "C#N", "OC", "c1ccc2ccccc2c1"]
    seen, rows = set(), []
    while len(rows) < 700:
        n = rng.randint(2, 4)
        smi = "".join(rng.choice(frags) for _ in range(n))
        m = Chem.MolFromSmiles(smi)
        if m is None or smi in seen:
            continue
        seen.add(smi)
        rows.append((smi, Crippen.MolLogP(m) + 0.3 * rng.gauss(0, 1)))
    import pandas as pd
    df = pd.DataFrame(rows, columns=["Drug", "Y"])
    if name == "synthetic_clf":
        df["Y"] = (df["Y"] > df["Y"].median()).astype(float)
    test = df.iloc[:150].reset_index(drop=True)
    rest = df.iloc[150:].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    cut = int(0.8 * len(rest))
    return rest.iloc[:cut], rest.iloc[cut:], test


def build_split(key, seed, root="data"):
    tdc_name, kind, metric = TASKS[key]
    if key.startswith("synthetic"):
        tr, va, te = _synthetic_frames(key, seed)
    else:
        tr, va, te = _tdc_frames(tdc_name, seed, root)
    ys = {n: df["Y"].values.astype(float) for n, df in (("tr", tr), ("va", va), ("te", te))}
    if key in LOG_TARGETS:
        for n in ys:
            ys[n] = np.log10(np.clip(ys[n], 1e-6, None))
    if kind == "reg":
        y_mean, y_std = float(ys["tr"].mean()), float(ys["tr"].std() + 1e-8)
    else:
        y_mean, y_std = 0.0, 1.0
    # descriptor standardization from TRAIN molecules only
    tr_desc = np.array([featurize(s)[3] for s in tr["Drug"] if featurize(s) is not None])
    d_mean, d_std = tr_desc.mean(0), tr_desc.std(0) + 1e-6
    sp = Split()
    sp.train, sp.desc_train = _make_list(tr["Drug"], ys["tr"], d_mean, d_std, y_mean, y_std, kind)
    sp.valid, _ = _make_list(va["Drug"], ys["va"], d_mean, d_std, y_mean, y_std, kind)
    sp.test, _ = _make_list(te["Drug"], ys["te"], d_mean, d_std, y_mean, y_std, kind)
    sp.kind, sp.metric, sp.y_mean, sp.y_std, sp.key = kind, metric, y_mean, y_std, key
    return sp


def metric_value(pred, y, metric):
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    if metric == "mae":
        return float(np.mean(np.abs(pred - y)))
    if metric == "spearman":
        r = spearmanr(pred, y)[0]
        return float(r) if not np.isnan(r) else 0.0
    if len(np.unique(y)) < 2:
        return 0.5
    return float(roc_auc_score(y, pred) if metric == "auroc" else average_precision_score(y, pred))


def to_score(value, metric):
    """Higher is always better."""
    return -value if metric == "mae" else value
