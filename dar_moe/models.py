"""
models.py - backbone + 'mid' module variants.

Variants (all share backbone, head, hyper-parameters):
  plain       : no mid module
  dense_wide  : residual MLP, width (K+1)*e   -> parameter-matched to DAR / moe_res
  moe_legacy  : the OLD MoE (no residual, router sees pooled embedding only, 1-layer experts)
  moe_res     : top-k residual MoE, router on embedding only            (DAR minus everything new)
  dar         : full DAR-MoE = shared dense expert + descriptor-anchored router
                + annealed descriptor-space prior + learned scalar gate
  dar_noshared / dar_nodesc / dar_noprior / dar_nogate : single-component ablations
  dar_frozen     : DAR with NO learned router: experts chosen by nearest k-means centroid in descriptor space
  dar_frozenrand : DAR with a frozen RANDOM router (control: is the chemistry in the routing doing anything?)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GINEConv, global_mean_pool


def mlp(i, e, o, p):
    return nn.Sequential(nn.Linear(i, e), nn.ReLU(), nn.Dropout(p), nn.Linear(e, o))


class Identity(nn.Module):
    def forward(self, h, d):
        return h, h.new_zeros(()), {}


class DenseWide(nn.Module):
    def __init__(self, h, width, p):
        super().__init__()
        self.f = mlp(h, width, h, p)

    def forward(self, h, d):
        return h + self.f(h), h.new_zeros(()), {}


class MoELegacy(nn.Module):
    """Reproduces the old MoELayer: gate(h) -> top-k softmax weights, 1-layer ReLU experts, no residual."""
    def __init__(self, h, K, top_k):
        super().__init__()
        self.K, self.top_k = K, top_k
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(h, h), nn.ReLU()) for _ in range(K)])
        self.gate = nn.Linear(h, K)

    def forward(self, h, d):
        logits = self.gate(h)
        tv, ti = torch.topk(logits, self.top_k, dim=-1)
        w = torch.zeros_like(logits).scatter_(1, ti, F.softmax(tv, dim=-1))
        load = w.mean(0)
        aux = 0.01 * self.K * (load * load).sum()
        out = (w.unsqueeze(-1) * torch.stack([e(h) for e in self.experts], 1)).sum(1)
        return out, aux, {"w": w}


class DARMoE(nn.Module):
    def __init__(self, h, desc_dim, K, top_k, e_hidden, p, use_shared=True, use_desc=True,
                 use_prior=True, use_gate=True, bal_w=0.01, prior_w=0.1, alpha_w=0.01, anneal_epochs=40):
        super().__init__()
        self.K, self.top_k = K, top_k
        self.use_shared, self.use_desc, self.use_prior, self.use_gate = use_shared, use_desc, use_prior, use_gate
        self.bal_w, self.prior_w, self.alpha_w, self.anneal_epochs = bal_w, prior_w, alpha_w, anneal_epochs
        self.experts = nn.ModuleList([mlp(h, e_hidden, h, p) for _ in range(K)])
        self.shared = mlp(h, e_hidden, h, p) if use_shared else None
        zin = h + (desc_dim if use_desc else 0)
        self.router = nn.Linear(zin, K)
        self.gate = nn.Linear(zin, 1) if use_gate else None
        self.register_buffer("centroids", torch.zeros(K, desc_dim))
        self.register_buffer("tau", torch.ones(()))
        self.prior_lambda = prior_w

    def set_prior(self, desc_train):
        """k-means in standardized descriptor space (train molecules only) -> fixed prior over experts."""
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=self.K, n_init=5, random_state=0).fit(desc_train)
        c = torch.tensor(km.cluster_centers_, dtype=torch.float)
        d2 = ((torch.tensor(desc_train, dtype=torch.float)[:, None, :] - c[None]) ** 2).sum(-1).min(1).values
        self.centroids.copy_(c)
        self.tau.copy_(d2.median().clamp_min(1e-3))

    def set_epoch(self, epoch):
        self.prior_lambda = self.prior_w * max(0.0, 1.0 - epoch / float(self.anneal_epochs))

    def forward(self, h, d):
        z = torch.cat([h, d], -1) if self.use_desc else h
        logits = self.router(z)
        probs = F.softmax(logits, -1)
        tv, ti = torch.topk(logits, self.top_k, dim=-1)
        w = torch.zeros_like(logits).scatter_(1, ti, F.softmax(tv, -1))
        sparse = (w.unsqueeze(-1) * torch.stack([e(h) for e in self.experts], 1)).sum(1)
        alpha = torch.sigmoid(self.gate(z)) if self.use_gate else h.new_ones(h.size(0), 1)
        out = h + (self.shared(h) if self.use_shared else 0.0) + alpha * sparse
        # switch-style balance: K * sum(f_i * P_i)
        f = (w > 0).float().mean(0) / self.top_k
        aux = self.bal_w * self.K * (f * probs.mean(0)).sum()
        if self.use_prior and self.training and self.prior_lambda > 0:
            d2 = ((d[:, None, :] - self.centroids[None]) ** 2).sum(-1)
            prior = F.softmax(-d2 / self.tau, -1)
            kl = (prior * (torch.log(prior + 1e-8) - F.log_softmax(logits, -1))).sum(-1).mean()
            aux = aux + self.prior_lambda * kl
        if self.use_gate:
            aux = aux + self.alpha_w * alpha.mean()
        return out, aux, {"w": w, "alpha": alpha}


class DARFrozen(DARMoE):
    """DAR with a frozen router. Everything else (shared expert, learned scalar gate, residual) is identical to DAR.
    mode='centroid': route by distance to fixed k-means centroids in standardized descriptor space (no router weights used).
    mode='random'  : route with a frozen randomly-initialised linear router on [h || desc] (control).
    No balance loss and no KL prior (the router cannot be trained, so neither has anything to act on); only the
    scalar-gate L1 penalty remains, as in DAR."""
    def __init__(self, h, desc_dim, K, top_k, e_hidden, p, mode="centroid", **kw):
        kw.pop("use_prior", None)
        super().__init__(h, desc_dim, K, top_k, e_hidden, p, use_prior=True, **kw)  # use_prior=True so train.py calls set_prior
        assert mode in ("centroid", "random")
        self.mode = mode
        for prm in self.router.parameters():
            prm.requires_grad_(False)

    def set_epoch(self, epoch):
        pass  # no prior annealing: there is no prior loss

    def forward(self, h, d):
        z = torch.cat([h, d], -1)
        if self.mode == "centroid":
            d2 = ((d[:, None, :] - self.centroids[None]) ** 2).sum(-1)
            logits = -d2 / self.tau
        else:
            logits = self.router(z)
        tv, ti = torch.topk(logits, self.top_k, dim=-1)
        w = torch.zeros_like(logits).scatter_(1, ti, F.softmax(tv, -1))
        sparse = (w.unsqueeze(-1) * torch.stack([e(h) for e in self.experts], 1)).sum(1)
        alpha = torch.sigmoid(self.gate(z))
        out = h + self.shared(h) + alpha * sparse
        aux = self.alpha_w * alpha.mean()
        return out, aux, {"w": w, "alpha": alpha}


VARIANTS = ["plain", "dense_wide", "moe_legacy", "moe_res", "dar",
            "dar_noshared", "dar_nodesc", "dar_noprior", "dar_nogate",
            "dar_frozen", "dar_frozenrand"]


def make_mid(variant, h, desc_dim, K, top_k, p):
    e = h
    if variant == "plain":
        return Identity()
    if variant == "dense_wide":
        return DenseWide(h, (K + 1) * e, p)
    if variant == "moe_legacy":
        return MoELegacy(h, K, top_k)
    if variant == "dar_frozen":
        return DARFrozen(h, desc_dim, K, top_k, e, p, mode="centroid")
    if variant == "dar_frozenrand":
        return DARFrozen(h, desc_dim, K, top_k, e, p, mode="random")
    flags = {"moe_res": dict(use_shared=False, use_desc=False, use_prior=False, use_gate=False),
             "dar": dict(),
             "dar_noshared": dict(use_shared=False),
             "dar_nodesc": dict(use_desc=False),
             "dar_noprior": dict(use_prior=False),
             "dar_nogate": dict(use_gate=False)}[variant]
    return DARMoE(h, desc_dim, K, top_k, e, p, **flags)


class Net(nn.Module):
    def __init__(self, variant, in_dim, edge_dim, desc_dim, hidden=256, layers=3, dropout=0.1,
                 K=8, top_k=2, backbone="gcn"):
        super().__init__()
        self.backbone, self.dropout = backbone, dropout
        self.inp = nn.Linear(in_dim, hidden) if backbone == "gine" else None
        self.convs, self.bns = nn.ModuleList(), nn.ModuleList()
        for i in range(layers):
            if backbone == "gcn":
                self.convs.append(GCNConv(in_dim if i == 0 else hidden, hidden))
            else:
                self.convs.append(GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                                         nn.Linear(hidden, hidden)), edge_dim=edge_dim))
            self.bns.append(nn.BatchNorm1d(hidden))
        self.mid = make_mid(variant, hidden, desc_dim, K, top_k, dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, data):
        x = self.inp(data.x) if self.inp is not None else data.x
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, data.edge_index) if self.backbone == "gcn" else conv(x, data.edge_index, data.edge_attr)
            if x.size(0) > 1:
                x = bn(x)
            x = F.dropout(F.relu(x), self.dropout, self.training)
        h = global_mean_pool(x, data.batch)
        h, aux, info = self.mid(h, data.desc)
        return self.head(h).squeeze(-1), aux, info
