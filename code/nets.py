"""Networks, difficulty score, resampling, inner cross-validation and resumable jobs.

Sections: utilities | data | folds | difficulty | allocation | model | baselines | thresholds | metrics | jobs.
Every job writes one JSON file (settings, metrics, diagnostics) and one NPZ file (scores of the final model on the test fold, held-out scores of the inner
models, scores of the inner models on the test fold, parameters of all classifier heads). A finished job is never repeated."""
import os, re, io, sys, json, math, time, glob, hashlib, traceback, warnings
from dataclasses import dataclass, field, asdict, replace
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, ParameterGrid
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings('ignore', category=UserWarning)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =============================================================================================
# utilities
# =============================================================================================

def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def stable_hash(obj, n=10):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=_json_default).encode()).hexdigest()[:n]


def safe_name(s):
    return re.sub(r'[^A-Za-z0-9_.+=-]+', '_', str(s))


def atomic_write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(obj, f, default=_json_default)
    os.replace(tmp, path)


def atomic_save_npz(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.tmp{os.getpid()}.npz'
    with open(tmp, 'wb') as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


# =============================================================================================
# data
# =============================================================================================

def _binarise(y_raw):
    y_raw = np.asarray([str(v).strip() for v in y_raw])
    vals, counts = np.unique(y_raw, return_counts=True)
    if len(vals) != 2:
        raise ValueError(f'expected 2 classes, got {len(vals)}')
    low = [v.lower() for v in vals]
    pos = vals[low.index('positive')] if 'positive' in low else vals[np.argmin(counts)]
    return (y_raw == pos).astype(int)


def load_keel_rbccr(path):
    """KEEL .dat loader that mirrors the RB-CCR repository (datasets.py): '@' header lines skipped,
    '?' as missing, rows with missing values dropped, a feature column kept numeric if its first value
    parses as a float and label-encoded otherwise. Label 1 = minority ('positive')."""
    with open(path, encoding='utf-8', errors='ignore') as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith('@') and not ln.lstrip().startswith('%')]
    df = pd.read_csv(io.StringIO(''.join(lines)), header=None, na_values='?', skipinitialspace=True)
    df = df.dropna()
    X_raw, y_raw = df.iloc[:, :-1].values, df.iloc[:, -1].values
    cols = []
    for i in range(X_raw.shape[1]):
        try:
            float(X_raw[0, i])
            cols.append(X_raw[:, i].astype(float))
        except (TypeError, ValueError):
            cols.append(LabelEncoder().fit_transform(X_raw[:, i].astype(str)).astype(float))
    return np.column_stack(cols).astype(float), _binarise(y_raw)


def load_keel_folder(folder, style='rbccr', names=None):
    files = sorted(f for f in glob.glob(os.path.join(folder, '*.dat'))
                   if not re.search(r'-\d+-\d+(tra|tst)\.dat$', os.path.basename(f)))
    out = {}
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        if names is not None and name not in names:
            continue
        try:
            out[name] = (load_keel_rbccr if style == 'rbccr' else load_keel_onehot)(f)
        except Exception as e:
            print(f'skipping {name}: {e}')
    return out


# =============================================================================================
# folds and preprocessing
# =============================================================================================

def make_folds(y, n_repeats=5, seed=42):
    """5x2 CV exactly as in the RB-CCR repository: StratifiedKFold(2, shuffle=True, random_state=seed+i)."""
    folds = []
    for i in range(n_repeats):
        skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed + i)
        folds.extend((tr, te) for tr, te in skf.split(np.zeros(len(y)), y))
    return folds


def preprocess(Xtr, Xte):
    imp = SimpleImputer(strategy='median').fit(Xtr)
    sc = StandardScaler().fit(imp.transform(Xtr))
    return sc.transform(imp.transform(Xtr)), sc.transform(imp.transform(Xte))


# =============================================================================================
# difficulty (Section 3.1 of the article)
# =============================================================================================

@dataclass
class DifficultyConfig:
    gamma_mode: str = 'shared'
    k_nn: int = 7
    gamma_scale: float = 1.0
    prior: str = 'balanced'
    ns_k: int = 5
    density_q: float = 0.01
    max_ref: int = 20000
    chunk: int = 2048
    seed: int = 0


def median_knn_dist(R, k, chunk=2048):
    n = len(R)
    k = min(k, n - 1)
    if k < 1:
        return None
    vals = []
    for s in range(0, n, chunk):
        d = torch.cdist(R[s:s + chunk], R)
        rows = torch.arange(d.shape[0], device=R.device)
        d[rows, rows + s] = float('inf')
        vals.append(d.topk(k, largest=False).values[:, -1])
    return max(torch.cat(vals).median().item(), 1e-6)


def ns_types(X, y, k=5):
    """Napierala & Stefanowski (2016) types as integer codes 0..3 (safe, borderline, rare, outlier)."""
    nn_ = NearestNeighbors(n_neighbors=min(k + 1, len(X))).fit(X)
    ind = nn_.kneighbors(X, return_distance=False)
    out = np.empty(len(X), dtype=np.int8)
    for i in range(len(X)):
        nb = ind[i][ind[i] != i][:k]
        r = (y[nb] == y[i]).mean() if len(nb) else 0.0
        out[i] = 0 if r >= 0.8 else 1 if r >= 0.4 else 2 if r > 0 else 3
    return out


class DifficultyModel:
    def __init__(self, cfg=None):
        self.cfg = cfg or DifficultyConfig()

    def fit(self, X, y):
        c = self.cfg
        rng = np.random.default_rng(c.seed)
        y = np.asarray(y).astype(int)
        Xt = torch.as_tensor(X, dtype=torch.float32, device=DEVICE)
        N, self.d = Xt.shape
        self.R, self.pos = {}, {}
        for cl in (0, 1):
            idx = np.where(y == cl)[0]
            if len(idx) > c.max_ref:
                idx = np.sort(rng.choice(idx, c.max_ref, replace=False))
            pos = np.full(N, -1, dtype=np.int64)
            pos[idx] = np.arange(len(idx))
            self.R[cl], self.pos[cl] = Xt[idx], torch.as_tensor(pos, device=DEVICE)
        g = {cl: median_knn_dist(self.R[cl], c.k_nn, c.chunk) for cl in (0, 1)}
        g = {cl: (g[cl] if g[cl] is not None else (g[1 - cl] or 1.0)) for cl in (0, 1)}
        if c.gamma_mode == 'shared':
            gs = math.sqrt(g[0] * g[1]) * c.gamma_scale
            self.gamma = {0: gs, 1: gs}
        else:
            self.gamma = {cl: g[cl] * c.gamma_scale for cl in (0, 1)}
        n = {cl: int((y == cl).sum()) for cl in (0, 1)}
        self.logprior = {cl: (math.log(0.5) if c.prior == 'balanced' else math.log(n[cl] / N)) for cl in (0, 1)}
        m, logmix = self._margin(Xt, loo=True)
        self.m_train, self.logmix_train = m.cpu().numpy(), logmix.cpu().numpy()
        self.boundary_train = 1.0 - np.abs(self.m_train)
        self.delta_tilde = 1.0 - np.clip(self.m_train, 0.0, None)
        self.ns_type = ns_types(X, y, c.ns_k)
        thr = np.quantile(self.logmix_train, c.density_q) if c.density_q > 0 else -np.inf
        self.low_density = self.logmix_train < thr
        return self

    def _logdens(self, Q, cl, loo):
        R, g = self.R[cl], self.gamma[cl]
        out = []
        for s in range(0, len(Q), self.cfg.chunk):
            q = Q[s:s + self.cfg.chunk]
            e = -(torch.cdist(q, R) ** 2) / g ** 2
            n_eff = torch.full((len(q),), float(len(R)), device=Q.device)
            if loo:
                sp = self.pos[cl][s:s + len(q)]
                rows = (sp >= 0).nonzero(as_tuple=True)[0]
                e[rows, sp[rows]] = -float('inf')
                n_eff[rows] -= 1
            out.append(torch.logsumexp(e, dim=1) - torch.log(n_eff.clamp(min=1)) - self.d * math.log(g))
        return torch.cat(out)

    @torch.no_grad()
    def _margin(self, Xt, loo):
        a = self.logprior[1] + self._logdens(Xt, 1, loo)
        b = self.logprior[0] + self._logdens(Xt, 0, loo)
        return torch.nan_to_num(torch.tanh((a - b) / 2), nan=0.0), torch.logaddexp(a, b)

    def margin(self, X):
        return self._margin(torch.as_tensor(X, dtype=torch.float32, device=DEVICE), loo=False)[0].cpu().numpy()


@dataclass
class DiffArrays:
    """What the trainer needs from the difficulty model (training objects only)."""
    m_train: np.ndarray
    delta_tilde: np.ndarray
    boundary_train: np.ndarray
    ns_type: np.ndarray
    low_density: np.ndarray

    @classmethod
    def from_model(cls, dm):
        return cls(dm.m_train, dm.delta_tilde, dm.boundary_train, dm.ns_type, dm.low_density)

    def allocation_weights(self, y, power=1.0, floor=0.05, outlier_policy='floor', ns_gate=False):
        idx = np.where(np.asarray(y) == 1)[0]
        w = np.maximum(self.delta_tilde[idx] ** power, floor)
        out = self.low_density[idx] | ((self.ns_type[idx] == 3) if ns_gate else False)
        if outlier_policy == 'floor':
            w[out] = floor
        elif outlier_policy == 'drop':
            w[out] = 0.0
        return w, out


@dataclass
class FoldData:
    dataset: str
    fold: int
    Xtr: np.ndarray
    ytr: np.ndarray
    Xte: np.ndarray
    yte: np.ndarray
    diff: DiffArrays
    m_test: np.ndarray
    t_difficulty: float


def compute_fold(dataset, fold, X, y, tr, te, diff_cfg):
    Xtr, Xte = preprocess(X[tr], X[te])
    t0 = time.time()
    dm = DifficultyModel(replace(diff_cfg, seed=diff_cfg.seed + fold)).fit(Xtr, y[tr])
    m_test = dm.margin(Xte)
    return FoldData(dataset, fold, Xtr, y[tr], Xte, y[te], DiffArrays.from_model(dm), m_test, time.time() - t0)


def fold_cache_path(root, dataset, fold, diff_cfg):
    return os.path.join(root, 'cache', safe_name(dataset), f'fold{fold:02d}_{stable_hash(asdict(diff_cfg))}.npz')


def save_fold(path, fd):
    d = fd.diff
    atomic_save_npz(path, Xtr=fd.Xtr, ytr=fd.ytr, Xte=fd.Xte, yte=fd.yte, m_train=d.m_train,
                    delta_tilde=d.delta_tilde, boundary_train=d.boundary_train, ns_type=d.ns_type,
                    low_density=d.low_density, m_test=fd.m_test,
                    meta=np.array(json.dumps(dict(dataset=fd.dataset, fold=fd.fold, t_difficulty=fd.t_difficulty))))


def load_fold(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z['meta']))
    diff = DiffArrays(z['m_train'], z['delta_tilde'], z['boundary_train'], z['ns_type'], z['low_density'])
    return FoldData(meta['dataset'], meta['fold'], z['Xtr'], z['ytr'], z['Xte'], z['yte'], diff, z['m_test'],
                    meta['t_difficulty'])

# =============================================================================================
# cardinality (Eq. 2 of the article)
# =============================================================================================

def allocation_probs(w, alpha=0.0, mode='delta', rng=None):
    """Continuous allocation: share q_i of the budget for every minority object (sums to 1), same orderings as
    allocate_budget but without rounding."""
    n = len(w)
    if n == 0:
        return np.zeros(0)
    ww = np.asarray(w, dtype=float).copy()
    if mode == 'shuffled':
        ww = (rng or np.random.default_rng(0)).permutation(ww)
    elif mode == 'reverse':
        order = np.argsort(ww, kind='stable')
        rev = np.empty_like(ww)
        rev[order] = np.sort(ww)[::-1]
        ww = rev
    if mode == 'uniform' or ww.sum() <= 0:
        return np.full(n, 1.0 / n)
    return alpha / n + (1 - alpha) * ww / ww.sum()


def knn_majority_share(X, y, k=5):
    """Share of majority objects among the k nearest neighbours of every object (the object itself excluded)."""
    y = np.asarray(y).astype(int)
    kk = int(min(k, len(y) - 1))
    if kk < 1:
        return np.ones(len(y))
    nb = NearestNeighbors(n_neighbors=kk + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]
    return (y[nb] == 0).mean(1)


def allocate_budget(w, G, alpha=0.0, mode='delta', rng=None):
    n = len(w)
    if G <= 0 or n == 0:
        return np.zeros(n, dtype=int)
    ww = np.asarray(w, dtype=float).copy()
    if mode == 'shuffled':
        ww = (rng or np.random.default_rng(0)).permutation(ww)
    elif mode == 'reverse':              # same weight values, opposite ordering (largest weight to the easiest object)
        order = np.argsort(ww, kind='stable')
        rev = np.empty_like(ww)
        rev[order] = np.sort(ww)[::-1]
        ww = rev
    if mode == 'uniform' or ww.sum() <= 0:
        q = np.full(n, 1.0 / n)
    else:
        q = alpha / n + (1 - alpha) * ww / ww.sum()
    raw = G * q
    k = np.floor(raw).astype(int)
    rem = int(G - k.sum())
    if rem > 0:
        k[np.argsort(-(raw - k), kind='stable')[:rem]] += 1
    return k

# =============================================================================================
# model 
# =============================================================================================

@dataclass
class TrainConfig:
    variant: str = 'mvgen'        # plain | wbce | supcon_wbce | iwbce | gauss | zsmote | zborder | mvgen | focal | la | ldam | cb
    gen_mode: str = 'adv'         # coop | data | adv
    alloc: str = 'delta'          # delta | uniform | shuffled | reverse
    alpha_uniform: float = 0.0
    weight_power: float = 1.0
    w_floor: float = 0.05
    outlier_policy: str = 'floor'
    ns_outlier_gate: bool = False
    balance: float = 1.0
    m_per_draw: int = 4
    h_dim: int = 64
    z_dim: int = 32
    hidden: int = 128
    noise_dim: int = 8
    dropout: float = 0.1
    batch: int = 128
    epochs: int = 100
    min_steps: int = 300
    max_steps: int = 3000
    lr: float = 1e-3
    weight_decay: float = 1e-4
    lam_cls: float = 1.0
    lam_sep: float = 0.5
    lam_div: float = 1.0
    lam_spread: float = 1.0
    lam_anchor: float = 0.1
    lam_adv: float = 0.5
    temperature: float = 0.1
    tau: float = 0.3
    s_lo: float = 0.01
    s_hi: float = 0.10
    spread_sign: int = 1          # +1: harder -> wider, -1: harder -> narrower, 0: same radius for all
    spread_cap: str = 'none'      # none | target (offset length <= cap_factor * target radius) | enemy (also <= kappa * nearest-majority distance)
    cap_factor: float = 1.5
    enemy_kappa: float = 0.5
    type_on: tuple = (1, 1, 1, 1)  # generate around safe / borderline / rare / outlier minority objects (Saez et al. 2016)
    type_spread: tuple = ()        # per-type target spread (same order); () -> spread_target(delta~)
    mmd_bandwidths: tuple = (0.5, 1.0, 2.0)
    interp_beta: float = 0.5
    vote_K: int = 16
    # loss-based network baselines: focal (Lin et al. 2017), logit adjustment (Menon et al. 2021),
    # LDAM-DRW (Cao et al. 2019), class-balanced weights (Cui et al. 2019); defaults of the original papers
    focal_gamma: float = 2.0
    la_tau: float = 1.0
    ldam_max_m: float = 0.5
    ldam_s: float = 30.0
    drw_start: float = 0.8
    drw_beta: float = 0.9999
    cb_beta: float = 0.9999
    # allocation without rounding, divisor of the loss, head
    alloc_round: str = 'lr'               # lr: integer k by largest remainder | none: draw objects with probability prop. to w
    batch_round: str = 'ceil'             # ceil: M = ceil(|B|G/(Nm)) | stochastic: E[M] = |B|G/(Nm) exactly
    difficulty_source: str = 'potential'  # potential: delta~ | knn: share of majority objects among the knn_k neighbours
    knn_k: int = 5
    loss_norm: str = 'weights'            # weights: divide by the sum of weights in the batch | fixed: by its expectation (Prop. 1)
    head_scale: float = 0.0               # s > 0: the head is s * cos(a, z) without a bias, so the score bounds are sigma(-s) and sigma(s) in every model
    embed_norm: bool = True               # False: the classifier acts on the projector output without unit-length normalisation
    seed: int = 0


DOUBLE_SCORES = os.environ.get('SCORES_DOUBLE') == '1'      # scores of all networks in double precision (all runs after the first two blocks)
HEADS = []        # (bias, norm of the weight vector) of every fitted linear head, in fitting order
GEN_VARIANTS = {'iwbce', 'gauss', 'zsmote', 'zborder', 'mvgen'}
LOSS_VARIANTS = {'focal', 'la', 'ldam', 'cb'}


def class_balanced_weights(n0, n1, beta):
    """Inverse effective number of samples (Cui et al. 2019), normalised to sum to the number of classes."""
    e = np.array([(1 - beta ** max(n0, 1)) / (1 - beta), (1 - beta ** max(n1, 1)) / (1 - beta)])
    w = 1.0 / e
    return 2 * w / w.sum()


def mlp(d_in, hidden, d_out, dropout=0.0, n_hidden=2):
    layers, d = [], d_in
    for _ in range(n_hidden):
        layers += [nn.Linear(d, hidden), nn.ReLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
        d = hidden
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class MVNet(nn.Module):
    def __init__(self, d_in, c):
        super().__init__()
        self.enc = mlp(d_in, c.hidden, c.h_dim, c.dropout)
        self.proj = mlp(c.h_dim, c.hidden, c.z_dim, n_hidden=1)
        self.gen = mlp(c.h_dim + 1 + c.noise_dim, c.hidden, c.z_dim, n_hidden=2)
        with torch.no_grad():
            self.gen[-1].weight.mul_(0.1); self.gen[-1].bias.zero_()
        self.clf = nn.Linear(c.z_dim, 1)
        self.noise_dim = c.noise_dim
        self.embed_norm = c.embed_norm

    def norm(self, v):
        return F.normalize(v, dim=-1) if self.embed_norm else v

    def embed(self, x):
        h = self.enc(x)
        return h, self.norm(self.proj(h))

    def offsets(self, h, m, k):
        M = h.shape[0]
        eps = torch.randn(M, k, self.noise_dim, device=h.device)
        inp = torch.cat([h.unsqueeze(1).expand(M, k, h.shape[1]), m.view(M, 1, 1).expand(M, k, 1), eps], dim=-1)
        return self.gen(inp)

    def logit(self, z):
        return self.clf(z).squeeze(-1)


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grad_reverse(x, lam):
    return _GradReverse.apply(x, lam)


def supcon_loss(z, labels, temperature=0.1):
    n = len(z)
    sim = z @ z.T / temperature
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -float('inf'))
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    npos = pos.sum(1)
    valid = npos > 0
    if not valid.any():
        return z.new_zeros(())
    return -(log_prob.masked_fill(~pos, 0.0).sum(1)[valid] / npos[valid]).mean()


def diversity_loss(off, tau):
    M, m, _ = off.shape
    if m < 2:
        return off.new_zeros(())
    u = F.normalize(off, dim=-1, eps=1e-8)
    cos = u @ u.transpose(1, 2)
    mask = ~torch.eye(m, dtype=torch.bool, device=off.device)
    return F.relu(cos[:, mask] - tau).mean()


def mmd_rbf(a, b, bandwidths):
    def k(x, y):
        d2 = torch.cdist(x, y) ** 2
        return sum(torch.exp(-d2 / (2 * s * s)) for s in bandwidths)
    return k(a, a).mean() + k(b, b).mean() - 2 * k(a, b).mean()


def spread_target(dt, c):
    if c.spread_sign > 0:
        return c.s_lo + dt * (c.s_hi - c.s_lo)
    if c.spread_sign < 0:
        return c.s_hi - dt * (c.s_hi - c.s_lo)
    return torch.full_like(dt, (c.s_lo + c.s_hi) / 2) if torch.is_tensor(dt) else (c.s_lo + c.s_hi) / 2


class MVGenClassifier:
    def __init__(self, cfg):
        self.cfg = cfg
        self.history = []
        self.hook, self.hook_steps = None, ()          # optional callback hook(self, step) during training, used by trajectories.py

    def _logit(self, z):
        """Linear head; LDAM uses the cosine form s * cos(w, z) of Cao et al. (no bias)."""
        if self.cfg.variant == 'ldam':
            return self.cfg.ldam_s * (z @ F.normalize(self.net.clf.weight, dim=-1).t()).squeeze(-1)
        if self.cfg.head_scale > 0:
            return self.cfg.head_scale * (z @ F.normalize(self.net.clf.weight, dim=-1).t()).squeeze(-1)
        return self.net.logit(z)

    def _mv_offsets(self, h, m, k, t, enemy_d=None):
        """Generator offsets, optionally with a hard cap on their length: o = u * cap * tanh(|o_raw| / cap),
        which is the identity for short offsets and never exceeds the cap."""
        o = self.net.offsets(h, m, k)
        c = self.cfg
        if c.spread_cap == 'none':
            return o
        cap = c.cap_factor * torch.as_tensor(t, dtype=o.dtype, device=o.device).sqrt()
        if c.spread_cap == 'enemy' and enemy_d is not None:
            cap = torch.minimum(cap, c.enemy_kappa * enemy_d)
        cap = cap.clamp(min=1e-4).view(-1, 1, 1)
        n = o.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return o / n * cap * torch.tanh(n / cap)

    def _offsets(self, hd, zd, md, td, di_t, zb, yb):
        c, v = self.cfg, self.cfg.variant
        M, D = zd.shape
        m = c.m_per_draw
        enemy_d = None
        if c.spread_cap == 'enemy' and v in ('mvgen', 'gauss'):
            ze = zb[yb == 0].detach()
            if len(ze):
                enemy_d = torch.cdist(zd.detach(), ze).min(1).values
        if v == 'mvgen':
            return self._mv_offsets(hd if c.gen_mode == 'coop' else hd.detach(), md, m, td, enemy_d)
        base = zd.detach().unsqueeze(1)
        if v == 'iwbce':
            return torch.zeros(M, m, D, device=DEVICE)
        if v == 'gauss':
            r = td.sqrt() if enemy_d is None else torch.minimum(td.sqrt(), c.enemy_kappa * enemy_d)
            return F.normalize(torch.randn(M, m, D, device=DEVICE), dim=-1) * r.view(M, 1, 1)
        if v == 'zsmote':
            with torch.no_grad():
                _, zall = self.net.embed(self.Xmin)
            if len(zall) < 2:
                return torch.zeros(M, m, D, device=DEVICE)
            dist = torch.cdist(base.squeeze(1), zall)
            dist[torch.arange(M, device=DEVICE), di_t] = float('inf')
            kk = min(5, len(zall) - 1)
            pick = dist.topk(kk, largest=False).indices.gather(1, torch.randint(kk, (M, m), device=DEVICE))
            return torch.rand(M, m, 1, device=DEVICE) * (zall[pick] - base)
        if v == 'zborder':
            ze = zb[yb == 0].detach()
            if len(ze) == 0:
                return torch.zeros(M, m, D, device=DEVICE)
            kk = min(5, len(ze))
            pick = torch.cdist(base.squeeze(1), ze).topk(kk, largest=False).indices.gather(
                1, torch.randint(kk, (M, m), device=DEVICE))
            return torch.rand(M, m, 1, device=DEVICE) * c.interp_beta * (ze[pick] - base)
        raise ValueError(v)

    def fit(self, X, y, diff=None):
        c, v = self.cfg, self.cfg.variant
        torch.manual_seed(c.seed)
        rng = np.random.default_rng(c.seed)
        y = np.asarray(y).astype(int)
        Xt = torch.as_tensor(X, dtype=torch.float32, device=DEVICE)
        yt = torch.as_tensor(y, dtype=torch.float32, device=DEVICE)
        N, d = Xt.shape
        n1 = int(y.sum()); n0 = N - n1
        self.net = MVNet(d, c).to(DEVICE)
        opt = torch.optim.AdamW(self.net.parameters(), lr=c.lr, weight_decay=c.weight_decay)
        use_cw = v in ('wbce', 'supcon_wbce', 'focal', 'cb')
        use_sep = v not in ('plain', 'wbce', 'iwloss') and v not in LOSS_VARIANTS and c.lam_sep > 0
        cw = torch.tensor([N / (2 * max(n0, 1)), N / (2 * max(n1, 1))], device=DEVICE)
        if v == 'cb':
            cw = torch.tensor(class_balanced_weights(n0, n1, c.cb_beta), dtype=torch.float32, device=DEVICE)
        cw_drw = (torch.tensor(class_balanced_weights(n0, n1, c.drw_beta), dtype=torch.float32, device=DEVICE)
                  if v == 'ldam' else None)
        la_shift = c.la_tau * math.log(max(n1, 1) / max(n0, 1)) if v == 'la' else 0.0
        if v == 'ldam':
            mm = np.array([max(n0, 1), max(n1, 1)], dtype=float) ** -0.25
            ldam_m = torch.tensor(c.ldam_max_m * mm / mm.max(), dtype=torch.float32, device=DEVICE)
        M, xM = 0, 0.0
        self.k_alloc = None
        self.obj_w = None
        if v in GEN_VARIANTS or v == 'iwloss':
            if diff is None:
                raise ValueError('generation variants need difficulty arrays')
            self.idx_min = np.where(y == 1)[0]
            w, self.outlier_mask = diff.allocation_weights(y, c.weight_power, c.w_floor, c.outlier_policy, c.ns_outlier_gate)
            if c.difficulty_source == 'knn':
                w = np.maximum(knn_majority_share(X, y, c.knn_k)[self.idx_min] ** c.weight_power, c.w_floor)
                self.outlier_mask = np.zeros(len(w), dtype=bool)
            G = max(int(round(c.balance * n0)) - n1, 0)
            ty = np.asarray(diff.ns_type)[self.idx_min].astype(int)
            on = np.asarray(c.type_on, dtype=bool)[ty]
            self.type_fallback = not on.any()      # none of the chosen types in this training set: use all objects

            def _alloc(ww):
                if c.alloc == 'reverse_gate':          # reversed among the objects that are not gated
                    keep = ~self.outlier_mask; ww = np.asarray(ww, dtype=float).copy(); sub = ww[keep]; r_ = np.empty_like(sub)
                    r_[np.argsort(sub, kind='stable')] = np.sort(sub)[::-1]; ww[keep] = r_
                    return G * allocation_probs(ww, c.alpha_uniform, 'delta', rng)
                if c.alloc_round == 'none':
                    return G * allocation_probs(ww, c.alpha_uniform, c.alloc, rng)
                return allocate_budget(ww, G, c.alpha_uniform, c.alloc, rng)
            if on.all() or self.type_fallback:
                self.k_alloc = _alloc(w)
            else:                                   # the whole budget goes to objects of the chosen types
                self.k_alloc = np.zeros(len(w), dtype=float if c.alloc_round == 'none' else int)
                self.k_alloc[on] = _alloc(w[on])
            if v == 'iwloss':                       # same multiplicities as loss weights 1 + k_i, no added points
                ow = np.ones(N, dtype=np.float32)
                ow[self.idx_min] += np.asarray(self.k_alloc, dtype=np.float32)
                self.obj_w = torch.as_tensor(ow, device=DEVICE)
            elif self.k_alloc.sum() > 0:
                p_draw = np.asarray(self.k_alloc, dtype=float) / float(np.sum(self.k_alloc))
                if c.batch_round == 'stochastic':
                    xM = min(c.batch, N) * G / (N * c.m_per_draw)
                    M = 1
                else:
                    M = int(math.ceil(c.batch * G / (N * c.m_per_draw)))
            self.Xmin = Xt[self.idx_min]
            self.dt_min = torch.as_tensor(diff.delta_tilde[self.idx_min], dtype=torch.float32, device=DEVICE)
            self.m_min = torch.as_tensor(diff.m_train[self.idx_min], dtype=torch.float32, device=DEVICE)
            if c.type_spread:
                self.t_min = torch.as_tensor(np.asarray(c.type_spread, dtype=np.float32)[ty], device=DEVICE)
            else:
                self.t_min = spread_target(self.dt_min, c)
        self.boundary_train = None if diff is None else diff.boundary_train
        steps = int(np.clip(c.epochs * math.ceil(N / c.batch), c.min_steps, c.max_steps))
        drw_step = int(c.drw_start * steps)
        B = min(c.batch, N)
        order, ptr = rng.permutation(N), 0
        # expected sum of weights of one batch: |B| for class weights with mean one, |B|(N + G)/N = 2|B|N0/N for 1 + k_i
        fixed_den = B * (1.0 if v not in ('iwloss',) and v not in GEN_VARIANTS else (N + max(n0 - n1, 0)) / N)
        self.net.train()
        zero = torch.zeros((), device=DEVICE)
        self.n_points = 0
        for step in range(steps):
            if ptr + B > N:
                order, ptr = rng.permutation(N), 0
            bi = torch.as_tensor(order[ptr:ptr + B], device=DEVICE); ptr += B
            xb, yb = Xt[bi], yt[bi]
            hb, zb = self.net.embed(xb)
            lg, tg = [self._logit(zb)], [yb]
            if v == 'ldam':
                wt = [cw_drw[yb.long()] if step >= drw_step else torch.ones_like(yb)]
            else:
                wt = [cw[yb.long()] if use_cw else torch.ones_like(yb)]
            if self.obj_w is not None:
                wt = [self.obj_w[bi]]
            sz, sy = [zb], [yb]
            L_div = L_spread = L_anchor = zero
            M_t = M
            if M and c.batch_round == 'stochastic':
                M_t = int(math.floor(xM)) + int(rng.random() < xM - math.floor(xM))
            self.n_points += B + M_t * c.m_per_draw
            if M_t > 0:
                di_t = torch.as_tensor(rng.choice(len(self.idx_min), size=M_t, p=p_draw), device=DEVICE)
                hd, zd = self.net.embed(self.Xmin[di_t])
                o = self._offsets(hd, zd, self.m_min[di_t], self.t_min[di_t], di_t, zb, yb)
                D = zd.shape[1]
                coop = v == 'mvgen' and c.gen_mode == 'coop'
                adv = v == 'mvgen' and c.gen_mode == 'adv'
                o_cls = o if coop else (grad_reverse(o, c.lam_adv) if adv else o.detach())
                zc = self.net.norm(zd.unsqueeze(1) + o_cls).reshape(-1, D)
                zs = zc if coop else self.net.norm(zd.unsqueeze(1) + o.detach()).reshape(-1, D)
                ones = torch.ones(len(zc), device=DEVICE)
                lg.append(self._logit(zc)); tg.append(ones); wt.append(ones)
                sz += [zd, zs]; sy += [torch.ones(M_t, device=DEVICE), ones]
                if v == 'mvgen':
                    base = zd if coop else zd.detach()
                    zg = F.normalize(base.unsqueeze(1) + o, dim=-1)
                    off = zg - base.unsqueeze(1)
                    L_div = diversity_loss(off, c.tau)
                    L_spread = (torch.log(off.pow(2).sum(-1).mean(1) + 1e-6) - torch.log(self.t_min[di_t])).pow(2).mean()
                    if c.lam_anchor > 0:
                        L_anchor = mmd_rbf(zg.reshape(-1, D), zd.detach(), c.mmd_bandwidths)
            logits, targets, weights = torch.cat(lg), torch.cat(tg), torch.cat(wt)
            if v == 'la':                                  # logit-adjusted loss: train on f(x) + tau log(pi_1 / pi_0)
                logits = logits + la_shift
            elif v == 'ldam':                              # margin Delta_y subtracted from the true-class cosine
                logits = logits - c.ldam_s * torch.where(targets > 0.5, ldam_m[1], -ldam_m[0])
            per = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
            if v == 'focal':                               # alpha-balanced focal loss (alpha = class weights)
                per = (1 - torch.exp(-per)).pow(c.focal_gamma) * per
            L_cls = (per * weights).sum() / (weights.sum() if c.loss_norm == 'weights' else fixed_den)
            L_sep = supcon_loss(torch.cat(sz), torch.cat(sy), c.temperature) if use_sep else zero
            loss = (c.lam_cls * L_cls + c.lam_sep * L_sep + c.lam_div * L_div
                    + c.lam_spread * L_spread + c.lam_anchor * L_anchor)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if self.hook is not None and step + 1 in self.hook_steps:
                self.hook(self, step + 1); self.net.train()
            if step % 25 == 0 or step == steps - 1:
                self.history.append(dict(step=step, loss=loss.item(), cls=L_cls.item(), sep=float(L_sep),
                                         div=float(L_div), spread=float(L_spread), anchor=float(L_anchor)))
        self.steps = steps
        with torch.no_grad():
            self.head = (0.0, float(c.head_scale)) if c.head_scale > 0 else (float(self.net.clf.bias.item()), float(self.net.clf.weight.norm().item()))
        HEADS.append(self.head)
        return self

    @torch.no_grad()
    def predict_proba(self, X, tta_K=0, m=None, select_q=None, chunk=4096):
        """Single mapping (tta_K=0) or latent TTA with K generator draws conditioned on the margin m (Alg. 2)."""
        self.net.eval()
        if tta_K and self.cfg.variant != 'mvgen':
            raise ValueError('TTA needs the learned generator')
        thr = None
        if tta_K and select_q is not None:
            thr = float(np.quantile(self.boundary_train, select_q))
        out = []
        for s in range(0, len(X), chunk):
            xt = torch.as_tensor(X[s:s + chunk], dtype=torch.float32, device=DEVICE)
            h, z = self.net.embed(xt)
            lg = self._logit(z)                 # LDAM's scaled cosine logits saturate a float32 sigmoid: use float64
            p = torch.sigmoid(lg.double() if self.cfg.variant == 'ldam' or DOUBLE_SCORES else lg)
            if tta_K:
                mm = torch.as_tensor(m[s:s + chunk], dtype=torch.float32, device=DEVICE)
                t = spread_target(1 - mm.clamp(min=0), self.cfg)       # label-free minority difficulty of the query
                zk = F.normalize(z.unsqueeze(1) + self._mv_offsets(h, mm, tta_K, t), dim=-1)
                pv = (p + torch.sigmoid(self.net.logit(zk)).sum(1)) / (tta_K + 1)
                p = torch.where((1 - mm.abs()) >= thr, pv, p) if thr is not None else pv
            out.append(p.cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def generator_report(self, n_samples=8):
        if self.cfg.variant not in ('mvgen', 'gauss'):
            raise ValueError('report is defined for mvgen and gauss')
        self.net.eval()
        h, z = self.net.embed(self.Xmin)
        Mn = len(z)
        if self.cfg.variant == 'mvgen':
            zg = F.normalize(z.unsqueeze(1) + self._mv_offsets(h, self.m_min, n_samples, self.t_min), dim=-1)
        else:
            u = F.normalize(torch.randn(Mn, n_samples, z.shape[1], device=DEVICE), dim=-1)
            zg = F.normalize(z.unsqueeze(1) + u * self.t_min.sqrt().view(Mn, 1, 1), dim=-1)
        off = zg - z.unsqueeze(1)
        u = F.normalize(off, dim=-1, eps=1e-8)
        cos = u @ u.transpose(1, 2)
        mask = ~torch.eye(n_samples, dtype=torch.bool, device=DEVICE)
        return pd.DataFrame(dict(
            delta_tilde=self.dt_min.cpu().numpy(), k=self.k_alloc, outlier=self.outlier_mask,
            target_spread=self.t_min.cpu().numpy(), realised_spread=off.pow(2).sum(-1).mean(1).cpu().numpy(),
            offset_cos=cos[:, mask].mean(1).cpu().numpy(),
            p_minority=torch.sigmoid(self.net.logit(zg)).mean(1).cpu().numpy(),
            p_minority_real=torch.sigmoid(self.net.logit(z)).cpu().numpy()))

    @torch.no_grad()
    def embed_with_generated(self, X, n_gen=4):
        """Embeddings of X and n_gen generated points per training minority object (for t-SNE figures)."""
        self.net.eval()
        _, z = self.net.embed(torch.as_tensor(X, dtype=torch.float32, device=DEVICE))
        h_min, z_min = self.net.embed(self.Xmin)
        zg = F.normalize(z_min.unsqueeze(1) + self._mv_offsets(h_min, self.m_min, n_gen, self.t_min), dim=-1)
        return z.cpu().numpy(), zg.reshape(-1, zg.shape[-1]).cpu().numpy()

# =============================================================================================
# baselines and method specification
# =============================================================================================

class RBCCRResampler:
    """RB-CCR exactly as in its reference code (github.com/michalkoziarski/RB-CCR). Parameters are chosen by the
    repository's own ResamplingCV (3 repetitions of stratified 2-fold CV, AUC of the proxy classifier's predictions)
    over the grids of run_final.py, then RBCCR(...).fit_sample runs on the whole training fold. The tuned, resampled
    training set is cached, so the ->net, ->RF and ->SVM pipelines of one fold share one tuning run."""

    def __init__(self, repo_path, energies=(0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0),
                 gammas=(0.5, 1.0, 2.5, 5.0, 10.0), regions=('E',), proxy='svm', seed=42, cache_dir=None):
        self.repo_path, self.energies, self.gammas, self.regions = repo_path, list(energies), list(gammas), list(regions)
        self.proxy, self.seed, self.cache_dir = proxy, seed, cache_dir
        self.cached_ = False

    def _modules(self):
        if self.repo_path not in sys.path:
            sys.path.insert(0, self.repo_path)
        import algorithm as rb_algorithm   # modules of the RB-CCR repository
        import cv as rb_cv
        return rb_algorithm.RBCCR, rb_cv.ResamplingCV

    def fit_resample(self, X, y):
        X = np.ascontiguousarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        key = stable_hash(dict(x=hashlib.sha1(X.tobytes()).hexdigest(), y=hashlib.sha1(y.astype(np.int8).tobytes()).hexdigest(),
                               e=self.energies, g=self.gammas, r=self.regions, p=self.proxy, s=self.seed))
        path = os.path.join(self.cache_dir, f'{key}.npz') if self.cache_dir else None
        if path and os.path.exists(path):
            z = np.load(path)
            self.cached_ = True
            return z['X'], z['y']
        RBCCR, ResamplingCV = self._modules()
        rcv = ResamplingCV(RBCCR, sk_model(self.proxy, self.seed), seed=self.seed, energy=self.energies,
                           random_state=[self.seed], gamma=self.gammas, regions=self.regions)
        Xr, yr = rcv.fit_sample(X, y)
        Xr, yr = np.asarray(Xr, dtype=float), np.asarray(yr).astype(int)
        if path:
            atomic_save_npz(path, X=Xr, y=yr)
        return Xr, yr


def sk_model(name, seed=0):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.naive_bayes import GaussianNB
    return {'rf': lambda: RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1),
            'svm': lambda: SVC(kernel='rbf', gamma='scale', random_state=seed),
            'lr': lambda: LogisticRegression(max_iter=2000),
            'cart': lambda: DecisionTreeClassifier(random_state=seed),
            'knn': lambda: KNeighborsClassifier(n_neighbors=5),
            'nb': lambda: GaussianNB(),
            'lgbm': lambda: __import__('lightgbm').LGBMClassifier(
                n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=5, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, random_state=seed, n_jobs=1, verbose=-1)}[name]()


def sk_scores(model, X):
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(X)[:, 1]
    return 1.0 / (1.0 + np.exp(-model.decision_function(X)))


@dataclass
class MethodSpec:
    name: str
    kind: str = 'net'                 # 'net' (shared encoder/head) | 'sk' (classical pipeline)
    variant: str = 'plain'            # TrainConfig.variant
    resampler: object = None          # None | 'smote' | 'rbccr' | object with fit_resample
    sk_model: str = None              # rf | svm | lr | cart | knn | nb
    cfg: dict = field(default_factory=dict)        # TrainConfig overrides
    diff_cfg: dict = field(default_factory=dict)   # DifficultyConfig overrides
    tune: dict = None                 # {TrainConfig field: [values]} -> nested inner CV on AUC
    threshold: dict = None            # decision threshold chosen on the training fold (see oof_scores)
    tune_metric: str = None           # inner-CV criterion for `tune`: None/'auc' | 'bac' | 'gmean' (threshold 0.5)

    def signature(self):
        d = dict(kind=self.kind, variant=self.variant, resampler=str(self.resampler),
                 sk=self.sk_model, cfg=self.cfg, diff=self.diff_cfg, tune=self.tune)
        if self.threshold:
            d['thr'] = self.threshold
        if self.tune_metric:
            d['tm'] = self.tune_metric
        return stable_hash(d)


def resample(spec_r, X, y, seed, ctx, proxy='lr'):
    from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN
    n1 = int(y.sum())
    if n1 < 2:
        return X, y, {}
    kn = max(1, min(5, n1 - 1))
    if spec_r == 'rbccr':
        rc = ctx.get('rbccr') or {}
        if not rc.get('repo'):
            raise RuntimeError('RB-CCR requested, but its repository is missing: python reproduce.py data keel')
        obj = RBCCRResampler(rc['repo'], energies=rc.get('energies', (0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0)),
                             gammas=rc.get('gammas', (0.5, 1.0, 2.5, 5.0, 10.0)), regions=rc.get('regions', ('E',)),
                             proxy=rc.get('proxy', 'svm'), seed=rc.get('seed', 42), cache_dir=rc.get('cache_dir'))
    elif isinstance(spec_r, str):
        obj = {'smote': lambda: SMOTE(k_neighbors=kn, random_state=seed),
               'bsmote': lambda: BorderlineSMOTE(k_neighbors=kn, random_state=seed),
               'adasyn': lambda: ADASYN(n_neighbors=kn, random_state=seed)}[spec_r]()
    else:
        obj = spec_r
    try:
        Xr, yr = obj.fit_resample(X, y) if hasattr(obj, 'fit_resample') else obj.sample(X, y)
    except (ValueError, RuntimeError) as e:
        if spec_r == 'rbccr':
            raise
        return X, y, dict(resample_error=str(e)[:200])
    info = {'n_after_resampling': int(len(yr))}
    if isinstance(obj, RBCCRResampler):
        info['rbccr_cached'] = bool(obj.cached_)
    return np.asarray(Xr, dtype=float), np.asarray(yr).astype(int), info


def _fit_net(spec, Xtr, ytr, diff, base_cfg, seed, overrides=None, diff_cfg=None):
    cfg = replace(base_cfg, variant=spec.variant, seed=seed, **{**spec.cfg, **(overrides or {})})
    if (cfg.variant in GEN_VARIANTS or cfg.variant == 'iwloss') and diff is None:
        diff = DiffArrays.from_model(DifficultyModel(diff_cfg or DifficultyConfig()).fit(Xtr, ytr))
    return MVGenClassifier(cfg).fit(Xtr, ytr, diff), diff


def _tune_net(spec, Xtr, ytr, base_cfg, diff_cfg, seed):
    grid = list(ParameterGrid(spec.tune))
    n_splits = min(3, int(ytr.sum()))
    if len(grid) < 2 or n_splits < 2:
        return grid[0] if grid else {}, {}
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    metric = spec.tune_metric or 'auc'
    scores = []
    for params in grid:
        aucs = []
        for itr, iva in skf.split(Xtr, ytr):
            mdl, _ = _fit_net(spec, Xtr[itr], ytr[itr], None, base_cfg, seed, params, diff_cfg)
            pv = mdl.predict_proba(Xtr[iva])
            aucs.append(roc_auc_score(ytr[iva], pv) if metric == 'auc'
                        else binary_metrics(ytr[iva], pv)[{'bac': 'BAC', 'gmean': 'Gmean'}[metric]])
        scores.append(float(np.mean(aucs)))
    best = grid[int(np.argmax(scores))]
    return best, dict(tune_scores=scores)


# ---------------------------------------------------------------------------------------------
# decision threshold chosen on the training fold
# ---------------------------------------------------------------------------------------------
# The whole pipeline (resampling, difficulty, model) is refitted on inner stratified folds of the training part; the
# out-of-fold scores give the threshold that maximises G-mean; the final model's test scores are then shifted so that
# this threshold maps to 0.5 (a monotone map: AUC and AP are unchanged). Same idea as scikit-learn's
# TunedThresholdClassifierCV.

def gmean_threshold(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    u = np.unique(s)
    if len(u) < 2 or y.min() == y.max():
        return 0.5
    cuts = np.concatenate([[u[0] - 1e-9], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-9]])    # predict 1 if s >= cut
    pos, neg = np.sort(s[y == 1]), np.sort(s[y == 0])
    tpr = 1.0 - np.searchsorted(pos, cuts, side='left') / len(pos)
    tnr = np.searchsorted(neg, cuts, side='left') / len(neg)
    g = np.sqrt(tpr * tnr)
    best = np.flatnonzero(g >= g.max() - 1e-12)
    return float(cuts[best[len(best) // 2]])                                          # middle of the best plateau


def shift_scores(p, t):
    t = float(np.clip(t, 1e-6, 1 - 1e-6))
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)     # no ties created for scores away from 0 and 1
    return 1.0 / (1.0 + np.exp(-(np.log(p / (1 - p)) - math.log(t / (1 - t)))))


def difficulty_k(y, diff, cfg, rng):
    """Per-minority-object multiplicities k_i, exactly as the networks allocate the budget G = n0 - n1 (Eq. 2 of the article)."""
    y = np.asarray(y).astype(int)
    idx = np.where(y == 1)[0]
    w, _ = diff.allocation_weights(y, cfg.weight_power, cfg.w_floor, cfg.outlier_policy, cfg.ns_outlier_gate)
    G = max(int(round(cfg.balance * (len(y) - len(idx)))) - len(idx), 0)
    if getattr(cfg, 'alloc_round', 'lr') == 'none':
        return idx, G * allocation_probs(w, cfg.alpha_uniform, cfg.alloc, rng)
    return idx, allocate_budget(w, G, cfg.alpha_uniform, cfg.alloc, rng)


def _fit_sk(spec, X, y, diff, seed, base_cfg, dcfg):
    """Classical model; variant 'wbce' = class weights (minority n0/n1), 'iwbce' = object weights 1 + k_i
    (object weights), anything else = unweighted."""
    mdl = sk_model(spec.sk_model, seed)
    y = np.asarray(y).astype(int)
    if spec.variant not in ('wbce', 'iwbce'):
        return mdl.fit(X, y)
    n1 = int(y.sum()); n0 = len(y) - n1
    w = np.ones(len(y))
    if spec.variant == 'wbce':
        w[y == 1] = n0 / max(n1, 1)
    else:
        if diff is None:
            diff = DiffArrays.from_model(DifficultyModel(dcfg).fit(X, y))
        idx, k = difficulty_k(y, diff, replace(base_cfg, **spec.cfg), np.random.default_rng(seed))
        w[idx] = 1.0 + k
    return mdl.fit(X, y, sample_weight=w)


def _pipeline_scores(spec, Xa, ya, Xb, seed, base_cfg, dcfg, ctx, overrides=None):
    diff = None
    if spec.resampler is not None:
        Xa, ya, _ = resample(spec.resampler, Xa, ya, seed, ctx, proxy=spec.sk_model or 'lr')
    if spec.kind == 'sk':
        return sk_scores(_fit_sk(spec, Xa, ya, diff, seed, base_cfg, dcfg), Xb)
    mdl, _ = _fit_net(spec, Xa, ya, None, base_cfg, seed, overrides, dcfg)
    return mdl.predict_proba(Xb)


def oof_threshold(spec, Xtr, ytr, seed, base_cfg, dcfg, ctx, overrides=None):
    th = spec.threshold or {}
    k = min(int(th.get('inner', 3)), int(ytr.sum()))
    if k < 2:
        return 0.5, dict(thr=0.5, thr_k=0)
    oof = np.full(len(ytr), np.nan)
    for a, b in StratifiedKFold(k, shuffle=True, random_state=seed).split(Xtr, ytr):
        oof[b] = _pipeline_scores(spec, Xtr[a], ytr[a], Xtr[b], seed, base_cfg, dcfg, ctx, overrides)
    t = gmean_threshold(ytr, oof)
    return t, dict(thr=float(t), thr_k=int(k), thr_oof_auc=float(roc_auc_score(ytr, oof)),
                   thr_oof_gmean=float(binary_metrics(ytr, shift_scores(oof, t))['Gmean']))


def oof_scores(spec, Xtr, ytr, Xte, seed, base_cfg, dcfg, ctx, overrides=None):
    """Out-of-fold scores on the training part and test-fold predictions of every inner model. With
    threshold['split'] == 'fold' the inner split depends on the fold only, not on the model seed."""
    th = spec.threshold or {}
    k = min(int(th.get('inner', 3)), int(ytr.sum()))
    if k < 2:
        return None, None, dict(thr_k=0)
    rs = seed % 1000 if th.get('split') == 'fold' else seed
    oof = np.full(len(ytr), np.nan)
    inner_te, pos = [], []
    fold_id = np.full(len(ytr), -1, dtype=np.int8)
    n_heads = len(HEADS)
    if ctx.get('_g') is None:
        splits = StratifiedKFold(k, shuffle=True, random_state=rs).split(Xtr, ytr)
    else:                                              # no unit on both sides of an inner fold
        from sklearn.model_selection import StratifiedGroupKFold
        splits = StratifiedGroupKFold(k, shuffle=True, random_state=rs).split(Xtr, ytr, ctx['_g'])
    for a, b in splits:
        fold_id[b] = len(pos)
        s = _pipeline_scores(spec, Xtr[a], ytr[a], np.vstack([Xtr[b], Xte]), seed, base_cfg, dcfg, ctx, overrides)
        oof[b] = s[:len(b)]
        inner_te.append(s[len(b):])
        pos.append(int(ytr[a].sum()))
    return oof, np.vstack(inner_te), dict(thr_k=int(k), inner_min_pos=int(min(pos)), _fold_id=fold_id, _heads=HEADS[n_heads:])


def _thresholds_kept(spec, fd, outputs, info, seed, base_cfg, dcfg, ctx, overrides=None):
    t2 = time.time()
    oof, inner_te, tinfo = oof_scores(spec, fd.Xtr, fd.ytr, fd.Xte, seed, base_cfg, dcfg, ctx, overrides)
    fold_id, heads = tinfo.pop('_fold_id', None), tinfo.pop('_heads', [])
    thr = gmean_threshold(fd.ytr, oof) if oof is not None else 0.5
    outputs[' +thr'] = shift_scores(outputs[''], thr)
    info.update(thr=float(thr), thr_time=time.time() - t2, **tinfo)
    if oof is not None:
        info['thr_oof_auc'] = float(roc_auc_score(fd.ytr, oof))
        dt = ctx.get('pred_dtype', np.float32)
        info['_arrays'] = dict(oof=oof.astype(dt), ytr=np.asarray(fd.ytr).astype(np.int8), inner_te=inner_te.astype(dt))
        if dt is np.float64:
            info['_arrays'].update(fold_id=fold_id, heads=np.asarray(heads, dtype=float).reshape(-1, 2))


def run_method(spec, fd, seed, base_cfg, base_diff_cfg, ctx):
    """Fit one method on one fold. Returns outputs {suffix: test scores}, timings and diagnostics."""
    info = dict(n1_train=int(np.sum(fd.ytr)), n1_test=int(np.sum(fd.yte)))
    t0 = time.time()
    Xtr, ytr = fd.Xtr, fd.ytr
    diff = fd.diff
    keep = bool(spec.threshold and spec.threshold.get('keep_raw'))
    if spec.resampler is not None:
        Xtr, ytr, rinfo = resample(spec.resampler, Xtr, ytr, seed, ctx, proxy=spec.sk_model or 'lr')
        info.update(rinfo)
        diff = None
    if spec.kind == 'sk':
        mdl = _fit_sk(spec, Xtr, ytr, diff, seed, base_cfg, replace(base_diff_cfg, **spec.diff_cfg))
        t_fit = time.time() - t0
        t1 = time.time()
        outputs = {'': sk_scores(mdl, fd.Xte)}
        info.update(fit_time=t_fit, predict_time=time.time() - t1)
        if keep:
            _thresholds_kept(spec, fd, outputs, info, seed, base_cfg, replace(base_diff_cfg, **spec.diff_cfg), ctx)
        elif spec.threshold:
            t2 = time.time()
            thr, tinfo = oof_threshold(spec, fd.Xtr, fd.ytr, seed, base_cfg, replace(base_diff_cfg, **spec.diff_cfg), ctx)
            outputs[''] = shift_scores(outputs[''], thr)
            info.update(thr_time=time.time() - t2, **tinfo)
        return outputs, info
    dcfg = replace(base_diff_cfg, **spec.diff_cfg)
    overrides = {}
    if spec.tune:
        overrides, tinfo = _tune_net(spec, Xtr, ytr, base_cfg, dcfg, seed)
        info.update(chosen=overrides, **tinfo)
        info.update({f'tuned_{k}': v for k, v in overrides.items()})
    mdl, diff = _fit_net(spec, Xtr, ytr, diff, base_cfg, seed, overrides, dcfg)
    t_fit = time.time() - t0
    t1 = time.time()
    outputs = {'': mdl.predict_proba(fd.Xte)}
    t_pred = time.time() - t1
    info.update(fit_time=t_fit, predict_time=t_pred, steps=mdl.steps,
                final_loss=mdl.history[-1] if mdl.history else None, examples=int(getattr(mdl, 'n_points', 0)),
                head_b=mdl.head[0], head_w=mdl.head[1])
    if keep:
        _thresholds_kept(spec, fd, outputs, info, seed, base_cfg, dcfg, ctx, overrides)
    elif spec.threshold:
        t2 = time.time()
        thr, tinfo = oof_threshold(spec, fd.Xtr, fd.ytr, seed, base_cfg, dcfg, ctx, overrides)
        outputs[''] = shift_scores(outputs[''], thr)
        info.update(thr_time=time.time() - t2, **tinfo)
    if mdl.k_alloc is not None:
        k = mdl.k_alloc.astype(float)
        info.update(k_max=float(k.max()), k_mean=float(k.mean()), k_cv=float(k.std() / max(k.mean(), 1e-9)),
                    frac_gated=float(np.mean(mdl.outlier_mask)), frac_k0=float(np.mean(k == 0)))
        if getattr(mdl, 'type_fallback', False):
            info['type_fallback'] = 1
    if mdl.cfg.variant in ('mvgen', 'gauss'):
        r = mdl.generator_report()
        cc = np.corrcoef(r.target_spread, r.realised_spread)[0, 1] if r.target_spread.std() > 0 else np.nan
        info.update(spread_corr=float(cc), spread_ratio=float(r.realised_spread.mean() / r.target_spread.mean()),
                    offset_cos=float(r.offset_cos.mean()), p_gen=float(r.p_minority.mean()),
                    p_real_min=float(r.p_minority_real.mean()))
    return outputs, info

# =============================================================================================
# metrics
# =============================================================================================

METRICS = ['AUC', 'AP', 'Gmean', 'BAC', 'F1', 'Precision', 'Recall', 'Specificity']


def binary_metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    return dict(AUC=roc_auc_score(y, p), AP=average_precision_score(y, p), Gmean=math.sqrt(rec * spec),
                BAC=(rec + spec) / 2, F1=(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
                Precision=prec, Recall=rec, Specificity=spec)

# =============================================================================================
# jobs: resumable, parallel
# =============================================================================================

@dataclass
class Job:
    experiment: str
    dataset: str
    fold: int
    seed: int
    method: MethodSpec
    key: str = ''          # hash of method + base configs: changing any setting invalidates cached results


def result_path(root, job):
    return os.path.join(root, 'results', safe_name(job.experiment), safe_name(job.dataset), f'fold{job.fold:02d}',
                        f'{safe_name(job.method.name)}__s{job.seed}__{job.key}.json')


def pred_path(root, job):
    return result_path(root, job).replace(os.sep + 'results' + os.sep, os.sep + 'preds' + os.sep)[:-5] + '.npz'


def run_job(job, root, base_cfg, base_diff_cfg, ctx):
    path = result_path(root, job)
    if os.path.exists(path):
        return 'skipped'
    torch.set_num_threads(ctx.get('threads', 1))
    dcfg = replace(base_diff_cfg, **job.method.diff_cfg)
    rec = dict(experiment=job.experiment, dataset=job.dataset, fold=job.fold, seed=job.seed,
               method=job.method.name, key=job.key)
    try:
        fd = load_fold(fold_cache_path(root, job.dataset, job.fold, dcfg))
        groups = (ctx.get('groups') or {}).get(job.dataset)
        if groups is not None:
            assert len(groups[job.fold]) == len(fd.ytr)
            ctx = {**ctx, '_g': groups[job.fold]}
        outputs, info = run_method(job.method, fd, 1000 * job.seed + job.fold, base_cfg, base_diff_cfg, ctx)
        arrays = info.pop('_arrays', {})
        rows = []
        for suffix, p in outputs.items():
            rows.append(dict(output=job.method.name + suffix, **binary_metrics(fd.yte, p)))
        rec.update(status='ok', rows=rows, info=info, t_difficulty=fd.t_difficulty,
                   n_train=int(len(fd.ytr)), n_test=int(len(fd.yte)))
        if ctx.get('save_preds', True):
            atomic_save_npz(pred_path(root, job), y=fd.yte.astype(np.int8),
                            **{f'p{i}': p.astype(ctx.get('pred_dtype', np.float32)) for i, p in enumerate(outputs.values())},
                            names=np.array(list(outputs.keys())), **{f'x_{k}': v for k, v in arrays.items()})
    except Exception:
        rec.update(status='error', error=traceback.format_exc()[-4000:])
    atomic_write_json(path, rec)
    return rec['status']


def _prep_fold_job(root, name, fold, X, y, tr, te, dcfg):
    path = fold_cache_path(root, name, fold, dcfg)
    if not os.path.exists(path):
        torch.set_num_threads(1)
        save_fold(path, compute_fold(name, fold, X, y, tr, te, dcfg))
    return path


def run_experiment(name, datasets, methods, root, base_cfg, base_diff_cfg, ctx, folds=None, seeds=(0,),
                   n_jobs=1, verbose=5, overwrite=False):
    from joblib import Parallel, delayed
    folds = folds or {d: make_folds(y) for d, (X, y) in datasets.items()}
    dcfgs = {stable_hash(asdict(replace(base_diff_cfg, **m.diff_cfg))): replace(base_diff_cfg, **m.diff_cfg)
             for m in methods}
    prep = [(d, f, X, y, tr, te, dc) for d, (X, y) in datasets.items() for f, (tr, te) in enumerate(folds[d])
            for dc in dcfgs.values() if not os.path.exists(fold_cache_path(root, d, f, dc))]
    if prep:
        Parallel(n_jobs=n_jobs, verbose=0)(delayed(_prep_fold_job)(root, *a) for a in prep)
    # Fields that hold their default values are left out of the key of a job.
    later = dict(spread_cap='none', cap_factor=1.5, enemy_kappa=0.5, type_on=(1, 1, 1, 1), type_spread=(),
                 focal_gamma=2.0, la_tau=1.0, ldam_max_m=0.5, ldam_s=30.0, drw_start=0.8, drw_beta=0.9999, cb_beta=0.9999,
                 alloc_round='lr', batch_round='ceil', difficulty_source='potential', knn_k=5,
                 loss_norm='weights', embed_norm=True, head_scale=0.0)
    cfg_key = {k: v for k, v in asdict(base_cfg).items() if not (k in later and v == later[k])}

    def key(m):
        d = dict(m=m.signature(), cfg=cfg_key, diff=asdict(base_diff_cfg),
                 rbccr={k: v for k, v in (ctx.get('rbccr') or {}).items() if k not in ('repo', 'cache_dir')} if m.resampler == 'rbccr' else None)
        return stable_hash(d)
    keys = {m.name: key(m) for m in methods}
    jobs = [Job(name, d, f, s, m, keys[m.name]) for d in datasets for f in range(len(folds[d])) for s in seeds
            for m in methods]
    if overwrite:
        for j in jobs:
            if os.path.exists(result_path(root, j)):
                os.remove(result_path(root, j))
    todo = [j for j in jobs if not os.path.exists(result_path(root, j))]
    size = {d: len(y) for d, (X, y) in datasets.items()}
    todo.sort(key=lambda j: (-size[j.dataset], j.method.kind != 'net'))
    t0 = time.time()
    if todo:
        Parallel(n_jobs=n_jobs, verbose=verbose)(delayed(run_job)(j, root, base_cfg, base_diff_cfg, ctx) for j in todo)
    print(f'[{name}] {len(jobs)} jobs ({len(jobs) - len(todo)} cached), {time.time() - t0:.0f}s')
    return collect_results(root, name, paths=[result_path(root, j) for j in jobs])


def collect_results(root, experiment, paths=None):
    """Read job results. With paths=None every result file of the experiment is read (all configurations)."""
    rows, errors = [], []
    if paths is None:
        paths = glob.glob(os.path.join(root, 'results', safe_name(experiment), '*', '*', '*.json'))
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p) as f:
            rec = json.load(f)
        if rec.get('status') != 'ok':
            errors.append(rec)
            continue
        info = {k: v for k, v in rec['info'].items() if isinstance(v, (int, float, str)) or v is None}
        for r in rec['rows']:
            rows.append(dict(dataset=rec['dataset'], fold=rec['fold'], seed=rec['seed'], method=rec['method'],
                             key=rec.get('key', ''), t_difficulty=rec.get('t_difficulty'), **r,
                             **{f'info_{k}': v for k, v in info.items()}))
    df = pd.DataFrame(rows)
    if errors:
        print(f'[{experiment}] {len(errors)} failed jobs; first error:\n{errors[0]["error"][-1500:]}')
    if len(df):
        num = [c for c in df.columns if c not in ('dataset', 'fold', 'seed', 'method', 'output', 'key')
               and pd.api.types.is_numeric_dtype(df[c])]
        df = df.groupby(['dataset', 'fold', 'method', 'output', 'key'], as_index=False)[num].mean()
    df.attrs['errors'] = errors
    return df
