"""Threshold rules (first version), 2 x 2 x 2 design with and without normalisation, order of the weights with the constant divisor, copies per draw, gradient variance, mixtures, trajectories. Usage: python stats_mechanisms.py      -> results/numbers/mechanisms.json"""
from stats_common import *
D, U, SH, RV, RG, WB, IL = 'iw-BCE(delta)', 'iw-BCE(uniform)', 'iw-BCE(shuffled delta)', 'iw-BCE(reversed delta)', 'iw-BCE(reversed delta, gate)', 'wBCE', 'iw-loss(delta)'
fx = lambda m: m + ' [fixed]'; nn = lambda m: m + ' [no norm]'; fn = lambda m: m + ' [fixed, no norm]'; mm = lambda m, k: m + (' [fixed]' if k == 4 else f' [fixed, m={k}]')
PAIRS = {'class': (U, WB), 'object': (D, IL)}; NUM = {}
rd = lambda p: pd.read_csv(p) if os.path.exists(p) else None


def page(X):
    """Page's trend test for a decreasing order of the columns (normal approximation with mid-ranks)."""
    n, k = X.shape; r = stats.rankdata(-X, axis=1); L = (r * np.arange(1, k + 1)).sum(); mu = n * k * (k + 1) ** 2 / 4; sd = math.sqrt(n * k ** 2 * (k + 1) * (k ** 2 - 1) / 144)
    return dict(L=float(L), z=float((L - mu) / sd), p=float(stats.norm.sf((L - mu) / sd)), mean_rank=[float(v) for v in r.mean(0)], n=n)


def spear(x, y, alt='greater'): s = stats.spearmanr(x, y, alternative=alt); return dict(rho=float(s.statistic), p=float(s.pvalue), n=len(x))


for e in ('kbs', 'kbs_ind'):
    N = NUM[e] = {}; J2 = pd.read_csv(paths.table(paths.GROUP[e], 'metrics')); J3 = rd(paths.table(paths.GROUP[e], 'metrics_third')); J = pd.concat([J2, J3], ignore_index=True)
    J['single@tG'] = J['allpos@tG'] + J['allneg@tG']; num = [c for c in J.columns if c not in ('dataset', 'method', 'fold', 'seed')]; T = J.groupby(['method', 'dataset'])[num].mean(); X = {c: T[c].unstack('method') for c in num}; M = T.groupby('method').mean()
    cnt = J.groupby('method').size(); N['n_jobs'] = cnt.to_dict(); full = lambda *m: all(x in cnt.index and cnt[x] == cnt[D] for x in m); N['means'] = {m: {c: float(v) for c, v in r.items()} for m, r in M.iterrows()}
    # ---------- repeated analyses of stored results (E5)
    N['margin'] = [dict(b=b, m='AP', **summ(X['AP'][D] - X['AP'][b], 'AP'), tost01=tost((X['AP'][D] - X['AP'][b]).values, .01)) for b in (U, SH, RV)] + [dict(a=IL, b=WB, m='AP', **summ(X['AP'][IL] - X['AP'][WB], 'AP'), tost01=tost((X['AP'][IL] - X['AP'][WB]).values, .01))]
    N['margin'] += [dict(a=m, b=D, m='AP', **summ(X['AP'][m] - X['AP'][D], 'AP'), tost01=tost((X['AP'][m] - X['AP'][D]).values, .01)) for m in ('Gauss(delta)', 'MVGen-adv') if full(m)]
    N['norm_inter'] = {}
    for tag, on, off in (('usual', lambda m: m, nn), ('fixed', fx, fn)):
        if not full(on(U), off(U), off(D), off(WB), off(IL)): continue
        for k in ('F1@tF1', 'AP', 'AUC', 'G@tG'):
            rows = {}
            for l, (a, b) in PAIRS.items():
                x = X[k]; d1, d0 = x[on(a)] - x[on(b)], x[off(a)] - x[off(b)]; rows[l] = dict(on=summ(d1, k), off=summ(d0, k), inter=summ(d1 - d0, k), inter1=summ(d1 - d0, k, alt='greater'))
            holm([rows['class']['inter1'], rows['object']['inter1']]); d = sum((X[k][on(a)] - X[k][on(b)]) - (X[k][off(a)] - X[k][off(b)]) for a, b in PAIRS.values()) / 2; rows['mean'] = dict(inter=summ(d, k)); N['norm_inter'][f'{tag}|{k}'] = rows
    g = J2.drop_duplicates(['dataset', 'fold']).groupby('dataset')[['ntr', 'n1tr']].mean(); b_ = np.minimum(128, g.ntr); r = (g.ntr - g.n1tr) / g.n1tr; phi = (g.ntr - b_) / (g.ntr - 1); R = phi * r ** 2 / (phi + 4 * (r - 1)); pos = phi > 1e-12; N['P4'] = dict(n_phi0=int((~pos).sum()))
    for l, (a, b) in PAIRS.items():
        for k in ('F1@tF1', 'AP'):
            d = (X[k][fx(a)] - X[k][fx(b)]).reindex(R.index); N['P4'][f'{l}|{k}'] = dict(all=spear(R, d), pos=spear(R[pos], d[pos]))
    F = J2[J2.method.str.contains('fixed')]; N['fail_t_le_L'] = {}
    for m, q in list(F.groupby('method')) + [('all', F)]:
        ap, bl = q['allpos@tG'] > 0, q.tG <= q.bound_lo; N['fail_t_le_L'][m] = dict(runs=len(q), allpos=int(ap.sum()), allpos_le=int((ap & bl).sum()), le=int(bl.sum()), le_not_allpos=int((bl & ~ap).sum()), allneg=int((q['allneg@tG'] > 0).sum()), gtU=int((q.tG > q.bound_hi).sum()))
    J['s'] = J['single@tG'] > 0; N['fail_counts'] = {m: dict(runs=int(q.s.sum()), n=len(q), folds=int(q.groupby(['dataset', 'fold']).s.any().sum()), nf=int(q.groupby(['dataset', 'fold']).ngroups), ds=int(q.groupby('dataset').s.any().sum())) for m, q in J.groupby('method')}
    # ---------- E1: threshold rules
    H = rd(paths.table(paths.GROUP[e], 'thresholds')); RULES = ['raw', 'q', 'own', 'vote', 'rate', 'oracle']
    if H is not None:
        for q in RULES[:-1]: H['single@' + q] = H['allpos@' + q] + H['allneg@' + q]
        nh = [c for c in H.columns if '@' in c]; TH = H.groupby(['method', 'dataset'])[nh].mean(); Y = {c: TH[c].unstack('method') for c in nh}; has = set(TH.index.get_level_values(0)); N['thr'] = {m: {c: float(v) for c, v in r.items()} for m, r in TH.groupby('method').mean().iterrows()}; hc = H.groupby('method').size(); N['thr_n'] = hc.to_dict()
        fourA = [fx(m) for m in (WB, IL, U, D)]; parts = {'a': fourA, 'b': [fx(m) for m in (SH, RV, RG)], 'c': ['LA [heads]', 'Focal [heads]']}; parts = {k: [m for m in v if m in has and hc[m] == hc[fourA[0]]] for k, v in parts.items()}; N['thr_parts'] = parts
        for k, ms in parts.items():
            if not ms: continue
            N[f'P11|{k}'] = dict(single=holm([dict(a=m, **summ(Y['single@q'][m] - Y['single@raw'][m], alt='less')) for m in ms]), allpos_q={m: float(Y['allpos@q'][m].mean()) for m in ms}, G=holm([dict(a=m, **summ(Y['G@q'][m] - Y['G@raw'][m], alt='greater')) for m in ms]),
                                 pooled={q: float(np.mean([Y['single@' + q][m].mean() for m in ms])) for q in RULES[:-1]}, runs={q: int((H[H.method.isin(ms)]['single@' + q] > 0).sum()) for q in ('raw', 'q', 'vote', 'rate')}, n=int(H.method.isin(ms).sum()))
            other = {}
            for a, b in (('q', 'vote'), ('q', 'own'), ('q', 'rate'), ('vote', 'own'), ('vote', 'raw'), ('vote', 'rate')): other[f'{a}-{b}'] = holm([dict(a=m, **summ(Y['G@' + a][m] - Y['G@' + b][m], 'G@tG')) for m in ms])
            for a, b in (('q', 'raw'), ('vote', 'raw')): other[f'F1:{a}-{b}'] = holm([dict(a=m, **summ(Y['F1F@' + a][m] - Y['F1F@' + b][m], 'F1@tF1')) for m in ms])
            ok = H[H.method.isin(ms) & (H['single@raw'] == 0)]; other['no_fail'] = [dict(a=m, **summ((q['G@q'] - q['G@raw']).groupby(q.dataset).mean(), 'G@tG')) for m, q in ok.groupby('method')]; N[f'P11|{k}']['other'] = other
        if len(parts['b']) == 3:
            N['P11c'] = {f'{q}|{b}': summ(Y['G@' + q][fx(D)] - Y['G@' + q][fx(b)], 'G@tG') for q in RULES[:-1] for b in (SH, RV, RG, U)}
        N['order_rule'] = {f'{q}|{b}|{c}': summ(Y[c + '@' + q][D] - Y[c + '@' + q][b], 'G@tG') for q in ('raw', 'own', 'vote', 'rate') for b in (SH, RV, U) for c in ('G', 'F1F')}
        N['vote_all'] = {m: {c: float(Y[c][m].mean()) for c in ('G@raw', 'G@vote', 'single@raw', 'single@vote', 'F1F@raw', 'F1F@vote')} for m in has}
        base = [m for m in has if '[' not in m]; N['vote_vs_raw'] = holm([dict(a=m, **summ(Y['G@vote'][m] - Y['G@raw'][m], 'G@tG')) for m in sorted(base)]); N['vote_vs_raw_F1'] = holm([dict(a=m, **summ(Y['F1F@vote'][m] - Y['F1F@raw'][m], 'F1@tF1')) for m in sorted(base)])
        N['vote_single'] = holm([dict(a=m, **summ(Y['single@vote'][m] - Y['single@raw'][m], alt='less')) for m in sorted(base)])
        # exploratory: effect of the mechanism and of the allocation on F1 and G under every threshold rule
        N['mech_rule'] = {}; N['alloc_rule'] = {}
        for tag, w in (('usual', lambda m: m), ('fixed', fx), ('nonorm', nn), ('fixed_nonorm', fn)):
            if not {w(U), w(D), w(WB), w(IL)} <= has: continue
            for q in ('raw', 'q', 'own', 'vote', 'rate'):
                if q == 'q' and tag != 'fixed': continue
                for l, (a, b) in PAIRS.items(): N['mech_rule'][f'{tag}|{q}|{l}'] = dict(F1=summ(Y['F1F@' + q][w(a)] - Y['F1F@' + q][w(b)], 'F1@tF1'), single=summ(Y['singleF@' + q][w(a)] - Y['singleF@' + q][w(b)]), G=summ(Y['G@' + q][w(a)] - Y['G@' + q][w(b)], 'G@tG'))
                for a, b, l in ((D, U, 'copies'), (IL, WB, 'loss')): N['alloc_rule'][f'{tag}|{q}|{l}'] = dict(F1=summ(Y['F1F@' + q][w(a)] - Y['F1F@' + q][w(b)], 'F1@tF1'), G=summ(Y['G@' + q][w(a)] - Y['G@' + q][w(b)], 'G@tG'))
        P = H.set_index(['method', 'dataset', 'fold', 'seed']); dm = lambda s: s.groupby('dataset').mean().mean(); N['mech_decomp'] = {}
        for tag, w in (('usual', lambda m: m), ('fixed', fx)):
            for l, (a, b) in PAIRS.items():
                A, B = P.loc[w(a)], P.loc[w(b)]; f = (A['singleF@raw'] > 0) | (B['singleF@raw'] > 0); d = A['F1F@raw'] - B['F1F@raw']; N['mech_decomp'][f'{tag}|{l}'] = dict(total=dm(d), fail=dm(d.where(f, 0.)), rest=dm(d.where(~f, 0.)), share=float(f.mean()), single_a=float((A['singleF@raw'] > 0).mean()), single_b=float((B['singleF@raw'] > 0).mean()), common=summ(d[~f].groupby('dataset').mean(), 'F1@tF1'))
        for tag, q in (('fixed', 'raw'), ('fixed', 'vote'), ('fixed', 'own'), ('fixed', 'rate')):
            if {fn(U), fn(D), fn(WB), fn(IL)} <= has: N.setdefault('norm_inter_rule', {})[q] = {l: summ((Y['F1F@' + q][fx(a)] - Y['F1F@' + q][fx(b)]) - (Y['F1F@' + q][fn(a)] - Y['F1F@' + q][fn(b)]), 'F1@tF1') for l, (a, b) in PAIRS.items()}
    # ---------- control of the reversed allocation, consistency of the repeated baselines
    if full(fx(RV), fx(RG), fx(SH)):
        a, b, u = X['AP'][fx(RV)], X['AP'][fx(RG)], X['AP'][fx(U)]; N['gate'] = dict(rv_minus_rg=summ(a - b, 'AP'), rv_minus_u=summ(a - u, 'AP'), rg_minus_u=summ(b - u, 'AP')); g01 = lambda d: tost(d.values, .01); N['gate'].update(d_minus_rv=summ(X['AP'][fx(D)] - a, 'AP'), d_minus_rg=summ(X['AP'][fx(D)] - b, 'AP'), d_minus_sh=summ(X['AP'][fx(D)] - X['AP'][fx(SH)], 'AP'), d_minus_u=summ(X['AP'][fx(D)] - u, 'AP'), auc={k: summ(X['AUC'][fx(D)] - X['AUC'][fx(k)], 'AUC') for k in (SH, RV, RG, U)})
        N['fixed_order'] = holm([dict(b=k, m=q, **summ(X[q][fx(D)] - X[q][fx(k)], q)) for k in (SH, RV, RG) for q in ('AUC', 'AP', 'F1@tF1')])
    N['repeat'] = {m: {k: summ(X[k][m + ' [heads]'] - X[k][m]) for k in ('AUC', 'AP', 'G@tG')} for m in ('LA', 'Focal') if m + ' [heads]' in M.index and m in M.index}
    # ---------- E3: number of copies per draw
    if full(*[mm(m, k) for m in (U, D) for k in (1, 8)]):
        Z = {l: np.c_[[X['F1@tF1'][mm(m, k)] for k in (1, 4, 8)]].T for l, m in (('uniform', U), ('delta', D))}; N['P13a'] = {l: page(v) for l, v in Z.items()}; holm(list(N['P13a'].values()))
        N['m_effect'] = {f'{l}|{k}': dict(means=[float(X[k][mm(m, c)].mean()) for c in (1, 4, 8)], **summ(X[k][mm(m, 1)] - X[k][mm(m, 8)], k), tost01=tost((X[k][mm(m, 1)] - X[k][mm(m, 8)]).values, .01)) for l, m in (('uniform', U), ('delta', D)) for k in ('F1@tF1', 'AP', 'AUC', 'G@tG', 'G@05')}
        N['m_vote'] = {f'{l}|{q}': dict(means=[float(Y[f'F1F@{q}'][mm(m, c)].mean()) for c in (1, 4, 8)], single=[float(Y[f'singleF@{q}'][mm(m, c)].mean()) for c in (1, 4, 8)], page=page(np.c_[[Y[f'F1F@{q}'][mm(m, c)] for c in (1, 4, 8)]].T), **summ(Y[f'F1F@{q}'][mm(m, 1)] - Y[f'F1F@{q}'][mm(m, 8)], 'F1@tF1')) for l, m in (('uniform', U), ('delta', D)) for q in ('raw', 'vote')}
        N['m1_vs_loss'] = {l: {k: summ(X[q][mm(a, k)] - X[q][fx(b)], q) for k in (1, 4, 8) for q in ('F1@tF1',)} for l, (a, b) in PAIRS.items()}
        V = rd(paths.table('variance', 'benchmarks'))
        if V is not None:
            V = V[V.dataset.str.startswith('ind') == (e == 'kbs_ind')].copy(); V['q18'] = np.log(V.V_8 / V.V_1); V['ql4'] = np.log(V.V_loss / V.V_4); V['ql1'] = np.log(V.V_loss / V.V_1); W = V.groupby(['alloc', 'steps', 'dataset'])[['q18', 'ql4', 'ql1']].mean(); N['var'] = {}
            for al, m in (('uniform', U), ('delta', D)):
                loss = X['F1@tF1'][mm(m, 1)] - X['F1@tF1'][mm(m, 8)]; adv = X['F1@tF1'][fx(m)] - X['F1@tF1'][fx(WB if m == U else IL)]
                for s in (100, 1000):
                    w = W.loc[al, s]; ix = w.index; q = lambda c: [float(v) for v in np.quantile(np.exp(w[c]), [.1, .25, .5, .75, .9])]
                    N['var'][f'{al}|{s}'] = dict(n=len(ix), ratio81=q('q18'), ratio_l4=q('ql4'), ratio_l1=q('ql1'), share_copies_less=float((w.ql4 > 0).mean()), P13b=spear(w.q18, loss.reindex(ix)), adv=spear(w.ql4, adv.reindex(ix)), adv_pos=spear(w.ql4[np.isfinite(w.ql4)], adv.reindex(ix)[np.isfinite(w.ql4)]))
            holm([N['var'][f'{al}|1000']['P13b'] for al in ('uniform', 'delta')])
# ---------- mixtures
C = pd.read_csv(paths.table('mixtures', 'convergence.csv')); key = ['d', 'ir', 'mu', 'N', 'rep', 'norm']; E = C.join(C[C.alloc == 'uniform'].set_index(key)[['auc', 'ap', 'tpr', 'fpr', 'tr_auc', 'tr_ap', 'tr_tpr', 'tr_fpr']], on=key, rsuffix='_u'); P9 = {}
for k in ('ap', 'auc', 'tpr', 'fpr'): E['o_' + k] = E[k] - E[k + '_u']; E['p_' + k] = E['tr_' + k] - E['tr_' + k + '_u']
for (n_, al), g in E[E.alloc.isin(['delta', 'reversed', 'shuffled'])].groupby(['norm', 'alloc']):
    c = g.groupby(['ir', 'N'])[[x + k for k in ('ap', 'auc', 'tpr', 'fpr') for x in ('o_', 'p_')]].mean(); P9[f"{'norm' if n_ else 'nonorm'}|{al}"] = {k: dict(sign=int((np.sign(c['o_' + k]) == np.sign(c['p_' + k])).sum()), cells=len(c), mae=float(abs(c['o_' + k] - c['p_' + k]).mean()), zero=float(abs(c['o_' + k]).mean()), obs=float(c['o_' + k].mean()), pred=float(c['p_' + k].mean())) for k in ('ap', 'auc', 'tpr', 'fpr')}
NUM['P9'] = P9
T = pd.read_csv(paths.table('keel', 'trajectory')); W = T.groupby(['alloc', 'step', 'dataset'])[['tpr', 'fpr', 'ap', 'auc']].mean(); NUM['traj'] = {}
for a, b in (('delta', 'reverse'), ('delta', 'uniform'), ('uniform', 'reverse')):
    d = W.loc[a] - W.loc[b]; ea, la = d.loc[[20, 50, 100]].groupby('dataset').mean(), d.loc[[1000, 2000, 3000]].groupby('dataset').mean(); NUM['traj'][f'{a}|{b}'] = {k: dict(early=summ(ea[k]), late=summ(la[k])) for k in ('tpr', 'fpr', 'ap', 'auc')}
B, TT = rd(paths.table('mixtures', 'bins.csv')), rd(paths.table('mixtures', 'totals.csv'))
if TT is not None:
    k0 = ['d', 'ir', 'mu', 'N', 'rep', 'norm']; Z = {}; t = TT.set_index(k0 + ['alloc']); u = t.xs('uniform', level='alloc').mid_sd
    for n_ in (1, 0):
        for a in ('delta', 'shuffled', 'reversed'):
            lr = np.log(t.xs(a, level='alloc').mid_sd / u); lr = lr[lr.index.get_level_values('norm') == n_]; pm = lr.groupby(['d', 'ir', 'mu']).mean(); Z[f'P14a|{n_}|{a}'] = dict(ratio=float(np.exp(pm.mean())), per_mixture=[float(np.exp(v)) for v in pm], p=float(exact.wilcoxon(pm, alternative='less').pvalue), p2=float(exact.wilcoxon(pm).pvalue), by_N={int(k): float(np.exp(v)) for k, v in lr.groupby('N').mean().items()}, by_ir={int(k): float(np.exp(v)) for k, v in lr.groupby('ir').mean().items()})
            q = TT[(TT.norm == n_) & (TT.alloc == a)]; cell = q.groupby(['d', 'ir', 'mu', 'N'])[[f'{x}_{k}' for k in ('ap', 'auc', 'tpr', 'fpr') for x in ('d', 'own_none', 'own_res', 'own_map')]].mean()
            for k in ('ap', 'auc', 'tpr', 'fpr'):
                er = {x: abs(cell[f'{x}_{k}'] - cell[f'd_{k}']) for x in ('own_none', 'own_res', 'own_map')}; pm = {x: v.groupby(['d', 'ir', 'mu']).mean() for x, v in er.items()}; Z[f'P14b|{n_}|{a}|{k}'] = dict(obs=float(cell[f'd_{k}'].mean()), zero=float(abs(cell[f'd_{k}']).mean()), **{x: dict(pred=float(cell[f'{x}_{k}'].mean()), mae=float(v.mean())) for x, v in er.items()}, p=float(exact.wilcoxon(pm['own_res'], pm['own_none'], alternative='less').pvalue), p_map=float(exact.wilcoxon(pm['own_map'], pm['own_none']).pvalue))
    ub = B[B.alloc == 'uniform'].set_index(k0 + ['bin'])[['res_sd', 'inv', 'bias', 'slope_u']]; BB = B.join(ub, on=k0 + ['bin'], rsuffix='_u'); BB['lr'] = np.log(BB.res_sd / BB.res_sd_u); Z['bins'] = [dict(norm=int(n_), alloc=a, bin=int(k), ratio=float(np.exp(g.lr.mean())), res_sd=float(g.res_sd.mean()), slope_psi=float(g.slope_psi.mean()), slope_u=float(g.slope_u.mean()), bias=float(g.bias.mean()), res_mean=float(g.res_mean.mean()), d_ap=float(g.d_ap_part.mean()), ap=float(g.ap_part.mean()), inv=float(g.inv.mean()), d_inv=float(g.d_inv.mean()), share1=float((g.n1 / 20000).mean()), n=len(g)) for (n_, a, k), g in BB.groupby(['norm', 'alloc', 'bin'])]
    def slopes(d, ir, mu, n=400000):
        """Least-squares slope of log psi(u) on logit u in the four intervals of u for the population minimiser of the difficulty and the reversed allocation."""
        r = np.random.default_rng(1); n1 = n // (ir + 1); y = np.r_[np.ones(n1), np.zeros(n - n1)]; k = r.random(n) < .7; X = r.normal(size=(n, d)); c1, c2 = np.zeros(d), np.zeros(d); c1[0] = mu; c2[0] = -mu / 2; c2[1] = 1.5
        X = np.where((y == 1)[:, None], np.where(k[:, None], c1 + .7 * X, c2 + .4 * X), X); g = lambda c, sd: np.exp(-((X - c) ** 2).sum(1) / (2 * sd ** 2)) / sd ** d; f1, f0 = .7 * g(c1, .7) + .3 * g(c2, .4), g(0, 1.); u = np.clip(f1 / (f0 + f1), 1e-12, 1 - 1e-12); l = np.log(u / (1 - u))
        rho = 1 / ir; w = np.maximum(1 - np.maximum(2 * u - 1, 0), .05); psi = np.log(rho + (1 - rho) * w / w[y == 1].mean()) + l; b = np.digitize(u, (.5, .75, .975), right=True); return [float(np.polyfit(l[b == j], psi[b == j], 1)[0]) if (b == j).sum() > 100 else np.nan for j in range(4)]
    TS = [slopes(d, ir, mu) for d in (2, 5) for ir in (5, 20) for mu in (1.5, 2.5)]; Z['theory_slope'] = [float(np.nanmean([t[j] for t in TS])) for j in range(4)]
    NUM['mix'] = Z
VM = rd(paths.table('variance', 'mixtures.csv'))
if VM is not None: w = VM.pivot_table(index=['steps', 'dropout', 'ir'], columns='mech', values='var'); NUM['var_mix'] = [dict(steps=int(i[0]), dropout=bool(i[1]), ir=int(i[2]), **{f'V_{c}': float(v) for c, v in q.items()}) for i, q in w.iterrows()]
write(NUM, 'mechanisms')
