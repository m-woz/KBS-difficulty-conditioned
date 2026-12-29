"""Figures 2 (transfer of the threshold) and 3 (mixtures) of the article and the figure of the training trajectories in the supplement. Figure 1 is a TikZ drawing. Usage: python figures.py      -> results/figures/*.pdf"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import paths
import numpy as np, pandas as pd, matplotlib as mpl
mpl.use('Agg'); import matplotlib.pyplot as plt
O = os.path.join(paths.RESULTS, 'figures'); os.makedirs(O, exist_ok=True)
C = {'delta': '#257de0', 'reversed': '#f47230', 'uniform': '#00b894'}; INK, SEC, GRID = '#191919', '#666666', '#e7e7e7'
mpl.rcParams.update({'font.family': 'serif', 'font.serif': ['Latin Modern Roman', 'CMU Serif', 'DejaVu Serif'], 'mathtext.fontset': 'cm', 'font.size': 8.5, 'axes.edgecolor': '#c2c2c2', 'axes.linewidth': .8, 'axes.labelcolor': SEC,
                     'xtick.color': SEC, 'ytick.color': SEC, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'text.color': INK, 'axes.titlesize': 8.5, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'axes.titlelocation': 'left'})
NAME = {'delta': r'difficulty $\tilde\delta$', 'uniform': 'equal', 'shuffled': 'shuffled', 'reversed': 'reversed'}; MK = {'delta': 'o', 'reversed': 's', 'uniform': '^'}


def ax_style(a, y0=True):
    a.grid(axis='y', color=GRID, lw=.6); a.set_axisbelow(True); a.tick_params(length=2.5, color='#c2c2c2')
    if y0: a.axhline(0, color='#c2c2c2', lw=.9, zorder=1)


# ------------------------------------------------------------------ mixtures
D = pd.read_csv(paths.table('mixtures', 'convergence.csv')); D = D[D.norm]; key = ['d', 'ir', 'mu', 'N', 'rep']
E = D.join(D[D.alloc == 'uniform'].set_index(key)[['auc', 'ap', 'tpr', 'fpr']], on=key, rsuffix='_u')
for m in ('auc', 'ap', 'tpr', 'fpr'): E['d_' + m] = E[m] - E[m + '_u']


fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.35), gridspec_kw=dict(width_ratios=[1.12, 1, 1]))
# (a) log-odds curves, one setting, largest sample
st = (5, 20, 1.5); G = D[(D.d == st[0]) & (D.ir == st[1]) & (D.mu == st[2]) & (D.N == 32000)]; nb = [int(c.split('_')[1]) for c in D.columns if c.startswith('net_')]
mid = {b: -4 + b - .5 for b in nb}; a = ax[0]; rho = 1 / st[1]; wb = float(G.wbar.iloc[0])
lo = np.linspace(-3.5, 7.5, 400); u = 1 / (1 + np.exp(-lo)); w = np.maximum(1 - np.clip(2 * u - 1, 0, None), .05)
for al in ('uniform', 'delta', 'reversed'):
    g = G[G.alloc == al]; x = [mid[b] for b in nb]; pp = g[[f'pop_{b}' for b in nb]].mean().values; nn = g[[f'net_{b}' for b in nb]].mean().values; q = np.isfinite(pp) & np.isfinite(nn) & (np.array(x) > -4) & (np.array(x) < 8)
    if al == 'uniform': a.plot(lo, lo, color=C[al], lw=1.5)
    elif al == 'delta': a.plot(lo, np.log(rho + (1 - rho) * w / wb) + lo, color=C[al], lw=1.5)
    else: a.plot(np.array(x)[q], pp[q], color=C[al], lw=1.5)
    a.plot(np.array(x)[q], nn[q], MK[al], color=C[al], ms=5, mec='white', mew=.8, label=NAME[al])
a.axhline(0, color='#c2c2c2', lw=.9); a.axvline(0, color='#c2c2c2', lw=.9); a.set_xlabel(r'true log-odds, logit $u$'); a.set_ylabel('log-odds of the score'); ax_style(a, False); a.set_title(r'(a) spacing of the scores'); a.set_xlim(-3.8, 5.6); a.set_ylim(-7, 7)
# (b) operating point
X = sorted(D.N.unique()); xs = np.arange(len(X)); a = ax[1]
for al in ('delta', 'reversed'):
    for m, ls in (('tpr', '-'), ('fpr', (0, (2, 1.5)))):
        g = E[E.alloc == al].groupby('N')['d_' + m]; a.errorbar(xs, g.mean().values, g.sem().values, color=C[al], lw=1.6, ls=ls, marker=MK[al], ms=5, mec='white', mew=.8, elinewidth=.8)
        p = E[E.alloc == al]['pop_' + m].mean(); a.plot([3.25, 3.65], [p, p], color=C[al], lw=2.2, ls=ls if m == 'tpr' else (0, (1.2, .8)))
        a.text(3.72, p, {'tpr': 'TPR', 'fpr': 'FPR'}[m], fontsize=6.5, color=SEC, va='center')
a.text(3.45, .105, 'limit', fontsize=6.8, color=SEC, ha='center'); a.set_ylim(-.125, .125); a.set_xlim(-.25, 4.3); a.set_title('(b) shift of TPR and FPR')
# (c) AUC and AP
a = ax[2]
for al in ('delta', 'reversed'):
    for m, ls in (('ap', '-'), ('auc', (0, (2, 1.5)))):
        g = E[E.alloc == al].groupby('N')['d_' + m]; a.errorbar(xs, g.mean().values, g.sem().values, color=C[al], lw=1.6, ls=ls, marker=MK[al], ms=5, mec='white', mew=.8, elinewidth=.8)
        a.text(3.12, g.mean().values[-1] + {('delta', 'auc'): -.006, ('reversed', 'auc'): -.0, ('reversed', 'ap'): .008}.get((al, m), 0), m.upper() if al == 'delta' else '', fontsize=6.5, color=SEC, va='center')
a.set_xlim(-.25, 3.75); a.set_ylim(-.15, .06); a.set_title('(c) change of AP and AUC')
for a in ax[1:]: a.set_xticks(xs, [f'{n / 1000:g}k' for n in X]); a.set_xlabel('training objects $N$'); ax_style(a)
h = [mpl.lines.Line2D([], [], color=C[k], marker=MK[k], ms=5, mec='white', mew=.8, lw=1.6, label=NAME[k]) for k in ('delta', 'uniform', 'reversed')]
fig.legend(handles=h, loc='upper center', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(.5, 1.03), handlelength=2)
fig.tight_layout(rect=(0, 0, 1, .95), w_pad=1.0); fig.savefig(os.path.join(O, 'fig_mixtures.pdf'))

# ------------------------------------------------------------------ transfer of the threshold, trajectories
FAIL = '#6a4ce2'; ms = ['wBCE', 'iw-loss(delta)', 'iw-BCE(uniform)', 'iw-BCE(delta)']; lb = ['wBCE', r'iw-loss($\tilde\delta$)', 'iw-BCE(uniform)', r'iw-BCE($\tilde\delta$)']; fx, fn = (lambda m: m + ' [fixed]'), (lambda m: m + ' [fixed, no norm]')
Q = {c: pd.read_csv(paths.table(g, 'rules')) for c, g in (('kbs', 'keel'), ('kbs_ind', 'independent'), ('new83', 'new'))}
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.85), gridspec_kw=dict(width_ratios=[1, 1.35]))
a = ax[0]; J = Q['kbs']; X = J[J.method.isin([fx(m) for m in ms])]; e = np.arange(-.04, .1001, .005); v = X['t@G'] - X.L; far = 100 * (v >= .1).mean(); f = X['allposA@G'] > 0; h1, _ = np.histogram(v[~f], e); h2, _ = np.histogram(v[f], e); n = len(X) / 100; mid = (e[:-1] + e[1:]) / 2
a.bar(mid, h1 / n, .0043, color='#c2c2c2', label='both classes'); a.bar(mid, h2 / n, .0043, bottom=h1 / n, color=FAIL, label='one class'); a.axvline(0, color=SEC, lw=1, ls=(0, (6, 4))); a.set_xlabel('threshold $t_G$ minus bound $L$'); a.set_ylabel('runs (%)', labelpad=1); a.set_title('(a) threshold and bound, KEEL'); ax_style(a, False)
a.legend(frameon=False, fontsize=7, loc='upper right', handlelength=1, borderaxespad=0); a.set_xlim(-.04, .105); a.set_ylim(0, 33); a.set_xticks([0, .05, .1], ['0', '0.05', '0.10']); a.text(.104, 14, f'{far:.0f}% of the\nruns: above 0.1', fontsize=6.6, color=SEC, ha='right', bbox=dict(fc='white', ec='none', pad=.8))
a = ax[1]; Y, labels, y = [], [], 0
for c, l in (('kbs', 'KEEL'), ('kbs_ind', 'Independent'), ('new83', 'New')):
    D = Q[c]; g = D.groupby(['method', 'dataset'])[['XM1@G', 'XU1@G', 'B1@G']].mean().groupby('method').mean() * 100; a.text(-.45, y + .82, l, fontsize=7.2, color=INK, ha='right', va='center', fontweight='bold', clip_on=False)
    for m, q in zip(ms, lb):
        p, u, b, z = g.loc[fx(m), 'XM1@G'], g.loc[fx(m), 'XU1@G'], g.loc[fx(m), 'B1@G'], g.loc[fn(m), 'XM1@G']; a.hlines(y, p, u, color='#d9d3f7', lw=2.2, zorder=1); a.plot(p, y, 'o', color=FAIL, ms=5.6, mec='white', mew=.6, zorder=3, clip_on=False); a.plot(u, y, 'o', mfc='white', mec=FAIL, ms=5, mew=1.2, zorder=3); a.plot(z, y + .17, 's', color='#191919', ms=4, mec='white', mew=.5, zorder=4, clip_on=False); a.plot(b, y - .17, 'D', color='#8a8a8a', ms=3.8, mec='white', mew=.5, zorder=4, clip_on=False); Y.append(y); labels.append(q); y -= 1
    y -= 1.15
a.set_yticks(Y, labels); a.set_xlim(0, 23); a.set_ylim(y + 1.6, 1.5); a.set_xlabel('runs with a single predicted class (%)'); a.set_title('(b) share of failures'); a.grid(axis='x', color=GRID, lw=.6); a.set_axisbelow(True); a.tick_params(length=2.5, color='#c2c2c2'); a.tick_params(axis='y', length=0, labelsize=6.8)
L = mpl.lines.Line2D; hs = [L([], [], ls='none', marker='o', color=FAIL, ms=5.6, mec='white', mew=.6, label='rule A, same seed'), L([], [], ls='none', marker='o', mfc='white', mec=FAIL, ms=5, mew=1.2, label='rule A, another seed'), L([], [], ls='none', marker='s', color='#191919', ms=4, mec='white', label='rule A, no normalisation'), L([], [], ls='none', marker='D', color='#8a8a8a', ms=3.8, mec='white', label='rule B (vote)')]
a.legend(handles=hs, frameon=True, facecolor='white', edgecolor='none', framealpha=1, fontsize=6.6, loc='center right', bbox_to_anchor=(1.0, .40), handlelength=1, borderaxespad=0, labelspacing=.3, handletextpad=.3)
fig.tight_layout(w_pad=1.2); fig.savefig(os.path.join(O, 'fig_transfer.pdf'))
T = pd.read_csv(paths.table('keel', 'trajectory'))
if len(T):
    fig, a = plt.subplots(figsize=(3.4, 2.5)); W = T.groupby(['alloc', 'step', 'dataset'])[['tpr', 'fpr', 'ap']].mean(); d = W.loc['delta'] - W.loc['reverse']; st = sorted(T.step.unique())
    for m, c, mk, ls, lab in (('tpr', '#191919', 'o', '-', 'TPR'), ('fpr', '#8a8a8a', 's', '-', 'FPR'), ('ap', '#191919', '^', (0, (2, 1.5)), 'AP')): g = d[m].groupby('step'); a.errorbar(st, g.mean().values, g.sem().values, color=c, marker=mk, ms=4.5, mec='white', mew=.7, lw=1.5, ls=ls, elinewidth=.8, label=lab)
    a.set_xscale('log'); a.set_xticks([10, 100, 1000], ['10', '100', '1000']); a.minorticks_off(); a.set_xlabel('training steps'); a.set_ylabel('difficulty $-$ reversed'); ax_style(a); a.legend(frameon=False, fontsize=7, loc='upper right', handlelength=1.6, borderaxespad=0); fig.tight_layout(); fig.savefig(os.path.join(O, 'fig_training.pdf'))
print('written:', ', '.join(sorted(os.listdir(O))))
