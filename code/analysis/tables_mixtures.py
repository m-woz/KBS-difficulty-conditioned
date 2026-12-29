"""Tables of the mixtures, the gradient variance (closed form), the agreement of rankings and the trajectories, directly from the tables with one row per run. Usage: python tables_mixtures.py"""
from tables_common import *
import exact
import numpy as np, pandas as pd
from scipy import stats
NUM = {}
num = lambda x, nd=3: '$' + f'{x:+.{nd}f}'.replace('-0.' + '0' * nd, '0.' + '0' * nd).replace('+0.' + '0' * nd, '0.' + '0' * nd) + '$'
pv = lambda p: r'$<$.001' if p < .001 else (r'$>$.99' if p > .99 else f'{p:.3f}'.lstrip('0'))
tx = lambda m: m.replace(' (class weights)', ' (cw)').replace('delta', r'$\dt$')
def write(f, L): open(os.path.join(S, f), 'w').write('\n'.join(L) + '\n')
def tab(cap, lab, spec, head, rows, size=r'\scriptsize', sep='4pt'):
    return [r'\begin{table}[H]', r'\centering', r'\caption{' + cap + '}', r'\label{' + lab + '}', size, r'\setlength{\tabcolsep}{%s}' % sep, r'\begin{tabular}{@{}' + spec + '@{}}', r'\toprule'] + head + [r'\midrule'] + rows + [r'\bottomrule', r'\end{tabular}', r'\end{table}']
out = [r'\section{Mixtures, pair inversions and training trajectories}', r'\label{s:mix}',
       r'This section contains the complete results of the experiments on mixtures with known densities (Section~5.2 of the article) and the analyses behind it.', '']
# ---------------------------------------------------------------- K7: estimated posterior, gate, rounding (N = 2000)
K = pd.read_csv(paths.table('mixtures', 'first.csv')); k = ['d', 'ir', 'mu', 'rep']; pop = K[K.variant.str.startswith('pop')].groupby('variant').inv.mean()
n = K[~K.variant.str.startswith('pop')]; n = n.join(n[n.variant == 'uniform'].set_index(k)[['auc', 'tpr', 'fpr', 'tpr_B', 'fpr_B']], on=k, rsuffix='_u'); ms = ['auc', 'tpr', 'fpr', 'tpr_B', 'fpr_B']
for m in ms: n['d_' + m] = n[m] - n[m + '_u']
rows = []
for v, lab in [('true pbar', 'true $u$'), ('true pbar, shuffled', 'true $u$, shuffled'), ('KDE', r'estimate $\hat p$'), ('KDE + rounding', r'estimate $\hat p$, integer $k_i$'), ('KDE + rounding + gate', r'estimate $\hat p$, integer $k_i$, density gate')]:
    g = n[n.variant == v]; rows.append(' & '.join([lab] + [f"{num(g['d_' + m].mean())} ({g['d_' + m].sem():.3f})" for m in ms] + [f'{100 * g.frac_k0.mean():.1f}']) + r' \\')
NUM['k7'] = {v: {m: float(g['d_' + m].mean()) for m in ms} for v, g in n.groupby('variant')}; NUM['k7_pop'] = {a: float(100 * b) for a, b in pop.items()}
NUM['k7_band'] = dict(P1B=float(K.P1B.mean()), P0B=float(K.P0B.mean()))
out += [r'\paragraph{Estimated posterior, rounding and density gate} The first experiment uses $N=2000$ training and 20\,000 test objects, eight mixtures (Section~S12 of the supplement) and five repetitions.'
        r' The population minimiser of Eq.~(3) of the article is evaluated on the test objects with weights computed from the true posterior $u$ or from its estimate $\hat p$ at the same objects. An inversion is a pair of test objects whose scores are not ordered as $u$; it is counted among'
        r' 200\,000 random pairs with different $u$, and a tie of the scores counts as an inversion. The share is ' + f'{pop["pop: true pbar"] * 100:.1f}\\% with the true posterior, {pop["pop: KDE"] * 100:.1f}\\% with the estimate and {pop["pop: KDE + gate"] * 100:.1f}\\% with the estimate and the density gate.'
        r' Integer multiplicities are defined only for training objects and have no counterpart in the population. Table~\ref{tab:s-k7} gives the networks.'] + \
    tab(r'Networks on mixtures, $N=2000$: change against equal multiplicities, mean (standard error) over 40 runs. $\mathcal B$: rates among test objects with $t^\ast\le u<\frac12$, which contain ' + f'{100 * K.P1B.mean():.1f}\\% of the minority and {100 * K.P0B.mean():.1f}\\% of the majority objects on average;'
        r' last column: training minority objects without any added copy.', 'tab:s-k7', 'lrrrrrr', [r'Weights from & $\Delta$AUC & $\Delta$TPR & $\Delta$FPR & $\Delta$TPR in $\mathcal B$ & $\Delta$FPR in $\mathcal B$ & $k_i=0$ (\%) \\'], rows, sep='2.2pt') + ['']
# ---------------------------------------------------------------- K7b: convergence
D = pd.read_csv(paths.table('mixtures', 'convergence.csv')); key = ['d', 'ir', 'mu', 'N', 'rep', 'norm']; E = D.join(D[D.alloc == 'uniform'].set_index(key)[['auc', 'ap', 'tpr', 'fpr']], on=key, rsuffix='_u')
for m in ('auc', 'ap', 'tpr', 'fpr'): E['d_' + m] = E[m] - E[m + '_u']; E['t_' + m] = E['tr_' + m] - E[m + '_u']
rows = []; NUM['k7b'] = {}
for nm, nl in ((True, 'unit length'), (False, 'no normalisation')):
    for al, all_ in (('delta', r'difficulty'), ('shuffled', 'shuffled'), ('reversed', 'reversed')):
        for ir in (5, 20):
            for i, N in enumerate((500, 2000, 8000, 32000)):
                g = E[(E.norm == nm) & (E.alloc == al) & (E.ir == ir) & (E.N == N)]
                rows.append(' & '.join([nl if (al, ir, i) == ('delta', 5, 0) else '', all_ if (ir, i) == (5, 0) else '', str(ir) if i == 0 else '', f'{N:,}'.replace(',', r'\,')] + [num(g['d_' + m].mean()) for m in ('auc', 'ap', 'tpr', 'fpr')] + ([num(g.pop_tpr.mean()), num(g.pop_fpr.mean())] if i == 0 else ['', ''])
                                       + [num(g.t_ap.mean())]) + r' \\')
        rows.append(r'\addlinespace[2pt]')
for (nm, al, N), g in E.groupby(['norm', 'alloc', 'N']): NUM['k7b'][f'{nm}|{al}|{N}'] = {c: float(g[c].mean()) for c in ('d_auc', 'd_ap', 'd_tpr', 'd_fpr', 'pop_tpr', 'pop_fpr', 't_ap', 't_auc', 'auc', 'ap')}
for (nm, al, ir, N), g in E.groupby(['norm', 'alloc', 'ir', 'N']): NUM['k7b'][f'{nm}|{al}|{ir}|{N}'] = {c: float(g[c].mean()) for c in ('d_auc', 'd_ap', 'd_tpr', 'd_fpr', 'pop_tpr', 'pop_fpr')}
out += [r'\paragraph{Growing samples} The second experiment uses the true posterior, $N$ from 500 to 32\,000, 100 epochs clipped to $[300,10\,000]$ steps, and five repetitions of each mixture. The last column of Table~\ref{tab:s-k7b} predicts the change of AP from theory: the scores of the network with equal multiplicities are split into a monotone function'
        r' of $\operatorname{logit}u$ (isotonic regression) and a residual, the function is applied to $\log\psi(u)$ of the other allocation, and the residual is added back.'] + \
    ['{\\scriptsize\\setlength{\\tabcolsep}{4pt}', r'\begin{longtable}{@{}lllrrrrrrrr@{}}', r'\caption{Networks on mixtures with growing training size: change against equal multiplicities, means over 20 runs (four mixtures, five repetitions), population values of the shift, and change of AP predicted from the theoretical log-odds.}\label{tab:s-k7b}\\',
     r'\toprule Embedding & Allocation & $N_0/N_1$ & $N$ & $\Delta$AUC & $\Delta$AP & $\Delta$TPR & $\Delta$FPR & limit TPR & limit FPR & predicted $\Delta$AP \\ \midrule\endfirsthead', r'\toprule Embedding & Allocation & $N_0/N_1$ & $N$ & $\Delta$AUC & $\Delta$AP & $\Delta$TPR & $\Delta$FPR & limit TPR & limit FPR & predicted $\Delta$AP \\ \midrule\endhead', r'\bottomrule\endfoot'] + rows + [r'\end{longtable}}', '']
# ---------------------------------------------------------------- gradient variance
G = pd.read_csv(paths.table('variance', 'closed_form.csv')); rows = []; NUM['grad_maxdev'] = float(max((G.mc_loss / G.var_loss - 1).abs().max(), (G.mc_copies / G.var_copies - 1).abs().max())); NUM['grad'] = {}
for st, sl in (('start', 'after 1 step'), ('trained', 'after 1000 steps')):
    for i, ir in enumerate(sorted(G.ir.unique())):
        g = G[(G.state == st) & (G.ir == ir)]; NUM['grad'][f'{st}|{ir}'] = dict(ratio=float((g.var_loss / g.var_copies).mean()), mc=float((g.mc_loss / g.mc_copies).mean()))
        rows.append(' & '.join([sl if i == 0 else '', str(ir), f'{g.var_loss.mean():.4f}', f'{g.mc_loss.mean():.4f}', f'{g.var_copies.mean():.4f}', f'{g.mc_copies.mean():.4f}', f'{(g.var_loss / g.var_copies).mean():.2f}', f'{(g.mc_loss / g.mc_copies).mean():.2f}', f'{g.phi.iloc[0] * (1 + ir):.1f}']) + r' \\')
    rows.append(r'\addlinespace[2pt]')
out += [r'\paragraph{Gradient noise} Table~\ref{tab:s-grad} checks Proposition~2. For $N=1000$, $|B|=128$ and $m=4$ the gradients of all objects were computed at two states of a class-weighted network, and the variance formulas were compared with 2000 simulated steps per mechanism.'] + \
    tab(r'Variance of the stochastic gradient (trace) with loss weights and with copies, formula and simulation, means over five repetitions. Proposition~2 puts the change of sign of the minority part at $\varphi N/N_1=m=4$.', 'tab:s-grad', 'llrrrrrrr', [r' & & \multicolumn{2}{c}{loss weights} & \multicolumn{2}{c}{copies} & \multicolumn{2}{c}{ratio} & \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}', r'Network & $N_0/N_1$ & formula & simulated & formula & simulated & formula & simulated & $\varphi N/N_1$ \\'], rows) + ['']
# ---------------------------------------------------------------- pair inversions, top-k, plug-in
rp, rq = [], []; NUM['pairs'], NUM['plug'], NUM['top'] = {}, {}, {}
for e, el in (('kbs', 'KEEL'), ('kbs_ind', 'Ind.')):
    Q = pd.read_csv(paths.table(paths.GROUP[e], 'ranking')); A = Q[Q.kind == 'pairs'].groupby(['a', 'b', 'dataset'])[['dis_between', 'dis_within', 'top_between', 'top_within', 'gained', 'lost']].mean(); first = True
    D2, U, WB, IL = 'iw-BCE(delta)', 'iw-BCE(uniform)', 'wBCE', 'iw-loss(delta)'
    for a, b in [(D2, U), (D2, 'iw-BCE(shuffled delta)'), (D2, 'iw-BCE(reversed delta)'), (U, WB), (D2, IL), (D2, 'RF (class weights)')]:
        g = A.loc[(a, b)]; x = g.dis_between - g.dis_within; t = g.top_between - g.top_within; r = dict(between=float(g.dis_between.mean()), within=float(g.dis_within.mean()), excess=float(x.mean()), p=float(exact.wilcoxon(x).pvalue), top_between=float(g.top_between.mean()), top_within=float(g.top_within.mean()), top_p=float(exact.wilcoxon(t).pvalue), gained=float(g.gained.mean()), lost=float(g.lost.mean()))
        NUM['pairs'][f'{e}|{a}|{b}'] = r; f = lambda v: f'{100 * v:.1f}'
        rp.append(' & '.join([el if first else '', tx(a) + ' vs ' + tx(b), f(r['between']), f(r['within']), num(100 * r['excess'], 1), pv(r['p']), f(r['gained']), f(r['lost']), f(r['top_between']), f(r['top_within']), pv(r['top_p'])]) + r' \\'); first = False
    rp.append(r'\addlinespace[2pt]')
    L = Q[Q.kind == 'plugin']; M = L.groupby(['a', 'dataset'])[['pred_tpr', 'pred_fpr', 'obs_tpr', 'obs_fpr', 'wbar', 'ess', 'hard']].mean(); NUM['plug'][e + '|wbar'] = float(M.loc['delta'].wbar.mean())
    for a, b in (('delta', 'uniform'), ('delta', 'reversed')):
        d = M.loc[a] - M.loc[b]; q = {}
        for v in ('tpr', 'fpr'): s = stats.spearmanr(d['pred_' + v], d['obs_' + v], alternative='greater'); q[v] = dict(pred=float(d['pred_' + v].mean()), obs=float(d['obs_' + v].mean()), rho=float(s.statistic), p=float(s.pvalue))
        NUM['plug'][f'{e}|{a}|{b}'] = q; rq.append(' & '.join([el, r'difficulty $-$ ' + {'uniform': 'equal', 'reversed': 'reversed'}[b]] + [x for v in ('tpr', 'fpr') for x in (num(q[v]['pred']), num(q[v]['obs']), f"${q[v]['rho']:+.2f}$", pv(q[v]['p']))]) + r' \\')
    T = L.groupby(['a', 'dataset'])[[c for c in L.columns if c.startswith(('top_b', 'n1_b'))]].sum(); NUM['top'][e] = {}
    for b in range(4):
        sh = (T[f'top_b{b}'] / T[f'n1_b{b}'].where(T[f'n1_b{b}'] > 0)).unstack('a'); po = L.groupby('a')[[f'top_b{b}', f'n1_b{b}', f'pos1_b{b}', f'pos0_b{b}', f'n0_b{b}']].sum(); NUM['top'][e][b] = dict(pooled=(po[f'top_b{b}'] / po[f'n1_b{b}']).to_dict(), rec=(po[f'pos1_b{b}'] / po[f'n1_b{b}']).to_dict(), fpr=(po[f'pos0_b{b}'] / po[f'n0_b{b}']).to_dict(),
             mean=sh.mean().to_dict(), n=int(sh.dropna().shape[0]), p={c: float(exact.wilcoxon((sh['delta'] - sh[c]).dropna()).pvalue) for c in ('uniform', 'shuffled', 'reversed')}, share1=float(po[f'n1_b{b}'].iloc[0] / sum(L.groupby('a')[f'n1_b{j}'].sum().iloc[0] for j in range(4))), share0=float(po[f'n0_b{b}'].iloc[0] / sum(L.groupby('a')[f'n0_b{j}'].sum().iloc[0] for j in range(4))))
out += [r'\paragraph{Pairs ordered differently} For two models of the same test fold, Table~\ref{tab:s-pairs} counts the pairs of a minority and a majority object that the models order differently; a tie in one of them counts one half. The noise level is the same count for two seeds of one pipeline, averaged over both pipelines; between pipelines, runs with different seeds are compared.'
        r' For equal seeds the count splits into pairs gained and lost by the first pipeline, whose difference is the difference in AUC. Top-$k$ agreement is the overlap of the $k$ highest scores, $k$ being the number of minority objects in the test fold; objects tied at the cut share the remaining places.'] + \
    tab(r'Pairs ordered differently (\%) and top-$k$ agreement (\%), means over datasets; $p$: Wilcoxon test of the difference to the noise level.', 'tab:s-pairs', 'llrrrrrrrrr', [r' & & \multicolumn{4}{c}{pairs ordered differently} & \multicolumn{2}{c}{equal seeds} & \multicolumn{3}{c}{top-$k$ agreement} \\ \cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(l){9-11}', r'Data & Pipelines & between & seeds & excess & $p$ & gained & lost & between & seeds & $p$ \\'], rp, sep='3pt') + ['']
rows = []
for e, el in (('kbs', 'KEEL'), ('kbs_ind', 'Ind.')):
    for i, a in enumerate(('delta', 'uniform', 'shuffled', 'reversed')):
        t = NUM['top'][e]; rows.append(' & '.join([el if i == 0 else '', {'delta': 'difficulty', 'uniform': 'equal'}.get(a, a)] + [f"{100 * t[b][k][a]:.1f}" for k in ('pooled', 'rec', 'fpr') for b in range(4)]) + r' \\')
    t = NUM['top'][e]; rows += [' & '.join(['', r'\emph{share of the class}'] + [''] * 4 + [f"{100 * t[b]['share1']:.0f}" for b in range(4)] + [f"{100 * t[b]['share0']:.0f}" for b in range(4)]) + r' \\', r'\addlinespace[2pt]']
bh = ' & '.join([r'$<\frac14$', r'$[\frac14,\frac12)$', r'$[\frac12,\frac34)$', r'$\ge\frac34$'] * 3)
out += [r'\paragraph{Where the changes occur} Table~\ref{tab:s-band} splits the test objects by the estimated posterior $\hat p$ computed from the training fold. The bands only approximate the sets $\mathcal B$ and $\mathcal B_{\mathrm{rev}}$ of the theory, which are defined by the true posterior.'] + \
    tab(r'Copies in the batch, four allocations: share (\%) of the minority objects of a band that are among the $k$ highest scores of their fold, and share of the minority and majority objects labelled as minority at threshold 0.5; objects pooled over datasets, folds and seeds.', 'tab:s-band', 'll' + 'r' * 12, [r' & & \multicolumn{4}{c}{minority in the top $k$, $\hat p$} & \multicolumn{4}{c}{TPR, $\hat p$} & \multicolumn{4}{c}{FPR, $\hat p$} \\ \cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(l){11-14}', r'Data & Allocation & ' + bh + r' \\'], rows, sep='3pt') + ['']
out += [r'\paragraph{Predicted and observed shift} For every fold, the plug-in rule labels a test object as minority if $c(\hat p)\,\hat p/(1-\hat p)\ge1$, with $c$ from the allocation weights of the training fold; Table~\ref{tab:s-plug} compares the resulting change of the rates with that of the networks.'] + \
    tab(r'Shift of TPR and FPR between two allocations: predicted by the plug-in rule, observed for the networks at threshold 0.5, and one-sided Spearman correlation of the two over datasets.', 'tab:s-plug', 'llrrrrrrrr', [r' & & \multicolumn{4}{c}{TPR} & \multicolumn{4}{c}{FPR} \\ \cmidrule(lr){3-6}\cmidrule(l){7-10}', r'Data & Allocations & predicted & observed & $\varrho$ & $p$ & predicted & observed & $\varrho$ & $p$ \\'], rq) + ['']
# ---------------------------------------------------------------- K10
f = paths.table('keel', 'trajectory')
if os.path.exists(f):
    J = pd.read_csv(f); W = J.groupby(['alloc', 'step', 'dataset'])[['tr_rec', 'tr_fpr', 'tpr', 'fpr', 'auc', 'ap']].mean(); d = W.loc['delta'] - W.loc['reverse']; du = W.loc['delta'] - W.loc['uniform']; rows = []; NUM['k10'] = {}
    for st in sorted(J.step.unique()):
        g = d.loc[st]; u = W.loc[('uniform', st)]; ug = du.loc[st]; NUM['k10'][int(st)] = {**{f'd_{c}': float(g[c].mean()) for c in g.columns}, **{f'u_{c}': float(u[c].mean()) for c in u.columns}, **{f'du_{c}': float(ug[c].mean()) for c in ug.columns}, **{f'se_{c}': float(g[c].sem()) for c in g.columns}}
        rows.append(' & '.join([f'{st:,}'.replace(',', r'\,'), f'{100 * u.tr_rec.mean():.1f}', f'{100 * u.tr_fpr.mean():.1f}', f'{u.auc.mean():.3f}', f'{u.ap.mean():.3f}'] + [num(g[c].mean()) for c in ('tpr', 'fpr', 'auc', 'ap')] + [num(ug[c].mean()) for c in ('tpr', 'fpr', 'auc', 'ap')]) + r' \\')
    early = d.tpr.unstack('step')[[20, 50, 100]].mean(axis=1); late = d.tpr.unstack('step')[[1000, 2000, 3000]].mean(axis=1); Q = pd.read_csv(paths.table('keel', 'ranking')); M = Q[Q.kind == 'plugin'].groupby(['a', 'dataset'])[['pred_tpr', 'pred_fpr']].mean(); pr = (M.loc['delta'] - M.loc['reversed'])
    s = stats.spearmanr(pr.pred_tpr.reindex(early.index), early, alternative='greater'); ef = d.fpr.unstack('step')[[20, 50, 100]].mean(axis=1); s2 = stats.spearmanr(pr.pred_fpr.reindex(ef.index), ef, alternative='greater')
    NUM['P10'] = dict(early=float(early.mean()), late=float(late.mean()), p=float(exact.wilcoxon(early - late, alternative='greater').pvalue), pos=int((early > late).sum()), n=len(early), rho=float(s.statistic), rho_p=float(s.pvalue), rho_fpr=float(s2.statistic), rho_fpr_p=float(s2.pvalue), pred=float(pr.pred_tpr.mean()), early_fpr=float(ef.mean()), late_fpr=float(d.fpr.unstack('step')[[1000, 2000, 3000]].mean(axis=1).mean()))
    out += [r'\paragraph{Training trajectories} Table~\ref{tab:s-traj} follows three networks per fold (difficulty, equal and reversed allocation; 56 KEEL datasets, 10 folds, two seeds) from 10 to 3000 steps.'] + \
        tab(r'Training trajectories on KEEL: recall and false-positive rate on the training part (\%), AUC and AP on the test part for equal multiplicities; difference between allocations on the test part at threshold 0.5.', 'tab:s-traj', 'rrrrrrrrrrrrr', [r' & \multicolumn{4}{c}{equal multiplicities} & \multicolumn{4}{c}{difficulty $-$ reversed} & \multicolumn{4}{c}{difficulty $-$ equal} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-13}', r'Steps & train TPR & train FPR & AUC & AP & TPR & FPR & AUC & AP & TPR & FPR & AUC & AP \\'], rows, sep='3.2pt') + ['']
write('extra.tex', out); json.dump(NUM, open(os.path.join(S, 'mixtures_numbers.json'), 'w'), indent=1); print({k: v for k, v in NUM.items() if k in ('k7_pop', 'k7_band', 'grad_maxdev', 'P10')}); print(json.dumps(NUM['top']['kbs'][3])[:900]); print(json.dumps(NUM['top']['kbs_ind'][3])[:900])
