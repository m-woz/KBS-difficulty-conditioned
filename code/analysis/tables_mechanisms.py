"""Tables of the threshold rules (first version), the 2 x 2 x 2 design, the order of the weights, copies per draw, gradient variance and mixtures. Usage: python tables_mechanisms.py (after tables_benchmarks.py)"""
from tables_common import *
N2, NK = numbers('benchmarks'), numbers('mechanisms'); N = N2; K, I = N2['kbs'], N2['kbs_ind']; k, i = NK['kbs'], NK['kbs_ind']

# ---- article: threshold transfer with the vote
SEL = ['plain', WB, IL, U, D2, SH, RV, 'SMOTE->net', 'Focal', 'LA', 'LDAM-DRW', 'CB', 'RF (class weights)', 'SMOTE->RF', 'SVM', 'LightGBM (class weights)']
def thr_rows(E, e, sel):
    R = []
    for m in sel:
        if m not in e['thr'] or m not in E['means']: continue
        if m in ('RF (class weights)', 'RF') and 'RF' not in R[-1]: R.append(GAP)
        a, z = e['thr'][m], E['means'][m]; R.append(L_(tex(m), u3(z['G@05']), u3(a['G@raw']), u3(a['G@own']), u3(a['G@vote']), u3(a['G@rate']), u3(a['G@oracle']), pc(a['allpos@raw']), pc(a['allneg@raw']), pc(a['single@vote']), pc(a['single@rate']), u3(a['F1F@raw']), u3(a['F1F@vote'])))
    return R
HT = [r' & \multicolumn{6}{c}{G-mean with threshold} & \multicolumn{4}{c}{one class (\%)} & \multicolumn{2}{c}{F1} \\ \cmidrule(r){2-7}\cmidrule(lr){8-11}\cmidrule(l){12-13}', r' & & & no & & & & \multicolumn{2}{c}{$t_G$} & & & & \\ \cmidrule(lr){8-9}',
      r'Pipeline & 0.5 & $t_G$ & refit & vote & rate & oracle & min. & maj. & vote & rate & $t_F$ & vote \\']
table(os.path.join(T, 'tab_thr.tex'), r'Threshold transfer on KEEL. G-mean at the default threshold; at $t_G$, chosen on the pooled held-out scores of the inner models and applied to the refitted model; for each inner model with the threshold chosen on its own held-out scores, mean of the three (no refit) and'
      r' majority vote of the three (vote); at the score exceeded by the same share of test objects as of training objects at $t_G$ (rate, uses the unlabelled test scores); at the best threshold on the test labels (oracle, an optimistic bound). One class: share of the fold--seed runs in which all objects are labelled as minority or as majority. F1:'
      r' thresholds chosen for F1.', 'tab:thr', 'lrrrrrrrrrrrr', HT, thr_rows(K, k, SEL), '!tbp', sep='2.5pt')
for E, e, nm, t in ((K, k, 'kbs', 'KEEL, all pipelines'), (I, i, 'ind', 'the independent tasks')):
    table(os.path.join(S, f'vote_{nm}.tex'), f'Majority vote of the inner models, {t}. Columns as in Table~2 of the article.', f'tab:s-vote-{nm}', 'lrrrrrrrrrrrr', HT, thr_rows(E, e, ORDER), sep='3.4pt')

# ---- article: mechanism under four conditions
CO = (('usual', lambda z: z, 'usual|'), ('constant divisor', fx, 'fixed|'), ('no normalisation', nn, 'usual|'), ('both', fn, 'fixed|')); rows = []
for l, wl in (('class', 'class level'), ('object', 'object level')):
    for j, (m, ml) in enumerate((('F1@tF1', r'F1($t_F$)'), ('AP', 'AP'))):
        for q, (cl, _, tag) in enumerate(CO):
            c = []
            for e in (k, i):
                r = e['norm_inter'].get(tag + m)
                r = r[l]['on' if q < 2 else 'off'] if r else None; c += [n3(r['d']), ci(r['ci90']), pv(r['p'])] if r else [''] * 3
            rows.append(L_(wl if q == j == 0 else '', ml if q == 0 else '', cl, *c))
        c = []
        for e in (k, i):
            r = e['norm_inter'].get('fixed|' + m); r = r[l]['inter'] if r else None; c += [n3(r['d']), ci(r['ci90']), pv(r['p'])] if r else [''] * 3
        rows.append(L_('', '', r'\emph{difference}', *c))
    if l == 'class': rows.append(GAP)
table(os.path.join(T, 'tab_cond.tex'), r'Effect of the mechanism, copies in the batch minus weights in the loss, under four conditions: usual implementation, constant divisor of the loss (same expected gradient, Proposition~\ref{prop:limit}a), embedding without normalisation, and both. Difference: effect with minus effect without'
      r' normalisation, both at the constant divisor. Mean over datasets, 90\% CI, uncorrected two-sided Wilcoxon $p$; corrected tests are given in the text and in Supplementary Section~S8.', 'tab:cond', 'lllrcrrcr', [r' & & & \multicolumn{3}{c}{KEEL (56)} & \multicolumn{3}{c}{Independent (23)} \\ \cmidrule(r){4-6}\cmidrule(l){7-9}', r'Weights & Measure & Condition & mean & 90\% CI & $p$ & mean & 90\% CI & $p$ \\'], rows, '!tbp', sep='2.6pt')

# ---- hypotheses H1-H4: to the supplement
t = open(os.path.join(T, 'tab_k3.tex')).read().replace('[!tbp]', '[H]').replace('tab:k3', 'tab:s-k3'); open(os.path.join(S, 'k3.tex'), 'w').write(t)

# ---- supplement: AP margin
rows = []
for e, lab in ((k, 'KEEL'), (i, 'Ind.')):
    for q, r in enumerate(e['margin']): rows.append(L_(lab if q == 0 else '', tex(r.get('a', D2)) + ' $-$ ' + tex(r['b']), num(r['d']), ci(r['ci90'], 4), pv(r['tost']), pv(r['tost01'])))
    rows.append(GAP)
table(os.path.join(S, 'margin.tex'), r'Differences in AP: equivalence tests (TOST) with the prespecified margin of 0.02 and with 0.01.', 'tab:s-margin', 'llrcrr', [r'Data & Difference & mean & 90\% CI & $p_{\mathrm{eq}}$, $\pm0.02$ & $p_{\mathrm{eq}}$, $\pm0.01$ \\'], rows[:-1])

# ---- supplement: counts of failures
rows = []
for m in ORDER + [fx(q) for q in (WB, IL, U, D2, SH, RV, RG)] + [nn(q) for q in (WB, IL, U, D2, RV)] + [fn(q) for q in (WB, IL, U, D2)]:
    if m not in k['fail_counts']: continue
    a, b = k['fail_counts'][m], i['fail_counts'].get(m); f = lambda z: [f"{z['runs']}/{z['n']}", f"{z['folds']}/{z['nf']}", str(z['ds'])] if z else [''] * 3
    if a['n'] != 1680: continue
    if m in (fx(WB), nn(WB), fn(WB)): rows.append(GAP)
    rows.append(L_(tex(m), *f(a), *f(b)))
table(os.path.join(S, 'fail_counts.tex'), r'Single-class predictions of the refitted model at $t_G$: runs (fold and seed), outer folds with at least one such run, and datasets. $^{c}$: constant divisor of the loss; $^{u}$: embedding without normalisation.', 'tab:s-fail', 'lrrrrrr', [r' & \multicolumn{3}{c}{KEEL} & \multicolumn{3}{c}{Independent tasks} \\ \cmidrule(r){2-4}\cmidrule(l){5-7}', r'Pipeline & runs & folds & datasets & runs & folds & datasets \\'], rows)

# ---- supplement: cosine scale
rows = []
for e, lab in ((k, 'KEEL'), (i, 'Ind.')):
    first = True
    for part in 'abc':
        for m in e['thr_parts'].get(part, []):
            a = e['thr'][m]; r = next(z for z in e[f'P11|{part}']['single'] if z['a'] == m); g = next(z for z in e[f'P11|{part}']['G'] if z['a'] == m)
            rows.append(L_(lab if first else '', tex(m), pc(a['allpos@raw']), pc(a['allneg@raw']), pc(a['allpos@q']), pc(a['allneg@q']), pv(r['p_holm']), pc(a['single@vote']), u3(a['G@raw']), u3(a['G@q']), pv(g['p_holm']), u3(a['G@own']), u3(a['G@vote']), u3(a['G@rate']), u3(a['F1F@raw']), u3(a['F1F@q']), u3(a['F1F@vote']))); first = False
    rows.append(GAP)
table(os.path.join(S, 'cosine.tex'), r'Threshold on the cosine scale, $t_q$, against the other rules. One class: share of runs (\%) labelled entirely as minority or majority; $p_H$: one-sided Wilcoxon tests of $t_q$ against $t_G$ (fewer single-class runs, higher G-mean), Holm within a group of networks. $^{c}$: constant divisor of the loss.', 'tab:s-cos',
      'llrrrrrrrrrrrrrrr', [r' & & \multicolumn{6}{c}{one class (\%)} & \multicolumn{6}{c}{G-mean} & \multicolumn{3}{c}{F1} \\ \cmidrule(lr){3-8}\cmidrule(lr){9-14}\cmidrule(l){15-17}', r' & & \multicolumn{2}{c}{$t_G$} & \multicolumn{2}{c}{$t_q$} & & & & & & no & & & & & \\', r'Data & Network & min. & maj. & min. & maj. & $p_H$ & vote & $t_G$ & $t_q$ & $p_H$ & refit & vote & rate & $t_F$ & $t_q$ & vote \\'], rows[:-1], size=r'\tiny', sep='2.6pt')

# ---- supplement: mechanism and allocation under every threshold rule
RN = {'raw': r'$t_F$, refitted', 'q': r'$t_q$, refitted', 'own': 'no refit', 'vote': 'vote', 'rate': 'rate'}; TN = {'usual': 'usual', 'fixed': 'constant divisor', 'nonorm': 'no normalisation', 'fixed_nonorm': 'both'}
rows = []
for tag in TN:
    first = True
    for q in RN:
        if f'{tag}|{q}|class' not in k['mech_rule']: continue
        c = []
        for e in (k, i):
            for l in ('class', 'object'): r = e['mech_rule'].get(f'{tag}|{q}|{l}'); c += [n3(r['F1']['d']) + ' ' + ci(r['F1']['ci90']), pv(r['F1']['tost'])] if r else ['', '']
        rows.append(L_(TN[tag] if first else '', RN[q], *c)); first = False
    if not first: rows.append(GAP)
table(os.path.join(S, 'mech_rules.tex'), r'Effect of the mechanism on F1 (copies minus loss weights) under different ways to transfer a threshold chosen for F1: mean over datasets with 90\% CI and equivalence test with margin 0.02. This analysis was not prespecified.', 'tab:s-mechrule', 'llcrcrcrcr',
      [r' & & \multicolumn{4}{c}{KEEL} & \multicolumn{4}{c}{Independent tasks} \\ \cmidrule(lr){3-6}\cmidrule(l){7-10}', r' & & \multicolumn{2}{c}{class level} & \multicolumn{2}{c}{object level} & \multicolumn{2}{c}{class level} & \multicolumn{2}{c}{object level} \\', r'Condition & Threshold & mean [90\% CI] & $p_{\mathrm{eq}}$ & mean [90\% CI] & $p_{\mathrm{eq}}$ & mean [90\% CI] & $p_{\mathrm{eq}}$ & mean [90\% CI] & $p_{\mathrm{eq}}$ \\'], rows[:-1], size=r'\tiny', sep='1.6pt')

# ---- supplement: interaction mechanism x normalisation with family intervals
rows = []
for e, lab in ((k, 'KEEL'), (i, 'Ind.')):
    first = True
    for tag, tl in (('usual', 'usual'), ('fixed', 'constant')):
        for m, ml in (('F1@tF1', 'F1($t_F$)'), ('AP', 'AP'), ('AUC', 'AUC'), ('G@tG', 'G($t_G$)')):
            z = e['norm_inter'].get(f'{tag}|{m}')
            if not z: continue
            for l in ('class', 'object', 'mean'): r = z[l]['inter']; rows.append(L_(lab if first else '', tl if m == 'F1@tF1' and l == 'class' else '', ml if l == 'class' else '', {'mean': 'both'}.get(l, l), num(r['d']), ci(r['ci90']), pv(r['p']), num(r['fam']), ci(r['fam_ci95']))); first = False
    rows.append(GAP)
table(os.path.join(S, 'norm_inter.tex'), r'Interaction of the mechanism with the normalisation: effect of copies against loss weights with a normalised embedding minus the same effect without normalisation. Divisor: usual or constant.', 'tab:s-norminter', 'lllllrcrrc'.replace('lllllrcrrc', 'llllrcrrc'),
      [r'Data & Divisor & Measure & Weights & mean & 90\% CI & $p$ & family mean & 95\% CI \\'], rows[:-1], sep='3pt')

# ---- supplement: P4 and P9
rows = []
for e, lab in ((k, 'KEEL'), (i, 'Ind.')):
    for q, l in enumerate(('class', 'object')):
        for m, ml in (('F1@tF1', 'F1($t_F$)'), ('AP', 'AP')): r = e['P4'][f'{l}|{m}']; rows.append(L_(lab if q == 0 and m == 'F1@tF1' else '', l if m == 'F1@tF1' else '', ml, *[v for w in ('all', 'pos') for v in (str(r[w]['n']), num(r[w]['rho'], 2), pv(r[w]['p']))]))
    rows.append(GAP)
table(os.path.join(S, 'p4.tex'), r'Prediction P4: one-sided Spearman correlation over datasets between the ratio of the minority terms of the two variances and the advantage of copies, constant divisor; with all datasets and without those whose training part fits into one batch ($\varphi=0$, ratio zero).', 'tab:s-p4', 'lllrrrrrr', [r' & & & \multicolumn{3}{c}{all datasets} & \multicolumn{3}{c}{$\varphi>0$} \\ \cmidrule(lr){4-6}\cmidrule(l){7-9}', r'Data & Weights & Measure & $n$ & $\varrho$ & $p$ & $n$ & $\varrho$ & $p$ \\'], rows[:-1])
rows = []
for q, z in NK['P9'].items():
    a, b = q.split('|')
    if b == 'shuffled': continue
    for j, m in enumerate(('ap', 'auc', 'tpr', 'fpr')): r = z[m]; rows.append(L_({'norm': 'unit length', 'nonorm': 'no normalisation'}[a] if j == 0 and b == 'delta' else '', {'delta': 'difficulty', 'reversed': 'reversed'}[b] if j == 0 else '', m.upper(), num(r['obs'], 3), num(r['pred'], 3), f"{r['sign']}/{r['cells']}", u3(r['mae']), u3(r['zero'])))
table(os.path.join(S, 'p9.tex'), r'Prediction P9: change of four measures against equal multiplicities on mixtures, observed and predicted by the theoretical log-odds combined with the residuals of the equal allocation. Means over the eight cells $N_0/N_1\times N$; sign: cells in which the sign is right; MAE: mean absolute error of the prediction and of the forecast ``no change''.', 'tab:s-p9', 'lllrrrrr',
      [r'Embedding & Allocation & Measure & observed & predicted & sign & MAE & MAE, no change \\'], rows)

# ---- supplement: trajectories, two contrasts, early and late
rows = []; AN = {'delta': 'difficulty', 'reverse': 'reversed', 'uniform': 'equal'}
for q, z in NK['traj'].items():
    a, b = q.split('|')
    for j, m in enumerate(('tpr', 'fpr', 'ap', 'auc')): r = z[m]; rows.append(L_(f'{AN[a]} $-$ {AN[b]}' if j == 0 else '', m.upper(), num(r['early']['d'], 4), ci(r['early']['ci90'], 4), pv(r['early']['p']), num(r['late']['d'], 4), ci(r['late']['ci90'], 4), pv(r['late']['p'])))
table(os.path.join(S, 'traj2.tex'), r'Training trajectories: differences between allocations averaged over an early and a late window, 56 KEEL datasets, 90\% CI and two-sided Wilcoxon test.', 'tab:s-traj2', 'llrcrrcr', [r' & & \multicolumn{3}{c}{steps 20, 50, 100} & \multicolumn{3}{c}{steps 1000, 2000, 3000} \\ \cmidrule(lr){3-5}\cmidrule(l){6-8}', r'Difference & Measure & mean & 90\% CI & $p$ & mean & 90\% CI & $p$ \\'], rows)

# ---- supplement: number of copies per draw and variances
if 'm_effect' in k:
    rows = []
    for e, lab in ((k, 'KEEL'), (i, 'Ind.')):
        for q, l in enumerate(('uniform', 'delta')):
            for j, (m, ml) in enumerate((('F1@tF1', 'F1($t_F$)'), ('G@tG', 'G($t_G$)'), ('AP', 'AP'), ('AUC', 'AUC'))): r = e['m_effect'][f'{l}|{m}']; rows.append(L_(lab if q == j == 0 else '', {'uniform': 'equal', 'delta': 'difficulty'}[l] if j == 0 else '', ml, *[u3(v) for v in r['means']], num(r['d'], 4), ci(r['ci90'], 4), pv(r['p']), pv(r['tost01'])))
        rows.append(GAP)
    table(os.path.join(S, 'm_effect.tex'), r'Number $m$ of copies per drawn object, constant divisor: means over datasets, difference between $m=1$ and $m=8$ with 90\% CI, two-sided Wilcoxon test and equivalence test with margin 0.01.', 'tab:s-m', 'lllrrrrcrr', [r'Data & Allocation & Measure & $m=1$ & $m=4$ & $m=8$ & $m{=}1$ $-$ $m{=}8$ & 90\% CI & $p$ & $p_{\mathrm{eq}}$ \\'], rows[:-1], sep='3.4pt')
if 'var' in k:
    rows = []
    for e, lab in ((k, 'KEEL'), (i, 'Ind.')):
        for q, (key, r) in enumerate(e['var'].items()):
            l, s = key.split('|'); f = lambda v: f'{v[2]:.2f} [{v[1]:.2f}, {v[3]:.2f}]'; rows.append(L_(lab if q == 0 else '', {'uniform': 'equal', 'delta': 'difficulty'}[l] if s == '100' else '', s, f(r['ratio81']), f(r['ratio_l4']), pc(r['share_copies_less']), num(r['P13b']['rho'], 2), pv(r['P13b'].get('p_holm', r['P13b']['p'])), num(r['adv']['rho'], 2), pv(r['adv']['p'])))
        rows.append(GAP)
    table(os.path.join(S, 'var_bench.tex'), r'Variance of the stochastic gradient of benchmark networks after 100 and 1000 steps (dropout off): median and quartiles over datasets of the ratio $V_{m=8}/V_{m=1}$ and of the ratio of loss weights to copies with $m=4$; share of datasets on which copies are less noisy; one-sided Spearman correlation over datasets of the first ratio with the loss of F1($t_F$) from $m=1$ to $m=8$ (P13b; Holm at 1000 steps) and of the second with the advantage of copies.',
          'tab:s-varbench', 'lllccrrrrr', [r' & & & \multicolumn{2}{c}{ratio of variances} & less & \multicolumn{2}{c}{loss of F1} & \multicolumn{2}{c}{advantage} \\ \cmidrule(lr){4-5}\cmidrule(lr){7-8}\cmidrule(l){9-10}', r'Data & Allocation & Steps & $m=8$ / $m=1$ & loss / $m=4$ & noisy (\%) & $\varrho$ & $p$ & $\varrho$ & $p$ \\'], rows[:-1], sep='3.4pt')
if 'var_mix' in NK:
    rows = []; prev = None
    for r in NK['var_mix']:
        h = (r['steps'], r['dropout'])
        if prev and h != prev: rows.append(GAP)
        rows.append(L_(str(r['steps']) if not prev or prev[0] != h[0] else '', ('on' if r['dropout'] else 'off') if h != prev else '', str(r['ir']), *[f"{r[c]:.3g}" if r[c] >= .001 else f"{r[c]:.2g}" for c in ('V_loss', 'V_1', 'V_4', 'V_8')], f"{r['V_loss'] / r['V_4']:.2f}", f"{r['V_8'] / r['V_1']:.2f}")); prev = h
    table(os.path.join(S, 'var_mix.tex'), r'Variance of the stochastic gradient on mixtures ($N=1000$) from 1000 simulated steps with dropout off and on, means over five repetitions.', 'tab:s-varmix', 'llrrrrrrr', [r' & & & \multicolumn{4}{c}{variance (trace)} & \multicolumn{2}{c}{ratio} \\ \cmidrule(lr){4-7}\cmidrule(l){8-9}', r'Steps & Dropout & $N_0/N_1$ & loss weights & $m=1$ & $m=4$ & $m=8$ & loss / $m=4$ & $m=8$ / $m=1$ \\'], rows)

# ---- supplement: reversed allocation with gate
if 'gate' in k:
    rows = []; G = (('rv_minus_rg', r'reversed $-$ reversed with gate'), ('rv_minus_u', r'reversed $-$ equal'), ('rg_minus_u', r'reversed with gate $-$ equal'), ('d_minus_rv', r'difficulty $-$ reversed'), ('d_minus_rg', r'difficulty $-$ reversed with gate'), ('d_minus_sh', r'difficulty $-$ shuffled'), ('d_minus_u', r'difficulty $-$ equal'))
    for q, l in G: rows.append(L_(l, *[v for e in (k, i) for v in (num(e['gate'][q]['d'], 4), ci(e['gate'][q]['ci90'], 4), pv(e['gate'][q]['p']))]))
    table(os.path.join(S, 'gate.tex'), r'Reversed allocation in which gated objects keep the minimum weight: differences in AP, constant divisor, 90\% CI and two-sided Wilcoxon test.', 'tab:s-gate', 'lrcrrcr', [r' & \multicolumn{3}{c}{KEEL} & \multicolumn{3}{c}{Independent tasks} \\ \cmidrule(lr){2-4}\cmidrule(l){5-7}', r'Difference & mean & 90\% CI & $p$ & mean & 90\% CI & $p$ \\'], rows)

# ---- supplement: residuals on mixtures
if 'mix' in NK:
    Z = NK['mix']; BN = [r'$u\le0.5$', r'$0.5<u\le0.75$', r'$0.75<u\le0.975$', r'$u>0.975$']; rows = []; prev = None
    for r in Z['bins']:
        h = (r['norm'], r['alloc']); 
        if prev and h != prev: rows.append(GAP)
        rows.append(L_({1: 'unit length', 0: 'no normalisation'}[r['norm']] if not prev or prev[0] != h[0] else '', {'delta': 'difficulty', 'uniform': 'equal'}.get(r['alloc'], r['alloc']) if h != prev else '', BN[r['bin']], f"{r['slope_u']:.2f}", f"{r['slope_psi']:.2f}", f"{r['res_sd']:.2f}", f"{r['ratio']:.2f}", pc(r['inv']), num(100 * r['d_inv'], 2), num(r['d_ap'], 4))); prev = h
    table(os.path.join(S, 'mix_bins.tex'), r'Networks on mixtures by interval of the true balanced posterior, means over eight mixtures, four sizes $N$ and five repetitions. Slope of the network log-odds on $\operatorname{logit}u$ and on $\log\psi(u)$; standard deviation of the residuals from the monotone fit and its ratio to equal multiplicities (geometric mean); share (\%) of the majority objects ranked above a minority object of the interval and its change; contribution of the interval to the change of AP.',
          'tab:s-mixbins', 'lllrrrrrrr', [r' & & & \multicolumn{2}{c}{slope on} & \multicolumn{2}{c}{residual} & \multicolumn{2}{c}{majority above} & \\ \cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}', r'Embedding & Allocation & Interval & $\operatorname{logit}u$ & $\log\psi$ & SD & ratio & share & change & $\Delta$AP \\'], rows, sep='3.4pt')
    rows = []
    for n_ in (1, 0):
        for a in ('delta', 'reversed'):
            for j, m in enumerate(('ap', 'auc', 'tpr', 'fpr')): r = Z[f'P14b|{n_}|{a}|{m}']; rows.append(L_({1: 'unit length', 0: 'no normalisation'}[n_] if a == 'delta' and j == 0 else '', {'delta': 'difficulty'}.get(a, a) if j == 0 else '', m.upper(), num(r['obs'], 3), *[v for w in ('own_none', 'own_res', 'own_map') for v in (num(r[w]['pred'], 3), u3(r[w]['mae']))], u3(r['zero']), pv(r['p'])))
    table(os.path.join(S, 'mix_pred.tex'), r'Change of four measures against equal multiplicities predicted from the log-odds, separate samples for the fit and the evaluation; MAE over the 32 cells (mixture and $N$). Map and residuals of the equal allocation (as in P9); the same map with the residuals of the network itself; map of the network with the residuals of the equal allocation. $p$: one-sided Wilcoxon test over the eight mixtures that the second error is smaller than the first (P14b concerns AP of the difficulty allocation).',
          'tab:s-mixpred', 'lllrrrrrrrrr', [r' & & & & \multicolumn{2}{c}{equal, equal} & \multicolumn{2}{c}{own residuals} & \multicolumn{2}{c}{own map} & no change & \\ \cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}', r'Embedding & Allocation & Measure & observed & pred. & MAE & pred. & MAE & pred. & MAE & MAE & $p$ \\'], rows, sep='3.2pt')

# ---- main results: selected pipelines in the article, all of them in the supplement
def main_table(path, sel, cap, lab, pos, sep):
    cK, cI = ['AUC', 'AP', 'G@05', 'F1@05', 'G@tG', 'F1@tF1', 'single@tG'], ['AUC', 'AP', 'F1@tF1', 'single@tG']; best = lambda E, c: max(round(E['means'][m][c], 3) for m in sel if m in E['means']); rows = []
    for m in sel:
        if m in BRK or (m == 'RF (class weights)' and 'RF' not in sel) or (m == 'SVM' and 'RF' not in sel and False): rows.append(GAP)
        row = [tex(m)]
        for E, cs in ((K, cK), (I, cI)):
            for c in cs: v = E['means'][m][c] if m in E['means'] else None; row.append('' if v is None else pc(v) if c == 'single@tG' else (r'\textbf{%s}' % f'{v:.3f}'.lstrip('0') if round(v, 3) == best(E, c) else u3(v)))
        rows.append(L_(*row))
    table(path, cap, lab, 'l' + 'r' * 7 + r'@{\hspace{8pt}}' + 'r' * 4, [r' & \multicolumn{7}{c}{KEEL (56)} & \multicolumn{4}{c}{Independent (23)} \\ \cmidrule(r){2-8}\cmidrule(l){9-12}', r' & & & \multicolumn{2}{c}{0.5} & \multicolumn{3}{c}{chosen threshold} & & & \multicolumn{2}{c}{chosen} \\ \cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(l){11-12}',
          r'Pipeline & AUC & AP & G & F1 & G & F1 & fail & AUC & AP & F1 & fail \\'], rows, pos, sep=sep)
CM = r'Means over datasets (10 folds, 3 seeds). G: G-mean; 0.5: default threshold; chosen threshold: G at $t_G$ and F1 at $t_F$, both from inner cross-validation; fail: share of the fold--seed runs (\%) in which $t_G$ labels all objects as one class; cw: class weights. Best value in bold.'
main_table(os.path.join(T, 'tab_main.tex'), ['plain', WB, IL, U, D2, SH, RV, KN, 'SMOTE->net', 'Focal', 'LA', 'LDAM-DRW', 'CB', 'RF (class weights)', 'SMOTE->RF', 'SVM', 'LightGBM (class weights)'], r'Results on the 56 KEEL datasets and the 23 independent tasks; all pipelines are in Supplementary Section~S8. ' + CM, 'tab:main', '!tbp', '3.7pt')
main_table(os.path.join(S, 'main_all.tex'), ORDER, 'Results of all pipelines. ' + CM, 'tab:s-main', 'H', '4pt')
# ---- outcomes of P11-P14, appended to the table of the second revision
if 'mix' in NK and 'P13a' in k:
    q = os.path.join(S, 'outcomes.tex'); t = open(q).read(); t = t.split('% K11')[0].rstrip() if '% K11' in t else t[:t.index(r'\bottomrule')].rstrip(); t = t.replace('Predictions of the second protocol and their outcomes.', 'Predictions of the second (P1--P10) and the third protocol (P11--P14) and their outcomes. Values without a benchmark are means over the mixtures.')
    t = t.replace(' & weakly ', r' & weakly, not without the datasets with $\varphi=0$ ')
    A = []; a = lambda *c: A.append(L_(*c)); Zm = NK['mix']; rg = lambda v, f=pc: f'{f(min(v))}--{f(max(v))}'
    for e, lab in ((k, 'KEEL'), (i, 'independent')):
        v = [x for pt in 'abc' for x in e[f'P11|{pt}']['allpos_q'].values()]; a('P11a' if e is k else '', r'fewer than 1\% all-minority runs with $t_q$' if e is k else '', lab, rg(v) + r'\% of the runs of a network', f'no, met by {sum(x < .01 for x in v)} of {len(v)} networks')
        z = e['P11|a']['pooled']; a('', 'refuted unless single-class runs are halved' if e is k else '', lab + ', four networks', f"{pc(z['raw'])}\\% $\\to$ {pc(z['q'])}\\%", 'not refuted')
    for e, lab in ((k, 'KEEL'), (i, 'independent')):
        v = [r for pt in 'abc' for r in e[f'P11|{pt}']['G']]; s_ = sum(r['p_holm'] < .05 for r in v); a('P11b' if e is k else '', r'higher G-mean with $t_q$ than with $t_G$' if e is k else '', lab, f"{num(min(r['d'] for r in v), 3)} to {num(max(r['d'] for r in v), 3)}", f"{s_} of {len(v)} networks significant")
    for e, lab in ((k, 'KEEL'), (i, 'independent')):
        v = [e['P11c'][f'q|{b}'] for b in (SH, RV)]; a('P11c' if e is k else '', r'G-mean at $t_q$ equivalent to shuffled and reversed weights' if e is k else '', lab, '; '.join(f"{num(r['d'], 3)} ($p_{{\\mathrm{{eq}}}}$ {pv(r['tost'])})" for r in v), 'yes' if all(r['tost'] < .05 for r in v) else 'shuffled yes, reversed no')
    g = k['gate']; a('', r'advantage of reversed over equal weights in AP shrinks by more than half with the gate', 'KEEL', f"{num(g['rv_minus_u']['d'], 4)} $\\to$ {num(g['rg_minus_u']['d'], 4)}", f"yes, by {100 * (1 - g['rg_minus_u']['d'] / g['rv_minus_u']['d']):.1f}\\%")
    for e, lab in ((k, 'KEEL'), (i, 'independent')):
        z = e['norm_inter']['fixed|F1@tF1']; a('P12' if e is k else '', 'larger effect of copies with normalisation, constant divisor' if e is k else '', lab, '; '.join(f"{num(z[l]['inter']['d'], 3)} (Holm $p$ {pv(z[l]['inter1']['p_holm'])}), family {ci(z[l]['inter']['fam_ci95'])}" for l in ('class', 'object')), 'yes')
    for e, lab in ((k, 'KEEL'), (i, 'independent')):
        a('P13a' if e is k else '', r'F1($t_F$) falls with $m=1,4,8$' if e is k else '', lab, '; '.join(f"{' / '.join(u3(v) for v in e['m_effect'][l + '|F1@tF1']['means'])} (Holm $p$ {pv(e['P13a'][l]['p_holm'])})" for l in ('uniform', 'delta')), 'same direction, not significant' if e is k else 'yes')
    for e, lab in ((k, 'KEEL'), (i, 'independent')):
        a('P13b' if e is k else '', 'loss of F1 grows with the ratio of variances' if e is k else '', lab, '; '.join(f"$\\varrho={e['var'][l + '|1000']['P13b']['rho']:+.2f}$ (Holm $p$ {pv(e['var'][l + '|1000']['P13b']['p_holm'])})" for l in ('uniform', 'delta')), 'no')
    a('P14a', r'smaller residuals with the difficulty allocation, $0.5<u\le0.975$', 'mixtures', f"ratio {Zm['P14a|1|delta']['ratio']:.2f}, one-sided $p$ {pv(Zm['P14a|1|delta']['p'])}", 'no'); z = Zm['P14b|1|delta|ap']
    a('P14b', 'loss of AP better predicted with own residuals', 'mixtures', f"absolute error {u3(z['own_res']['mae'])} against {u3(z['own_none']['mae'])}", 'no, worse')
    if r'\begin{tabular}' in t:                                          # the longer table needs page breaks
        cap = re.search(r'\\caption\{(.*)\}\n', t).group(1); cols = re.search(r'\\begin\{tabular\}\{(.*)\}\n', t).group(1); head, body = t.split(r'\toprule' + '\n', 1)[1].split(r'\midrule' + '\n', 1)
        t = r'{\scriptsize\setlength{\tabcolsep}{4pt}' + '\n' + r'\begin{longtable}{' + cols + '}\n' + r'\caption{' + cap + r'}\label{tab:s-outcomes}\\' + '\n' + r'\toprule ' + head.strip() + r' \midrule\endfirsthead' + '\n' + r'\multicolumn{5}{@{}l}{\emph{Table \thetable, continued}} \\ \toprule ' + head.strip() + r' \midrule\endhead' + '\n' + r'\bottomrule\endfoot' + '\n' + body
    open(q, 'w').write(t + '\n% K11\n' + r'\addlinespace[2pt]' + '\n' + '\n'.join(A) + '\n' + r'\end{longtable}}' + '\n')
# ---- tables of the second revision that move or change their captions
t = open(os.path.join(T, 'tab_mech.tex')).read().replace('[!tbp]', '[H]').replace('tab:mech', 'tab:s-mech').replace('Effect sizes and win counts are in Supplementary Section~S8.', 'Effect sizes and win counts are in the following tables.'); open(os.path.join(S, 'mech.tex'), 'w').write(t)
for f, c in (('thr_kbs', 'Threshold transfer on KEEL, all pipelines, with two further rules'), ('thr_kbs_ind', 'Threshold transfer on the independent tasks, with two further rules')):
    q = os.path.join(S, f + '.tex'); t = open(q).read(); a = t.index(r'\caption{'); b = t.index('\n', a)
    open(q, 'w').write(t[:a] + r'\caption{' + c + r': $t_G$ moved half-way to 0.5 on the logit scale (shrunk) and $t_G$ applied to the mean test score of the inner models (cross-fit). No refit: mean result of the inner models with their own thresholds. Other columns as in Table~\ref{tab:s-vote-kbs}.}' + t[b:])
q = os.path.join(S, 'extra.tex'); t = open(q).read().replace('eight mixtures (Section~S12 of the supplement)', 'eight mixtures (Section~S12 of the supplement)'); open(q, 'w').write(t)
print('K11 tables written')

# ---- numbers used in the running text of the supplement
Z = NK['mix']; b2 = {r['alloc']: r for r in Z['bins'] if r['norm'] == 1 and r['bin'] == 2}; a = Z['P14a|1|delta']; q = Z['P14b|1|delta|ap']; mv = lambda e, l: n3(e['m_vote'][f'{l}|vote']['d'])
D_ = dict(PRATIO=f"{a['ratio']:.2f}", PRANGE=f"{min(a['per_mixture']):.2f} to {max(a['per_mixture']):.2f}", PRP=f"{a['p']:.2f}", THS=f"{Z['theory_slope'][2]:.2f}", SLU=f"{b2['uniform']['slope_u']:.2f}", SLD=f"{b2['delta']['slope_u']:.2f}", SLR=f"{b2['delta']['slope_u'] / b2['uniform']['slope_u']:.2f}",
          MAEN=u3(q['own_none']['mae']), MAEM=u3(q['own_map']['mae']), PMAP=f"{q['p_map']:.3f}", MVA=mv(k, 'uniform'), MVB=mv(k, 'delta'), MVC=mv(i, 'uniform'), MVD=mv(i, 'delta'))
open(os.path.join(S, 'numbers3.tex'), 'w').write('\n'.join(r'\newcommand{\%s}{%s}' % x for x in D_.items()) + '\n')
