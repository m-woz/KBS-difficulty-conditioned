"""Tables of the parts of the vote and of the contributions to AP. Usage: python tables_votes.py (after tables_mechanisms.py)"""
from tables_common import *
N2, NK, NV = numbers('benchmarks'), numbers('mechanisms'), numbers('votes')
N = N2; K, I = N2['kbs'], N2['kbs_ind']; k, i = NK['kbs'], NK['kbs_ind']; v, w = NV['kbs'], NV['kbs_ind']

f3 = lambda c: '[' + n3(c[0]) + ', ' + n3(c[1]) + ']'

# ---- article: threshold rules
SEL = ['plain', WB, IL, U, D2, SH, RV, 'SMOTE->net', 'Focal', 'LA', 'LDAM-DRW', 'CB', 'RF (class weights)', 'SMOTE->RF', 'SVM', 'LightGBM (class weights)']
def thr_rows(E, e, q, sel):
    R = []
    for m in sel:
        if m not in e['thr'] or m not in q['means']: continue
        if m in ('RF (class weights)', 'RF') and 'RF' not in R[-1]: R.append(GAP)
        a, z, b = e['thr'][m], E['means'][m], q['means'][m]
        R.append(L_(tex(m), u3(z['G@05']), u3(b['A@G']), u3(b['R@G']), u3(b['B@G']), u3(b['C@G']), u3(a['G@rate']), u3(a['G@oracle']), pc(a['allpos@raw']), pc(a['allneg@raw']), pc(b['R1@G']), pc(b['B1@G']), pc(b['C1@G']), u3(b['A@F']), u3(b['R@F']), u3(b['B@F']), u3(b['C@F'])))
    return R
HT = [r' & \multicolumn{7}{c}{G-mean} & \multicolumn{5}{c}{one class (\%)} & \multicolumn{4}{c}{F1} \\ \cmidrule(r){2-8}\cmidrule(lr){9-13}\cmidrule(l){14-17}', r' & & \multicolumn{2}{c}{refitted} & \multicolumn{2}{c}{vote} & & & \multicolumn{3}{c}{refitted} & \multicolumn{2}{c}{vote} & \multicolumn{2}{c}{refitted} & \multicolumn{2}{c}{vote} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){9-11}\cmidrule(lr){12-13}\cmidrule(lr){14-15}\cmidrule(l){16-17}',
      r'Pipeline & 0.5 & $t$ & $\times3$ & $t$ & $t_k$ & rate & oracle & min. & maj. & $\times3$ & $t$ & $t_k$ & $t$ & $\times3$ & $t$ & $t_k$ \\']
CP = (r'G-mean and F1 with thresholds chosen for the same measure. 0.5: default threshold. Refitted: common threshold $t$ from the pooled held-out scores, applied to the refitted model ($t$) or used by three refitted models (seeds) that vote, each with its own $t$ ($\times3$). Vote: majority of the inner models, which all use the common threshold ($t$) or each its own ($t_k$).'
      r' Rate: the score exceeded by the same share of test objects as of training objects at $t$ (uses the unlabelled test scores). Oracle: best threshold on the test labels, an optimistic bound. One class: share of the fold--seed runs in which all objects get the same label; min., maj.: all minority, all majority; thresholds chosen for G-mean.')
table(os.path.join(T, 'tab_thr.tex'), 'Threshold rules on KEEL. ' + CP, 'tab:thr', 'l' + 'r' * 7 + r'@{\hspace{5pt}}' + 'r' * 5 + r'@{\hspace{5pt}}' + 'r' * 4, HT, thr_rows(K, k, v, SEL), '!tbp', size=r'\fontsize{6.6}{8}\selectfont', sep='1.75pt')
for E, e, q, nm, t in ((K, k, v, 'kbs', 'KEEL, all pipelines'), (I, i, w, 'ind', 'the independent tasks')):
    table(os.path.join(S, f'vote_{nm}.tex'), (r'Threshold rules on KEEL, all pipelines, usual reduction of the loss. G-mean and F1 with thresholds chosen for the same measure. 0.5: default threshold. Refitted: common threshold $t$ from the pooled held-out scores, applied to the refitted model ($t$, rule A of the article) or used by three refitted models (seeds) that vote, each with its own $t$ ($\times3$, rule R). Vote: majority of the inner models, which all use the common threshold ($t$, rule B) or each its own ($t_k$, rule C). Rate: the score exceeded by the same share of test objects as of training objects at $t$ (uses the unlabelled test scores). Oracle: best threshold on the test labels, an optimistic bound. One class: share of the fold--seed runs in which all objects get the same label; min., maj.: all minority, all majority; thresholds chosen for G-mean.' if nm == 'kbs' else r'Threshold rules on the independent tasks. Columns as in Table~\ref{tab:s-vote-kbs}.'), f'tab:s-vote-{nm}', 'l' + 'r' * 16, HT, thr_rows(E, e, q, ORDER), sep='2.6pt')

# ---- supplement: gain of the vote for every pipeline
rows = []
for q, lab in ((v, 'KEEL'), (w, 'Ind.')):
    X = {c: {r['a']: r for r in q['V1all'][c]} for c in ('G|C-A', 'F|C-A')}; first = True
    for m in ORDER:
        if m not in X['G|C-A']: continue
        a, b = X['G|C-A'][m], X['F|C-A'][m]; rows.append(L_(lab if first else '', tex(m), n3(a['d']), ci(a['ci90']), pv(a['p_holm']), n3(a['fam']) + ' ' + f3(a['fam_ci95']), n3(b['d']), ci(b['ci90']), pv(b['p_holm']), n3(b['fam']) + ' ' + f3(b['fam_ci95']))); first = False
    rows.append(GAP)
table(os.path.join(S, 'vote_gain.tex'), r'Vote of the inner models with own thresholds minus common threshold on the refitted model, every pipeline: mean over datasets with 90\% CI, exact signed-rank test with Holm correction over the pipelines of a benchmark, mean over families with 95\% bootstrap interval.', 'tab:s-votegain', 'llrcrcrcrc',
      [r' & & \multicolumn{4}{c}{G-mean} & \multicolumn{4}{c}{F1} \\ \cmidrule(lr){3-6}\cmidrule(l){7-10}', r'Data & Pipeline & mean & 90\% CI & $p_H$ & family mean [95\% CI] & mean & 90\% CI & $p_H$ & family mean [95\% CI] \\'], rows[:-1], size=r'\tiny', sep='2.4pt')

# ---- supplement: what the vote consists of
CN = {'C-B': r'own $-$ common threshold, vote', 'C-S': r'own $-$ exchanged thresholds, vote', 'B-A': r'vote $-$ refitted model, common threshold', 'R-A': r'three refitted models $-$ one', 'C-R': r'vote, own thresholds $-$ three refitted models'}
for tag, nm in (('usual', 'usual'), ('fixed', 'fixed')):
    rows = []
    for c, l in CN.items():
        first = True
        for r, z in zip(v['V1'][f'{tag}|G|{c}'], w['V1'][f'{tag}|G|{c}']):
            a, b = next(x for x in v['V1'][f'{tag}|F|{c}'] if x['a'] == r['a']), next(x for x in w['V1'][f'{tag}|F|{c}'] if x['a'] == r['a'])
            rows.append(L_(r'\emph{' + l + '}' if False else '', tex(r['a']), *[y for q in (r, z, a, b) for y in (n3(q['d']), pv(q['p_holm']), f3(q['fam_ci95']))]) if not first else r'\multicolumn{14}{@{}l}{\emph{' + l + r'}} \\' + '\n' + L_('', tex(r['a']), *[y for q in (r, z, a, b) for y in (n3(q['d']), pv(q['p_holm']), f3(q['fam_ci95']))])); first = False
        rows.append(GAP)
    table(os.path.join(S, f'vote_parts_{nm}.tex'), ('Usual reduction of the loss' if tag == 'usual' else 'Constant divisor of the loss') + r': what the vote consists of. Mean over datasets, exact signed-rank test with Holm correction over the five pipelines, 95\% interval of the mean over families. The same inner models, objects and rule for ties are used in all votes.', f'tab:s-parts-{nm}', 'll' + 'rrc' * 4,
          [r' & & \multicolumn{6}{c}{G-mean} & \multicolumn{6}{c}{F1} \\ \cmidrule(lr){3-8}\cmidrule(l){9-14}', r' & & \multicolumn{3}{c}{KEEL} & \multicolumn{3}{c}{Independent} & \multicolumn{3}{c}{KEEL} & \multicolumn{3}{c}{Independent} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(l){12-14}', r' & Pipeline ' + r'& mean & $p_H$ & family CI ' * 4 + r'\\'], rows[:-1], size=r'\tiny', sep='2pt')
rows = []
for q, lab in ((v, 'KEEL'), (w, 'Ind.')):
    for j, m in enumerate((WB, IL, U, D2, 'RF (class weights)')):
        g, f = q['V1d'][m + '|G'], q['V1d'][m + '|F']; rows.append(L_(lab if j == 0 else '', tex(m), str(g['n_fail']), *[n3(g[r][x]) for r in 'BC' for x in ('total', 'fail', 'rest')], *[n3(f[r][x]) for r in 'BC' for x in ('total', 'fail', 'rest')]))
    rows.append(GAP)
table(os.path.join(S, 'vote_fail.tex'), r'Gain of the vote over the refitted model, split into the runs in which the refitted model labels all objects as one class (fail) and the other runs (rest); number of failing runs at the threshold for G-mean.', 'tab:s-votefail', 'llr' + 'r' * 12,
      [r' & & & \multicolumn{6}{c}{G-mean} & \multicolumn{6}{c}{F1} \\ \cmidrule(lr){4-9}\cmidrule(l){10-15}', r' & & failing & \multicolumn{3}{c}{common threshold} & \multicolumn{3}{c}{own thresholds} & \multicolumn{3}{c}{common threshold} & \multicolumn{3}{c}{own thresholds} \\ \cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}\cmidrule(l){13-15}', r'Data & Pipeline & runs ' + r'& total & fail & rest ' * 4 + r'\\'], rows[:-1], sep='2.6pt')

# ---- supplement: change of the mechanism and of its interaction with the normalisation by the rule
rows = []; RU = {'C': r'vote, own thresholds', 'B': r'vote, common threshold', 'R': r'three refitted models'}
for q, lab in ((v, 'KEEL'), (w, 'Ind.')):
    first = True
    for r, rl in RU.items():
        for l in ('class', 'object'):
            z = q['V2'][f'{l}|{r}']; x = [n3(z['mech_vote']['d']), n3(z['mech']['d']), n3(z['mech']['fam']) + ' ' + f3(z['mech']['fam_ci95']), pv(z['mech']['p'])]
            x += [n3(z['vote']['d']), n3(z['change']['d']), n3(z['change']['fam']) + ' ' + f3(z['change']['fam_ci95']), pv(z['change']['p'])] if 'change' in z else [''] * 4
            rows.append(L_(lab if first else '', rl if l == 'class' else '', l, *x)); first = False
    rows.append(GAP)
table(os.path.join(S, 'rule_change.tex'), r'How the rule for the threshold changes the effect of the mechanism on F1 (copies minus loss weights, normalised embedding) and its interaction with the normalisation, constant divisor. Left: the effect under the rule and its reduction against the transferred threshold; right: the same for the interaction. Mean over datasets, mean over families with 95\% interval, exact test of the reduction.'
      r' The rows with three refitted models were added after the other results were known.', 'tab:s-rulechange', 'lllrrcrrrcr', [r' & & & \multicolumn{4}{c}{effect of the mechanism} & \multicolumn{4}{c}{interaction with the normalisation} \\ \cmidrule(lr){4-7}\cmidrule(l){8-11}', r'Data & Rule & Weights & effect & reduction & family mean [95\% CI] & $p$ & interaction & reduction & family mean [95\% CI] & $p$ \\'], rows[:-1], size=r'\tiny', sep='3pt')

# ---- supplement: rare events
pr = lambda p: pv(p) if p < .001 or p > .99 else f'{math.floor(1000 * p + .5) / 1000:.3f}'.lstrip('0')          # .0625 becomes .063
rows = []
for q, lab in ((v, 'KEEL'), (w, 'Ind.')):
    for t, tl in (('P5', 'without against with normalisation (P5)'), ('P11', r'$t_q$ against $t_G$ (P11)'), ('H3', r'iw-BCE($\dt$) against (H3)')):
        for j, r in enumerate(x for x in q['V4'] if x['test'] == t): rows.append(L_(lab if t == 'P5' and j == 0 else '', tl if j == 0 else '', tex(r['a']), num(100 * r['d'], 1), str(r['nz']), pr(r['p']), pr(r['p_holm']), str(r['fam_nz']), pr(r['fam_p']), pr(r['fam_p_holm'])))
    rows.append(GAP)
table(os.path.join(S, 'rare.tex'), r'Tests of the share of single-class runs. Exact one-sided signed-rank tests over datasets and over family means; zero differences carry no information and are dropped, $n$ is the number of the remaining ones. With $n$ differences of the same sign the smallest possible $p$ is $2^{-n}$. Holm correction within a group of rows (P11: within the groups of networks of the protocol).', 'tab:s-rare', 'lllrrrrrrr',
      [r' & & & change & \multicolumn{3}{c}{datasets} & \multicolumn{3}{c}{families} \\ \cmidrule(lr){5-7}\cmidrule(l){8-10}', r'Data & Comparison & Network & (points) & $n$ & $p$ & $p_H$ & $n$ & $p$ & $p_H$ \\'], rows[:-1], sep='3.4pt')

# ---- supplement: check without labels, concentration at the bound
rows = []
for q, lab in ((v, 'KEEL'), (w, 'Ind.')):
    first = True
    for m in [fx(x) for x in (WB, IL, U, D2, SH, RV, RG)] + ['LA [heads]', 'Focal [heads]']:
        if m not in q['V3']: continue
        r, b = q['V3'][m], q['V6'][m]; rows.append(L_(lab if first else '', tex(m), pc(r['flag']), *[pc(r['single'][x]) for x in 'AEC'], *[u3(r['G'][x]) for x in 'AEC'], *[pc(b[x]) for x in ('near3', 'near2', 'near1')])); first = False
    rows.append(GAP)
table(os.path.join(S, 'guard.tex'), r'Check without labels: share of the runs with $t_G\le L$ or $t_G>U$ (flagged), and the rule that replaces $t_G$ by the vote in flagged runs only (checked), between the transferred threshold and the vote. Right: mean share of the majority test objects with $\kappa+1$ below 0.001, 0.01 and 0.1. $^{c}$: constant divisor of the loss.', 'tab:s-guard', 'llrrrrrrrrrr',
      [r' & & flagged & \multicolumn{3}{c}{one class (\%)} & \multicolumn{3}{c}{G-mean} & \multicolumn{3}{c}{majority near the bound (\%)} \\ \cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-12}', r'Data & Network & (\%) & $t_G$ & checked & vote & $t_G$ & checked & vote & $<$.001 & $<$.01 & $<$.1 \\'], rows[:-1], sep='3.4pt')

# ---- supplement: mixtures, contributions that add up, inversions by the intervals of both objects
Z, M = NK['mix'], NV['mix']; BN = [r'$u\le0.5$', r'$0.5<u\le0.75$', r'$0.75<u\le0.975$', r'$u>0.975$']; rows = []; prev = None
for r in Z['bins']:
    h = (r['norm'], r['alloc'])
    if prev and h != prev: rows.append(GAP)
    pt = M['parts'][f"{r['norm']}|{r['alloc']}"]
    rows.append(L_({1: 'unit length', 0: 'no normalisation'}[r['norm']] if not prev or prev[0] != h[0] else '', {'delta': 'difficulty', 'uniform': 'equal'}.get(r['alloc'], r['alloc']) if h != prev else '', BN[r['bin']], f"{r['slope_u']:.2f}", f"{r['slope_psi']:.2f}", f"{r['res_sd']:.2f}", f"{r['ratio']:.2f}", pc(r['inv']), num(100 * r['d_inv'], 2), num(pt['parts'][r['bin']], 4))); prev = h
    if r['bin'] == 3 and r['alloc'] != 'uniform': rows.append(L_('', '', r'\emph{sum}', '', '', '', '', '', '', num(pt['d_ap'], 4)))
t = open(os.path.join(S, 'mix_bins.tex')).read(); cap = (r'Networks on mixtures by interval of the true balanced posterior, means over eight mixtures, four sizes $N$ and five repetitions. Slope of the network log-odds on $\operatorname{logit}u$ and on $\log\psi(u)$; standard deviation of the residuals from the monotone fit and its ratio to equal multiplicities (geometric mean); share (\%) of the majority objects ranked above a minority object of the interval'
      r' and its change; contribution of the interval to the change of AP, i.e.\ the sum over the minority objects of the interval of the change in precision at their scores, divided by the number of all minority objects. In two of the eight mixtures no object has $u>0.975$: the contribution is then zero, while slopes, residuals and shares are averaged over the other six. The contributions add up to the change of AP for every single network.')
hd = [x for x in t.split('\n')]; a = hd.index(r'\toprule'); b = hd.index(r'\midrule'); table(os.path.join(S, 'mix_bins.tex'), cap, 'tab:s-mixbins', 'lllrrrrrrr', hd[a + 1:b], rows, sep='3.4pt')
rows = []
for n_, nl in ((1, 'unit length'), (0, 'no normalisation')):
    for a_, al in (('delta', 'difficulty'), ('reversed', 'reversed')):
        p = M['pairs'][f'{n_}|{a_}']; p0 = M['pairs'][f'{n_}|uniform']
        for q in range(4): rows.append(L_(nl if a_ == 'delta' and q == 0 else '', al if q == 0 else '', BN[q], *[f'{100 * x:.2f}' for x in p0['inv'][q]], f"{100 * sum(p0['inv'][q]):.2f}", *[num(100 * x, 2) for x in p['dinv'][q]], num(100 * sum(p['dinv'][q]), 2)))
        rows.append(GAP)
table(os.path.join(S, 'mix_pairs.tex'), r'Networks on mixtures: pairs of a minority and a majority object in the wrong order, in per cent of all pairs, by the intervals of $u$ of the minority object (rows) and of the majority object (columns; 1: $u\le0.5$ to 4: $u>0.975$). Equal multiplicities and change against them.', 'tab:s-mixpairs', 'lll' + 'r' * 10,
      [r' & & & \multicolumn{5}{c}{equal multiplicities} & \multicolumn{5}{c}{change} \\ \cmidrule(lr){4-8}\cmidrule(l){9-13}', r'Embedding & Allocation & Minority object & 1 & 2 & 3 & 4 & sum & 1 & 2 & 3 & 4 & sum \\'], rows[:-1], sep='3.4pt')
print('K12 tables written')
