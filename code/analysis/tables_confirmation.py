"""Tables of the confirmation on the new tasks, the fixed scale, the size experiment and the embeddings. Usage: python tables_confirmation.py (after tables_votes.py)"""
from tables_common import *
import csv
import numpy as np
N3 = numbers('confirmation'); CAND = os.path.join(paths.REPO, 'data_prep', 'candidates.csv')

f3 = lambda c: '[' + n3(c[0]) + ', ' + n3(c[1]) + ']'; esc = lambda t: str(t).replace('_', r'\_').replace('&', r'\&'); FOUR = [WB, IL, U, D2]; k, i, new = N3['kbs'], N3['kbs_ind'], N3['new']; HAVE = 'emb_img' in N3; by = lambda L, m: next(r for r in L if r['a'] == m)
pt = lambda x: num(100 * x, 1)

# ---- article: confirmation
def line(lab, get_, unit=n3):
    q = get_(new); E = [unit(get_(N3[e])['d']) if HAVE else '--' for e in ('emb_img', 'emb_txt')]
    return L_(r'\quad ' + lab, unit(get_(k)['d']), unit(get_(i)['d']), unit(q['d']), '[' + unit(q['ci95'][0]) + ', ' + unit(q['ci95'][1]) + ']', f"{q['pos']}/{q['neg']}", pv(q.get('p_holm', q['p'])), *E)
hd = lambda t: r'\multicolumn{9}{@{}l}{\emph{' + t + r'}} \\'
rows = [hd(r'C1: vote with common $t_G$ minus refitted model, G-mean')] + [line(tex(m), lambda e, m=m: by(e['C1']['G|B-A'], m)) for m in FOUR] + [GAP]
rows += [hd(r'C2: advantage of copies in F1($t_F$), with minus without normalisation')] + [line({'class': 'class weights', 'object': 'object weights'}[l], lambda e, l=l: e['RQ3'][l]['inter']['A']) for l in ('class', 'object')] + [GAP]
rows += [hd('C3: reduction of C2 by the vote'), line('mean of both weights', lambda e: e['RQ3']['mean']['B']), GAP]
rows += [hd('C4: runs with a single class, with minus without normalisation (percentage points)')] + [line(tex(m), lambda e, m=m: by(e['C4'], m), pt) for m in FOUR]
table(os.path.join(T, 'tab_conf.tex'), r'Confirmation runs, constant divisor of the loss. New tasks:'
      r' mean over 83 tasks, 95\% CI, number of tasks with a positive/negative difference, exact two-sided $p$ with Holm correction within C1, C2 and C4. The other columns are means; those for KEEL and the 23 independent tasks were known before. Embeddings: four image and seven text tasks.', 'tab:conf', 'lrrrcrrrr',
      [r' & \multicolumn{2}{c}{earlier benchmarks} & \multicolumn{4}{c}{83 new tasks} & \multicolumn{2}{c}{embeddings} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-7}\cmidrule(l){8-9}', r'Hypothesis and network & KEEL & Ind. & mean & 95\% CI & $+/-$ & $p$ & images & texts \\'], rows, '!tbp', sep='3.5pt')

# ---- supplement: the new tasks
C = [r for r in csv.DictReader(open(CAND))]; REM = ('attrition', 'churn', 'analcatdata_creditscore', 'schizo'); Z = json.load(open(os.path.join(paths.REPO, 'data_prep', 'corrected.json'))); FIX = sorted(Z); K = [r for r in C if not r['why'] and r['name'] not in REM]; assert len(K) == 83 and len(FIX) == 8
for r in K:
    if r['name'] in FIX: z = Z[r['name']]; r['d'] = z['d']; r['mark'] = '$^{*}$' if z['units'] is None else r'$^{*}$ (%d units)' % z['units']
L = [r'{\scriptsize\setlength{\tabcolsep}{5pt}', r'\begin{longtable}{@{}lllrrrr@{}}', r'\caption{The 83 new tasks: source, minority class, and $N$, $N_1$, imbalance ratio and number of features after the subsample of at most 3000 objects. PMLB: name in the collection; otherwise R package::dataset from the Rdatasets collection, or the public copy of the mammography and oil-spill data. $^{*}$: corrected after the audit (Section~S4), with the number of units (molecules, persons, advertisements, accidents) that are kept on one side of every split.}\label{tab:s-datanew}\\',
     r'\toprule Task & Source & Minority class & $N$ & $N_1$ & IR & $d$ \\ \midrule\endfirsthead', r'\toprule Task & Source & Minority class & $N$ & $N_1$ & IR & $d$ \\ \midrule\endhead', r'\bottomrule\endfoot']
for r in sorted(K, key=lambda r: r['name'].lower()): L.append(L_(esc(r['name']) + r.get('mark', ''), esc(r['source'].replace('jbrownlee/Datasets', 'public copy')), esc(str(r['minority']).replace("'", '')), str(int(float(r['N']))), str(int(float(r['N1']))), f"{float(r['IR']):.2f}", str(int(float(r['d'])))))
write(os.path.join(S, 'datasets_new.tex'), L + [r'\end{longtable}}'])

# ---- supplement: threshold rules on the new tasks and embeddings
def rules(e): return [L_('' if j else e[1], tex(t(m)), *[u3(N3[e[0]]['means'][t(m)][c]) for c in ('AUC', 'AP')], *[u3(N3[e[0]]['means'][t(m)][c + '@G']) if c + '@G' in N3[e[0]]['means'][t(m)] else '--' for c in ('A', 'Aq', 'R', 'Rq', 'B', 'C', 'S')], *[pc(N3[e[0]]['means'][t(m)][c + '1@G']) if c + '1@G' in N3[e[0]]['means'][t(m)] else '--' for c in ('A', 'Aq', 'R', 'Rq', 'B', 'C')], *[u3(N3[e[0]]['means'][t(m)][c + '@F']) for c in ('A', 'R', 'B', 'C')]) for j, (t, m) in enumerate([(t, m) for t in (fx, fn) for m in FOUR])]
rows = rules(('new', 'New tasks')) + (sum(([GAP] + rules(e) for e in (('emb_img', 'Images'), ('emb_txt', 'Texts'))), []) if HAVE else [])
table(os.path.join(S, 'conf_rules.tex'), r'New tasks and embeddings: ranking, G-mean, share of single-class runs and F1 under the rules for the threshold. $t$: transferred common threshold; $t_q$: threshold on the cosine scale; $\times3$: vote of three refitted models, each with its $t$ or $t_q$; vote of the inner models with the common ($t$), own ($t_k$) or exchanged (exch.) thresholds. $^{c}$: constant divisor; $^{u}$: embedding without normalisation (no cosine scale).', 'tab:s-confrules', 'll' + 'r' * 19,
      [r' & & & & \multicolumn{7}{c}{G-mean} & \multicolumn{6}{c}{one class (\%)} & \multicolumn{4}{c}{F1} \\ \cmidrule(lr){5-11}\cmidrule(lr){12-17}\cmidrule(l){18-21}', r' & & & & \multicolumn{4}{c}{refitted} & \multicolumn{3}{c}{vote} & \multicolumn{4}{c}{refitted} & \multicolumn{2}{c}{vote} & \multicolumn{2}{c}{refitted} & \multicolumn{2}{c}{vote} \\ \cmidrule(lr){5-8}\cmidrule(lr){9-11}\cmidrule(lr){12-15}\cmidrule(lr){16-17}\cmidrule(lr){18-19}\cmidrule(l){20-21}',
       r'Data & Network & AUC & AP & $t$ & $t_q$ & $\times3,t$ & $\times3,t_q$ & $t$ & $t_k$ & exch. & $t$ & $t_q$ & $\times3,t$ & $\times3,t_q$ & $t$ & $t_k$ & $t$ & $\times3$ & $t$ & $t_k$ \\'], rows, size=r'\tiny', sep='2pt')

# ---- supplement: secondary comparisons on the new tasks
rows = []; ML = {'AP': 'AP', 'AUC': 'AUC', 'TPR': 'TPR at 0.5', 'FPR': 'FPR at 0.5'}
for t, tl in (('norm', 'unit length'), ('none', 'no normalisation')):
    for j, c in enumerate(ML):
        for l, ll in (('copies', r'copies: $\dt$ $-$ uniform'), ('loss', r'loss: $\dt$ $-$ class')): q = new['S4'][t][c][l]; rows.append(L_(tl if j == 0 and l == 'copies' else '', ML[c] if l == 'copies' else '', ll, num(q['d'], 4), ci(q['ci95'], 4), f"{q['pos']}/{q['neg']}", pv(q['p']), *[num(N3[e]['S4'][t][c][l]['d'], 4) for e in ('kbs', 'kbs_ind')]))
    rows.append(GAP)
table(os.path.join(S, 'conf_alloc.tex'), r'New tasks: difficulty against class-level weights, both mechanisms, constant divisor. Mean over 83 tasks, 95\% CI, tasks with a positive/negative difference, exact two-sided $p$ without correction (secondary comparisons of the protocol); means on KEEL and the independent tasks for comparison.', 'tab:s-confalloc', 'lllrcrrrr',
      [r'Embedding & Measure & Comparison & mean & 95\% CI & $+/-$ & $p$ & KEEL & Ind. \\'], rows[:-1])
rows = []
for a, al in (('A', r'refitted, $t$'), ('Aq', r'refitted, $t_q$'), ('R', r'$\times3$, $t$'), ('Rq', r'$\times3$, $t_q$'), ('B', r'vote, $t$'), ('C', r'vote, $t_k$')):
    for l in ('class', 'object'): rows.append(L_(al if l == 'class' else '', l, *[x for e in (k, i, new) for q in [e['RQ3'][l]['mech'][a]] for x in (n3(q['d']), pv(q['p']))]))
rows += [GAP] + [L_('no normalisation, $t$' if l == 'class' else '', l, *[x for e in (k, i, new) for q in [e['RQ3'][l]['mech_none']] for x in (n3(q['d']), pv(q['p']))]) for l in ('class', 'object')]
table(os.path.join(S, 'conf_mech.tex'), r'Advantage of copies over loss weights in F1 under the rules for the threshold (names as in Table~\ref{tab:s-confrules}), constant divisor: mean over datasets and exact two-sided $p$ without correction.', 'tab:s-confmech', 'llrrrrrr', [r' & & \multicolumn{2}{c}{KEEL (56)} & \multicolumn{2}{c}{Independent (23)} & \multicolumn{2}{c}{New tasks (83)} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}', r'Rule & Weights & mean & $p$ & mean & $p$ & mean & $p$ \\'], rows)

rows = []
for e, l in ((k, 'KEEL'), (i, 'Independent'), (new, 'New tasks')):
    for j, (b, bl) in enumerate((('<20', 'fewer than 20'), ('20-50', '20 to 49'), ('>=50', '50 or more'))): z = e['by_size']['bins'][b]; rows.append(L_(l if j == 0 else '', bl, str(z['mech']['n']), *[y for c in ('mech', 'inter') for y in (n3(z[c]['d']), ci(z[c]['ci95']), pv(z[c]['p']))], n3(z['gain']['d']), pc(z['one']['d'])))
    rows.append(GAP)
table(os.path.join(S, 'conf_size.tex'), r'Results by the mean number of minority objects in the training part of a fold (not planned, added after C2 had failed). Constant divisor. Advantage of copies over loss weights in F1($t_F$) with a normalised embedding and its difference to the network without normalisation, both averaged over the two kinds of weights, with 95\% CI and exact two-sided $p$ without correction; gain in G-mean of the vote with the common threshold and share of single-class runs at $t_G$, both averaged over the four normalised networks.', 'tab:s-confsize', 'llrrcrrcrrr',
      [r' & & & \multicolumn{3}{c}{copies $-$ loss weights} & \multicolumn{3}{c}{difference by normalisation} & vote & one class \\ \cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-10}\cmidrule(l){11-11}', r'Data & Minority objects & tasks & mean & 95\% CI & $p$ & mean & 95\% CI & $p$ & gain & (\%) \\'], rows[:-1], sep='3.4pt')

# ---- supplement: cosine scale and ensembles
CN = {'Aq-A': r'refitted: $t_q$ $-$ $t$', 'R-A': r'$\times3$, $t$ $-$ refitted, $t$', 'Rq-A': r'$\times3$, $t_q$ $-$ refitted, $t$', 'Rq-R': r'$\times3$: $t_q$ $-$ $t$', 'B-Rq': r'vote, $t$ $-$ $\times3$, $t_q$', 'C-Rq': r'vote, $t_k$ $-$ $\times3$, $t_q$'}; rows = []
for c, l in CN.items():
    rows.append(r'\multicolumn{13}{@{}l}{\emph{' + l + r'}} \\')
    for m in FOUR: rows.append(L_(tex(m), *[y for e in (k, i, new) for z in 'GF' for q in [by(e['F4'][f'{z}|{c}'], m) if f'{z}|{c}' in e['F4'] else None] for y in ((n3(q['d']), pv(q['p_holm'])) if q else ('--', '--'))]))
    rows.append(GAP)
table(os.path.join(S, 'conf_cosine.tex'), r'Threshold on the cosine scale and vote of three refitted models (names as in Table~\ref{tab:s-confrules}): mean difference and exact two-sided $p$ with Holm correction over the four networks. For KEEL and the independent tasks computed from stored predictions.', 'tab:s-confcos', 'l' + 'rr' * 6,
      [r' & \multicolumn{4}{c}{KEEL} & \multicolumn{4}{c}{Independent} & \multicolumn{4}{c}{New tasks} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-13}', r' & \multicolumn{2}{c}{G-mean} & \multicolumn{2}{c}{F1} & \multicolumn{2}{c}{G-mean} & \multicolumn{2}{c}{F1} & \multicolumn{2}{c}{G-mean} & \multicolumn{2}{c}{F1} \\', r'Network ' + r'& mean & $p_H$ ' * 6 + r'\\'], rows[:-1], sep='3.4pt')

# ---- supplement: size or randomness
F2 = N3['f2']; ML = {'a': 'all objects, same seed', 'b': 'all objects, new seed', 'c': '2/3 of the objects, same seed', 'd': '2/3 of the objects, new seed', 'e': r'all objects, same seed, steps of the inner models', 'M': r'inner models, $t_G$ (mean)', 'B': r'vote of the inner models, $t_G$', 'C': r'vote of the inner models, $t_k$'}; rows = []
MM = {'wBCE_fixed_': WB, 'iw-BCE_delta_fixed_': D2}
for m, ml in MM.items():
    for a, l in ML.items(): rows.append(L_(tex(ml) if a == 'a' else '', l, *[pc(F2[m]['table']['all'][f'{K_}|{a}']['one']) for K_ in (3, 5, 10)], *[u3(F2[m]['table']['all'][f'{K_}|{a}']['G']) for K_ in (3, 5, 10)], *([num(F2[m]['shift'][f'3|{a}']['dL'], 3), num(F2[m]['shift'][f'3|{a}']['dw'], 2), f"{F2[m]['spread'][a]:.3f}"] if a in 'abcde' else ['', '', ''])))
    rows.append(GAP)
table(os.path.join(S, 'size.tex'), r'Which change between the inner and the final model makes the transferred threshold fail? 56 KEEL datasets, 10 folds, one seed; $K$: number of inner folds, so that the inner models see 67, 80 or 90\% of the training objects. Share of runs with a single predicted class and G-mean at $t_G$. Right, for $K=3$: mean change of the bound $L$ and of $\lVert a\rVert$ against the inner models, and mean absolute change of $L$.', 'tab:s-size', 'llrrrrrrrrr',
      [r' & & \multicolumn{3}{c}{one class (\%)} & \multicolumn{3}{c}{G-mean} & \multicolumn{3}{c}{change of the head} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}', r'Network & Model at which $t_G$ is applied & $K{=}3$ & 5 & 10 & $K{=}3$ & 5 & 10 & $L$ & $\lVert a\rVert$ & $|L|$ \\'], rows[:-1], sep='3.2pt')
CL = {'size': r'all $-$ 2/3 of the objects (same seed)', 'seed': r'new $-$ same seed (all objects)', 'steps': r'own steps $-$ steps of the inner models', 'validation': r'$K=3$ $-$ $K=10$'}; rows = []
for m, ml in MM.items():
    for j, (c, l) in enumerate(CL.items()): rows.append(L_(tex(ml) if j == 0 else '', l, *[y for part in ('all', 'ten') for q in [F2[m][f'{part}|one'][c]] for y in (num(100 * q['d'], 1), str(q['nz']), pv(q['p_holm']))], *[y for q in [F2[m]['all|G'][c]] for y in (n3(q['d']), pv(q['p_holm']))]))
    rows.append(GAP)
table(os.path.join(S, 'size_tests.tex'), r'Tests for Table~\ref{tab:s-size}: change of the share of single-class runs in percentage points, number $n$ of datasets with a difference, and change of G-mean; exact two-sided $p$ with Holm correction over the four contrasts of a network. Right part of the shares: the 40 datasets with at least ten minority objects in every training part.', 'tab:s-sizetests', 'llrrrrrrrr',
      [r' & & \multicolumn{3}{c}{one class, 56 datasets} & \multicolumn{3}{c}{one class, 40 datasets} & \multicolumn{2}{c}{G-mean} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-10}', r'Network & Contrast & mean & $n$ & $p_H$ & mean & $n$ & $p_H$ & mean & $p_H$ \\'], rows[:-1])

# ---- supplement: fixed scale
rows = []
for e, b, l in (('scale_kbs', 'kbs', 'KEEL'), ('scale_ind', 'kbs_ind', 'Ind.')):
    for j, m in enumerate(FOUR): z = N3[e]; h1, h2, h3, ap, au = (by(z[q], m) for q in ('H1', 'H2', 'H3', 'AP', 'AUC')); ms, ml = z['means'][m + ' [fixed, scale 2]'], N3[b]['means'][fx(m)]; rows.append(L_(l if j == 0 else '', tex(m), pc(h1['learned']), pc(h1['cosine']), pc(h1['scale']), pv(h1['p_holm']), u3(ml['A@G']), u3(ms['A@G']), pv(h2['p_holm']), u3(ml['B@G']), u3(ms['B@G']), n3(h3['d']), pv(h3['p_holm']), n3(ap['d']), ci(ap['ci90']), n3(au['d'])))
    rows.append(GAP)
table(os.path.join(S, 'scale.tex'), r'Head with a fixed scale ($\lVert a\rVert=2$, $b=0$, hence $L=0.119$ and $U=0.881$ in every model) against the learned head: share of single-class runs at $t_G$ (also with $t_q$ for the learned head), G-mean of the refitted model and of the vote with the common threshold, change of the gain of the vote, change of AP with 90\% CI, and change of AUC. Exact two-sided $p$ with Holm correction over the four networks. Constant divisor, three seeds.', 'tab:s-scale', 'llrrrrrrrrrrrrcr',
      [r' & & \multicolumn{4}{c}{one class (\%)} & \multicolumn{3}{c}{G($t_G$), refitted} & \multicolumn{2}{c}{vote} & \multicolumn{2}{c}{gain of vote} & \multicolumn{2}{c}{AP} & AUC \\ \cmidrule(lr){3-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}\cmidrule(lr){12-13}\cmidrule(lr){14-15}\cmidrule(l){16-16}', r'Data & Network & learned & $t_q$ & fixed & $p_H$ & learned & fixed & $p_H$ & learned & fixed & change & $p_H$ & change & 90\% CI & change \\'], rows[:-1], size=r'\tiny', sep='2.4pt')

# ---- supplement: embeddings by task
if HAVE:
    E = N3['emb']['per_task']; rows = []
    for g, gl in (('img', 'Images'), ('txt', 'Texts')):
        for j, d in enumerate(sorted(q for q in E['AP'][fx(WB)] if g + '_' in q)):
            av = lambda c, t: sum(E[c][t(m)][d] for m in FOUR) / 4; rows.append(L_(gl if j == 0 else '', esc(d.split('_', 1)[1]), *[u3(av('AUC', t)) for t in (fx, fn)], *[u3(av('AP', t)) for t in (fx, fn)], *[pc(av('A1@G', t)) for t in (fx, fn)], u3(av('A@G', fx)), u3(av('A@G', fn)), u3(av('B@G', fx)), pc(av('near3', fx)), num(E['AP'][fx(D2)][d] - E['AP'][fx(U)][d], 3), num(E['AP'][fx(IL)][d] - E['AP'][fx(WB)][d], 3)))
        rows.append(GAP)
    table(os.path.join(S, 'emb.tex'), r'Frozen embeddings by task, mean of the four networks of the design with (unit) and without (none) normalisation, constant divisor: AUC, AP, share of single-class runs at $t_G$, G-mean of the refitted model and of the vote with the common threshold (normalised), share of the majority test objects with $\kappa+1<0.001$; right: change of AP by the difficulty allocation (normalised).', 'tab:s-emb', 'llrrrrrrrrrrrr',
          [r' & & \multicolumn{2}{c}{AUC} & \multicolumn{2}{c}{AP} & \multicolumn{2}{c}{one class (\%)} & \multicolumn{3}{c}{G-mean} & near & \multicolumn{2}{c}{$\dt$, AP} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-11}\cmidrule(lr){12-12}\cmidrule(l){13-14}', r'Data & Task & unit & none & unit & none & unit & none & unit & none & vote & $L$ (\%) & copies & loss \\'], rows[:-1], sep='3pt')
print('K13 tables written', 'with embeddings' if HAVE else 'without embeddings')
