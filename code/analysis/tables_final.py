"""Tables 1-3 of the article and the final tables of the supplement. Usage: python tables_final.py (after tables_confirmation.py)"""
from tables_common import *
N, O87, V2, K11 = numbers('final'), numbers('confirmation_first87'), numbers('benchmarks'), numbers('mechanisms')

FOUR = [WB, IL, U, D2]; COL = [('kbs', 'KEEL (56)'), ('kbs_ind', 'Independent (23)'), ('new83', 'New (83)')]; COL = [c for c in COL if c[0] in N]; by = lambda L, m: next(r for r in L if r['a'] == m); fs = lambda m: m + ' [fixed, scale 2]'; SC = {'kbs': 'scale_kbs', 'kbs_ind': 'scale_ind', 'new83': 'scale83'}; f1 = lambda x: f'{x:.1f}'; HS = all(SC[c] in N for c, _ in COL)
mc = lambda n, t: r'\multicolumn{%d}{@{}l}{\emph{%s}} \\' % (n, t)

# ---- article: rules for the threshold, mean of the four networks
def rowT(l, k, scale=False): return L_(r'\quad ' + l, *[y for c, _ in COL for z in [(N[SC[c]] if scale else N[c])['T1'][k]] for y in (f1(z['one']), u3(z['G']))])
def head(t, get_): return r'\multicolumn{7}{@{}l}{\emph{' + t + '} (AP ' + ', '.join(f"{get_(c)['AP']:.3f}".lstrip('0') for c, _ in COL) + '; AUC ' + ', '.join(f"{get_(c)['AUC']:.3f}".lstrip('0') for c, _ in COL) + r')} \\'
rows = [head('Unit-length embedding, learned head', lambda c: N[c]['T1q']['norm']), rowT(r'refitted, common $t_G$ (rule A)', 'A'), rowT(r'refitted, threshold of scikit-learn', 'SG'), rowT(r'refitted, $t_q$ on the cosine scale $\kappa$', 'Aq'), rowT(r'refitted; vote B if $t_G$ is outside $(L,U]$', 'EB'), rowT(r'three refitted, vote with $t_G$ (rule R)', 'R'), rowT(r'three refitted, vote with $t_q$', 'Rq'), rowT(r'inner models, single, $t_G$ ($I$)', 'I'), rowT(r'inner models, vote with $t_G$ (rule B)', 'B'), rowT(r'inner models, vote with own $t_k$ (rule C)', 'C'), GAP]
if HS: rows += [head('Unit-length embedding, head with a fixed scale', lambda c: N[SC[c]]['T1q']), rowT(r'refitted, common $t_G$ (rule A)', 'A', True), rowT(r'inner models, vote with $t_G$ (rule B)', 'B', True), GAP]
rows += [head('No normalisation', lambda c: N[c]['T1q']['none']), rowT(r'refitted, common $t_G$ (rule A)', 'nA'), rowT(r'refitted, threshold of scikit-learn', 'nSG'), rowT(r'inner models, vote with $t_G$ (rule B)', 'nB'), rowT(r'inner models, vote with own $t_k$ (rule C)', 'nC')]
table(os.path.join(T, 'tab_transfer.tex'), r'Thresholds chosen for G-mean: share of runs in which all test objects get the same label (one class, \%) and G-mean, means of the four networks of the design with the constant divisor; AP and AUC of the refitted models for the three collections in brackets. Results per network and tests are in Supplementary Section~S15.', 'tab:transfer', 'lrrrrrr',
      [' & ' + ' & '.join(r'\multicolumn{2}{c}{%s}' % l for _, l in COL) + r' \\ \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}', r'Model and rule' + r' & one class & G' * 3 + r' \\'], rows, '!tbp', sep='5pt')

# ---- article: what moves the bound
CE = {'si': r'2/3', 'sf': r'2/3', 'ai': 'all', 'af': 'all'}; ST = {'si': 'inner', 'sf': 'full', 'ai': 'inner', 'af': 'full'}
if 'W' in N:
    W = N['W']; rows = []
    for c in ('si', 'ai', 'sf', 'af'): rows.append(L_(CE[c], ST[c], *[f1(100 * W['seed']['one_cells'][m][c][k]) for k in ('True', 'False') for m in FOUR]))
    table(os.path.join(T, 'tab_factorial.tex'), r'Share of runs (\%) with a single predicted class at $t_G$ on KEEL, by the training objects and the number of steps of the final model and by its seed: the same as that of the inner models (three pairs) or another one (six pairs). The inner models see two thirds of the objects; steps: as many as in the inner models or as many as the training set of the refitted model prescribes. The last row is the usual refitted model. Tests are in the text and in Supplementary Section~S15.', 'tab:factorial', 'llrrrrrrrr',
          [r'\multicolumn{2}{@{}l}{Final model} & \multicolumn{4}{c}{same seed} & \multicolumn{4}{c}{another seed} \\ \cmidrule(r){1-2}\cmidrule(lr){3-6}\cmidrule(l){7-10}', r'objects & steps & ' + ' & '.join([r'wBCE', r'iw-loss', r'uniform', r'$\dt$'] * 2) + r' \\'], rows, '!tbp', sep='4.6pt')

# ---- article: benchmark results of a selection of pipelines
SEL = ['plain', WB, IL, U, D2, SH, RV, 'SMOTE->net', 'LA', 'LDAM-DRW', 'RF (class weights)', 'SVM', 'LightGBM (class weights)']; Kv, Iv, kt, it = V2['kbs']['means'], V2['kbs_ind']['means'], K11['kbs']['thr'], K11['kbs_ind']['thr']
val = lambda M, t, m, c: None if m not in M else ({'V': t[m]['G@vote'] if m in t else None}.get(c) if c == 'V' else M[m][c]); CC = ['AUC', 'AP', 'G@tG', 'V', 'F1@tF1', 'single@tG']; rows = []
allm = [m for m in ORDER if m in Kv]; best = lambda M, t, c: max(round(v, 3) for m in allm for v in [val(M, t, m, c)] if v is not None)
for m in SEL:
    if m in ('SMOTE->net', 'RF (class weights)'): rows.append(GAP)
    rows.append(L_(tex(m), *['' if v is None else (f1(100 * v) if c == 'single@tG' else (r'\textbf{%.3f}' % v if round(v, 3) == best(M, t, c) else u3(v))) for M, t in ((Kv, kt), (Iv, it)) for c in CC for v in [val(M, t, m, c)]]))
table(os.path.join(T, 'tab_main.tex'), r'Results on the 56 KEEL datasets and the 23 independent tasks for 13 of the 26 pipelines (all: Supplementary Section~S8). Means over datasets, usual reduction of the loss. G: G-mean at the transferred threshold $t_G$ (rule A) and with the vote of the inner models with own thresholds (rule C); F1 at the transferred $t_F$; fail: share of runs (\%) in which $t_G$ labels all objects as one class; cw: class weights. Bold: best value of all 26 pipelines.', 'tab:main', r'lrrrrrr@{\hspace{8pt}}rrrrrr',
      [r' & \multicolumn{6}{c}{KEEL (56)} & \multicolumn{6}{c}{Independent (23)} \\ \cmidrule(r){2-7}\cmidrule(l){8-13}', r' & & & \multicolumn{2}{c}{G} & & & & & \multicolumn{2}{c}{G} & & \\ \cmidrule(lr){4-5}\cmidrule(lr){10-11}', r'Pipeline' + r' & AUC & AP & A & C & F1 & fail' * 2 + r' \\'], rows, '!tbp', sep='3.6pt')

# ---- supplement S15: the confirmatory analysis on four versions of the new tasks
VS = [('87', O87['new'], lambda e: [by(e['C1']['G|B-A'], m) for m in FOUR]), ('83', N['new83'], None), ('75', N['new75'], None), ('78', N['new78'], None)]; rows = []
def cr(e, old):
    c1 = e['C1']['G|B-A'] if old else e['C1']; return [(f'C1, {tex(m)}', by(c1, m), n3, 'h') for m in FOUR] + [(f'C2, {l} weights', e['RQ3'][k]['inter']['A'], n3, 'h') for k, l in (('class', 'class'), ('object', 'object'))] + [('C3, mean of both weights', e['RQ3']['mean']['B'], n3, '')] + [(f'C4, {tex(m)} (points)', by(e['C4'], m), lambda x: num(100 * x, 1), 'h') for m in FOUR]
Q = [cr(e, o is not None) for _, e, o in VS]
for j in range(len(Q[0])):
    if j in (4, 6, 7): rows.append(GAP)
    rows.append(L_(Q[0][j][0], *[y for q in Q for (_, r, f, h) in [q[j]] for y in (f(r['d']), pv(r['p_holm'] if h else r['p']))]))
table(os.path.join(S, 'k14_conf.tex'), r'Hypotheses C1--C4 on the 87 tasks first analysed (K13), on the 83 corrected ones (Table~3 of the article), on the 75 that needed no correction and on the 78 that are not constructed by a rule. Mean difference and exact two-sided $p$, Holm correction within C1, C2 and C4.', 'tab:s-conf83', 'lrrrrrrrr',
      [r' & \multicolumn{2}{c}{87 tasks} & \multicolumn{2}{c}{83 corrected} & \multicolumn{2}{c}{75 unchanged} & \multicolumn{2}{c}{78 not constructed} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}', r'Hypothesis' + r' & mean & $p$' * 4 + r' \\'], rows)

# ---- supplement S15: all rules per network
KEY = [('A', r'A'), ('SG', 'sk'), ('SB', 'sk$_{\\mathrm{BA}}$'), ('Aq', '$t_q$'), ('EB', 'alarm B'), ('E', 'alarm C'), ('R', r'R'), ('Rq', r'R, $t_q$'), ('M', '$I$'), ('B', 'B'), ('C', 'C')]
def rr(e, tl, t, m, first, suf, f): q = e['means'][t(m)]; return L_(tl if first else '', tex(m), *[f(q[k + suf]) if k + suf in q else '--' for k, _ in KEY])
for suf, f, nme, lab, cap in (('1@G', pc, 'k14_rules.tex', 'tab:s-allrules', r'Share of runs (\%) with a single predicted class under all rules for a threshold chosen for G-mean, by network and collection, constant divisor. A, B, C, R and $I$ as in the article; sk: threshold as in scikit-learn (G-mean), sk$_{\mathrm{BA}}$: the same for balanced accuracy, the default of that class; $t_q$: threshold on the cosine scale; alarm: rule A, but the vote B or C if $t_G$ is outside $(L,U]$.'), ('@G', u3, 'k14_rulesG.tex', 'tab:s-allrulesG', r'G-mean under all rules. Rows and columns as in Table~\ref{tab:s-allrules}.')):
    rows = []
    for c, l in COL:
        for t, tl, e in [(fx, l.split(' (')[0] + ', learned head', N[c])] + ([(fs, 'fixed head', N[SC[c]])] if SC[c] in N else []) + [(fn, 'no normalisation', N[c])]: rows += [rr(e, tl, t, m, k_ == 0, suf, f) for k_, m in enumerate(FOUR)]
        rows.append(GAP)
    table(os.path.join(S, nme), cap, lab, 'll' + 'r' * 11, [r'Data and model & Network & ' + ' & '.join(l for _, l in KEY) + r' \\'], rows[:-1], sep='3.6pt')

# ---- supplement S15: tests for the rules
CT = [(r'another $-$ same seed (single-class share, points)', lambda e: e['Z1']['one'], 1), (r'another $-$ same seed (G-mean)', lambda e: e['Z1']['G'], 0), ('the same without normalisation (G-mean)', lambda e: e['Z1']['G_none'], 0), (None,) * 3,
      (r'threshold of scikit-learn $-$ $t_G$, rule A (share, points)', lambda e: e['Z2']['SG']['one'], 1), (r'threshold of scikit-learn $-$ $t_G$, rule A (G-mean)', lambda e: e['Z2']['SG']['G'], 0), (r'threshold of scikit-learn: with $-$ without normalisation (share, points)', lambda e: e['Z2']['SG']['one_none'], 1), (r'B $-$ threshold of scikit-learn (G-mean)$^{\dagger}$', lambda e: e['Z2x']['B_SG'], 0), (r'$t_G$ $-$ threshold of scikit-learn without normalisation (G-mean)$^{\dagger}$', lambda e: e['Z2x']['A_SG_none'], 0), (None,) * 3,
      (r'$I$ $-$ A', lambda e: e['Z4']['I-A'], 0), (r'B $-$ $I$', lambda e: e['Z4']['B-I'], 0), (r'C $-$ B', lambda e: e['Z4']['C-B'], 0), (r'$I$ $-$ A without normalisation', lambda e: e['Z4']['I-A none'], 0), (r'B $-$ $I$ without normalisation', lambda e: e['Z4']['B-I none'], 0), (None,) * 3,
      (r'alarm rule (vote B) $-$ A', lambda e: e['Z5t']['EB_A'], 0), (r'B $-$ alarm rule (vote B)', lambda e: e['Z5t']['B_EB'], 0), (None,) * 3,
      (r'A without $-$ A with normalisation', lambda e: e['Z3']['Anone_Anorm'], 0), (r'B with $-$ A without normalisation', lambda e: e['Z3']['Bnorm_Anone'], 0), (r'C with $-$ A without normalisation', lambda e: e['Z3']['Cnorm_Anone'], 0), (r'(B $-$ A) with $-$ (B $-$ A) without normalisation', lambda e: e['Z3']['BA_inter'], 0), ('AP, without $-$ with normalisation', lambda e: e['Z3']['AP'], 0), ('AUC, without $-$ with normalisation', lambda e: e['Z3']['AUC'], 0)]
rows = []
for t, g, pt in CT:
    if t is None: continue
    rows.append(mc(13, t)); f = (lambda x: num(100 * x, 1)) if pt else (lambda x: num(x, 3))
    for m in FOUR: rows.append(L_(r'\quad ' + tex(m), *[y for c, _ in COL for r in [by(g(N[c]), m)] for y in (f(r['d']), '[' + f(r['ci95'][0]) + ', ' + f(r['ci95'][1]) + ']', f"{r['pos']}/{r['neg']}", pv(r['p_holm']))]))
cut = [i for i, r in enumerate(rows) if 'multicolumn{13}' in r]; half = cut[11]
for nme, rr_, lab, cont in (('k14_tests1.tex', rows[:half], 'tab:s-tests1', ''), ('k14_tests2.tex', rows[half:], 'tab:s-tests2', ' (continued)')):
    table(os.path.join(S, nme), r'Tests for the rules of Tables~\ref{tab:s-allrules} and~\ref{tab:s-allrulesG}' + cont + r': mean difference over datasets, 95\% CI, datasets with a positive/negative difference, exact two-sided $p$ with Holm correction over the four networks. G-mean unless stated otherwise; embedding with normalisation unless stated otherwise. $^{\dagger}$: not in the protocol.', lab, 'lrcrrrcrrrcrr', [' & ' + ' & '.join(r'\multicolumn{4}{c}{%s}' % l for _, l in COL) + r' \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-13}', 'Network' + r' & mean & 95\% CI & $+/-$ & $p_H$' * 3 + r' \\'], rr_, size=r'\fontsize{6}{7.2}\selectfont', sep='2pt')

# ---- supplement S15: size of the minority class
rows = [L_(l, str(z['alone']['n']), num(z['alone']['slope'], 4), ci(z['alone']['ci95'], 4), num(z['with_ir']['slope'], 4), ci(z['with_ir']['ci95'], 4)) for k, l in COL + [('pooled', 'all three, collection as a further term')] for z in [N['Z6'][k]]]
table(os.path.join(S, 'k14_slope.tex'), r'Advantage of copies over loss weights in F1($t_F$), mean of both kinds of weights, normalised embedding, constant divisor, against the natural logarithm of the mean number of minority objects in the training part: slope of the least-squares line and 95\% bootstrap interval over tasks, alone and with the logarithm of the imbalance ratio as a second variable. Exploratory.', 'tab:s-slope', 'lrrcrc', [r' & & \multicolumn{2}{c}{alone} & \multicolumn{2}{c}{with imbalance ratio} \\ \cmidrule(lr){3-4}\cmidrule(l){5-6}', r'Data & tasks & slope & 95\% CI & slope & 95\% CI \\'], rows)

# ---- supplement S15: factorial experiment
if 'W' in N:
    rows = []
    for m in FOUR:
        for j, c in enumerate(('si', 'ai', 'sf', 'af')): rows.append(L_(tex(m) if j == 0 else '', CE[c], ST[c], *[f1(100 * W['seed'][v + '_cells'][m][c][k]) for v in ('one', 'out') for k in ('True', 'False')], *[u3(W['seed']['G_cells'][m][c][k]) for k in ('True', 'False')], f"{W['L_means'][m][c]:.4f}"))
        rows.append(GAP)
    table(os.path.join(S, 'k14_factorial.tex'), r'Factorial experiment on 56 KEEL datasets, 10 folds, three seeds: share of runs with a single predicted class and with $t_G$ outside $(L,U]$, and G-mean, when the threshold comes from inner models with the same or with another seed; mean lower bound $L$. Objects: training objects of the final model (all, or a stratified sample of two thirds); steps: number of training steps, as in the inner models or as prescribed by the full training part.', 'tab:s-factorial', 'lllrrrrrrr',
          [r' & & & \multicolumn{2}{c}{one class (\%)} & \multicolumn{2}{c}{outside $(L,U]$ (\%)} & \multicolumn{2}{c}{G-mean} & \\ \cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}', r'Network & Objects & Steps & same & other & same & other & same & other & $L$ \\'], rows[:-1])
    rows = []
    for t, g in ((r'W1, objects: all $-$ 2/3 at the steps of the inner models, seeds 1 and 2 (confirmatory)', lambda v: W['conf'][v]['objects']), (r'W1, the same, all three seeds', lambda v: W['all'][v]['objects']), (r'objects at the full number of steps, all three seeds', lambda v: W['all'][v]['objects_full']), (r'W2, steps: full $-$ inner, all objects, all three seeds', lambda v: W['all'][v]['steps']), (r'W3, seed: another $-$ same, mean of the four cells', lambda v: W['seed'][v]), (r'W3, the usual refitted model only', lambda v: W['seed'][v + '_af'])):
        rows.append(mc(10, t))
        for m in FOUR: rows.append(L_(r'\quad ' + tex(m), *[y for r in [by(g('one'), m)] for y in (num(100 * r['d'], 1), '[' + num(100 * r['ci95'][0], 1) + ', ' + num(100 * r['ci95'][1], 1) + ']', f"{r['pos']}/{r['neg']}", pv(r['p']), pv(r['p_holm']))], *[y for v, f in (('out', lambda x: num(100 * x, 1)), ('G', n3)) for r in [by(g(v), m)] for y in (f(r['d']), pv(r['p_holm']))]))
    table(os.path.join(S, 'k14_wtests.tex'), r'Tests for Table~\ref{tab:s-factorial}: change in percentage points of the share of runs with a single class, with 95\% CI, datasets with a positive/negative change, exact two-sided $p$ without and with Holm correction over the four networks, and secondary outcomes. NEQ of the 56 datasets have so few objects that both numbers of steps are equal.'.replace('NEQ', str(W['equal_steps'])), 'tab:s-wtests', 'lrcrrrrrrr', [r' & \multicolumn{5}{c}{one class} & \multicolumn{2}{c}{outside $(L,U]$} & \multicolumn{2}{c}{G-mean} \\ \cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}', r'Contrast and network & mean & 95\% CI & $+/-$ & $p$ & $p_H$ & mean & $p_H$ & mean & $p_H$ \\'], rows, sep='3.2pt')

# ---- supplement S15: fixed scale
if HS:
    rows = []
    for t, g, f, cik in ((r'S1: single-class runs, fixed $-$ learned head (points)', lambda e: e['S1'], lambda x: num(100 * x, 1), 'ci95'), (r'S2: G-mean, rule A, fixed $-$ learned head', lambda e: e['S2'], n3, 'ci95'), (r'S3: AP, fixed $-$ learned head (90\% CI)', lambda e: e['S3'], n3, 'ci90'), (r'AUC, fixed $-$ learned head', lambda e: e['AUC'], n3, 'ci95'), (r'G-mean, rule A, fixed head $-$ no normalisation', lambda e: e['none']['G'], n3, 'ci95'), (r'AP, fixed head $-$ no normalisation', lambda e: e['none']['AP'], n3, 'ci95'), (r'AUC, fixed head $-$ no normalisation', lambda e: e['none']['AUC'], n3, 'ci95'), (r'G-mean, fixed head, rule A $-$ learned head, rule B', lambda e: e['vsB'], n3, 'ci95'), (r'G-mean, fixed head, B $-$ A', lambda e: e['BA'], n3, 'ci95')):
        rows.append(mc(13, t))
        for m in FOUR: rows.append(L_(r'\quad ' + tex(m), *[y for c, _ in COL for r in [by(g(N[SC[c]]), m)] for y in (f(r['d']), '[' + f(r[cik][0]) + ', ' + f(r[cik][1]) + ']', f"{r['pos']}/{r['neg']}", pv(r['p_holm']))]))
    table(os.path.join(S, 'k14_scale.tex'), r'Head with a fixed scale, constant divisor, three seeds. Mean difference over datasets, 95\% CI (S3: 90\%), datasets with a positive/negative difference, exact two-sided $p$ with Holm correction over the four networks. The hypotheses S1--S3 concern the new tasks; KEEL and the independent tasks are from the earlier runs.', 'tab:s-scale83', 'lrcrrrcrrrcrr', [' & ' + ' & '.join(r'\multicolumn{4}{c}{%s}' % l for _, l in COL) + r' \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-13}', 'Network' + r' & mean & CI & $+/-$ & $p_H$' * 3 + r' \\'], rows, size=r'\fontsize{6}{7.2}\selectfont', sep='2pt')
print('K14 tables written; blocks:', 'W' if 'W' in N else '-', 'S' if HS else '-')
