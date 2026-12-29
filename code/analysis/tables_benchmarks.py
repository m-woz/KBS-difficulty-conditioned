"""Tables of the comparisons on the two benchmarks. Usage: python tables_benchmarks.py (after tables_mixtures.py)"""
from tables_common import *
tex = base_tex; N = numbers('benchmarks')
K, I = N['kbs'], N['kbs_ind']
# ------------------------------------------------------------------ main results
cK, cI = ['AUC', 'AP', 'G@05', 'F1@05', 'G@tG', 'F1@tF1', 'single@tG'], ['AUC', 'AP', 'F1@tF1', 'single@tG']
best = lambda E, c: max((round(E['means'][m][c], 3) for m in ORDER if m in E['means']))
L = [r'\begin{table}[!tbp]', r'\centering',
     r'\caption{Results on the 56 KEEL datasets and the 23 independent tasks, means over datasets (10 folds, 3 seeds). G: G-mean; 0.5: default'
     r' threshold; chosen threshold: G at $t_G$ and F1 at $t_F$, both from inner cross-validation; fail: share of the fold--seed runs (\%) in which'
     r' $t_G$ labels all objects as one class; cw: class weights. Best value in bold.}', r'\label{tab:main}', r'\scriptsize', r'\setlength{\tabcolsep}{3.2pt}',
     r'\begin{tabular}{@{}l' + 'r' * 7 + r'@{\hspace{8pt}}' + 'r' * 4 + r'@{}}', r'\toprule',
     r' & \multicolumn{7}{c}{KEEL (56)} & \multicolumn{4}{c}{Independent (23)} \\ \cmidrule(r){2-8}\cmidrule(l){9-12}',
     r' & & & \multicolumn{2}{c}{0.5} & \multicolumn{3}{c}{chosen threshold} & & & \multicolumn{2}{c}{chosen} \\ \cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(l){11-12}',
     r'Pipeline & AUC & AP & G & F1 & G & F1 & fail & AUC & AP & F1 & fail \\', r'\midrule']
for m in ORDER:
    if m in BRK: L.append(r'\addlinespace[2pt]')
    row = [tex(m)]
    for E, cs in ((K, cK), (I, cI)):
        for c in cs:
            if m not in E['means']: row.append(''); continue
            v = E['means'][m][c]
            row.append(f'{100 * v:.1f}' if c == 'single@tG' else (r'\textbf{%.3f}' % v if round(v, 3) == best(E, c) else f'{v:.3f}'))
    L.append(' & '.join(row) + r' \\')
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']; write(os.path.join(T, 'tab_main.tex'), L)

# ------------------------------------------------------------------ paired comparisons (article)
def comp_rows(blocks, fams=('design', 'ordering')):
    L = []
    for j, (title, pairs) in enumerate(blocks):
        if j: L.append(r'\addlinespace[3pt]')
        L.append(r'\multicolumn{9}{@{}l}{\emph{' + title + r'}} \\')
        for a, b, mets, fam in pairs:
            L.append(r'\multicolumn{9}{@{}l}{' + tex(a) + ' $-$ ' + tex(b) + r'} \\')
            for m in mets:
                rk, ri = get(K, f'{fam}|{grp(m)}', a, b, m), get(I, f'{fam}|{grp(m)}', a, b, m)
                L.append(' & '.join([r'\quad ' + MN[m], num(rk['d'], 3), ci(rk['ci90']), pv(rk['p_holm']), pv(rk['tost']), num(rk['fam'], 3) + ' ' + ci(rk['fam_ci95']),
                                     num(ri['d'], 3) if ri else '', pv(ri['p_holm']) if ri else '', pv(ri['tost']) if ri else '']) + r' \\')
    return L
HEAD = [r'\begin{tabular}{@{}lrcrrc@{\hspace{10pt}}rrr@{}}', r'\toprule', r' & \multicolumn{5}{c}{KEEL (56 datasets, 14 families)} & \multicolumn{3}{c}{Independent (23 tasks)} \\ \cmidrule(r){2-6}\cmidrule(l){7-9}',
        r'Difference & mean & 90\% CI & $p_H$ & $p_{\mathrm{eq}}$ & family mean [95\% CI] & mean & $p_H$ & $p_{\mathrm{eq}}$ \\', r'\midrule']
BL = [('Allocation: object level minus class level', [(D2, U, ['AUC', 'AP', 'F1@tF1'], 'design'), (IL, WB, ['AUC', 'AP', 'F1@tF1'], 'design')]),
      ('Mechanism: copies in the batch minus weights in the loss', [(U, WB, ['AUC', 'AP', 'F1@tF1'], 'design'), (D2, IL, ['AUC', 'AP', 'F1@tF1'], 'design')]),
      ('Ordering: the same weights assigned differently', [(D2, SH, ['AUC', 'AP', 'G@tG', 'F1@tF1'], 'ordering'), (D2, RV, ['AUC', 'AP', 'G@tG', 'F1@tF1'], 'ordering')])]
L = [r'\begin{table}[!tbp]', r'\centering', r'\caption{Paired differences between pipelines. 90\% CI: $t$ interval of the mean over datasets, the one used by the equivalence test;'
     r' $p_H$: Wilcoxon test with Holm correction within the family of comparisons; $p_{\mathrm{eq}}$: equivalence test (TOST) with margins 0.01 for AUC and 0.02 otherwise; family mean: mean'
     r' over source families with cluster-bootstrap interval. Effect sizes and win counts are in Supplementary Section~S8.}', r'\label{tab:mech}', r'\scriptsize', r'\setlength{\tabcolsep}{2.6pt}'] + HEAD + comp_rows(BL) + [r'\bottomrule', r'\end{tabular}', r'\end{table}']
write(os.path.join(T, 'tab_mech.tex'), L)

# ------------------------------------------------------------------ threshold transfer (article) and complete (supplement)
SEL = ['plain', WB, IL, U, D2, SH, RV, 'SMOTE->net', 'Focal', 'LA', 'LDAM-DRW', 'CB', 'RF (class weights)', 'SMOTE->RF', 'SVM', 'LightGBM (class weights)']
TC = ['G@05', 'G@tG', 'G@shrunk', 'G@cross', 'G@own', 'G@rate', 'G@oracle']
def thr_table(E, sel, cap, lab, path, pos='!tbp', size=r'\scriptsize'):
    L = [r'\begin{table}[%s]' % pos, r'\centering', r'\caption{' + cap + '}', r'\label{' + lab + '}', size, r'\setlength{\tabcolsep}{3.2pt}', r'\begin{tabular}{@{}lrrrrrrrrrrr@{}}', r'\toprule',
         r' & \multicolumn{7}{c}{G-mean with threshold} & \multicolumn{2}{c}{one class, $t_G$ (\%)} & \multicolumn{2}{c}{one class (\%)} \\ \cmidrule(r){2-8}\cmidrule(lr){9-10}\cmidrule(l){11-12}',
         r'Pipeline & 0.5 & $t_G$ & shrunk & cross-fit & no refit & rate & oracle & minority & majority & no refit & rate \\', r'\midrule']
    for m in sel:
        if m not in E['means']: continue
        if m == 'RF (class weights)' or m == 'RF': L.append(r'\addlinespace[2pt]')
        r = E['means'][m]; L.append(' & '.join([tex(m)] + [f'{r[c]:.3f}' for c in TC] + [f"{100 * r['allpos@tG']:.1f}", f"{100 * r['allneg@tG']:.1f}", f"{100 * r['single@own']:.1f}", f"{100 * r['single@rate']:.1f}"]) + r' \\')
    write(path, L + [r'\bottomrule', r'\end{tabular}', r'\end{table}'])
CAPT = (r'Threshold transfer on {}. G-mean at the default threshold; at $t_G$, chosen on the pooled held-out scores of the inner models and applied to the refitted model; at $t_G$ moved half-way to 0.5 on the logit'
        r' scale (shrunk); at $t_G$ applied to the mean test score of the inner models (cross-fit); for each inner model with the threshold chosen on its own held-out scores (no refit, mean of the three); at the score exceeded by the same share of test'
        r' objects as of training objects at $t_G$ (rate, uses the unlabelled test scores); and at the best threshold on the test labels (oracle, a bound). One class: share of the fold--seed runs in which all objects are labelled as minority or as majority.')
thr_table(K, SEL, CAPT.replace('{}', 'KEEL'), 'tab:thr', os.path.join(T, 'tab_thr.tex'))
thr_table(K, ORDER, r'Threshold transfer on KEEL, all pipelines. Columns as in Table~5 of the article.', 'tab:s-thr-kbs', os.path.join(S, 'thr_kbs.tex'), 'H')
thr_table(I, ORDER, r'Threshold transfer on the independent tasks. Columns as in Table~5 of the article.', 'tab:s-thr-ind', os.path.join(S, 'thr_kbs_ind.tex'), 'H')

# ------------------------------------------------------------------ hypotheses H1-H4
H, HK = I['H'], K['H']
rows = [('H1', r'AUC, shuffled $\dt$ (equivalence)', 'H1', 'supported'), ('H2', r'precision at 0.5, reversed $\dt$', 'H2p', None), ('', r'recall at 0.5, reversed $\dt$', 'H2r', None),
        ('H3', r'one-class runs, shuffled $\dt$', 'H3s', None), ('', r'one-class runs, reversed $\dt$', 'H3r', None), ('H4', r'G($t_G$), shuffled $\dt$', 'H4', None)]
L = [r'\begin{table}[!tbp]', r'\centering', r'\caption{Hypotheses specified before the runs on 23 tasks from 18 other families. Differences are iw-BCE($\dt$) minus the comparator; signs: tasks with the predicted against the'
     r' opposite sign (the remaining tasks are ties). H1: TOST with margin 0.01; H2--H4: one-sided Wilcoxon tests, zero differences dropped, Holm within a hypothesis. The KEEL columns give the same statistics on the data on which the hypotheses were formed.}',
     r'\label{tab:k3}', r'\scriptsize', r'\setlength{\tabcolsep}{3.5pt}', r'\begin{tabular}{@{}llrcrcl@{\hspace{8pt}}rr@{}}', r'\toprule', r' & & \multicolumn{5}{c}{Independent tasks} & \multicolumn{2}{c}{KEEL} \\ \cmidrule(r){3-7}\cmidrule(l){8-9}',
     r' & Measure, comparator & mean & 90\% CI & $p$ & signs & outcome & mean & $p$ \\', r'\midrule']
neg = {'H2p', 'H3s', 'H3r'}
for h, lab, k, o in rows:
    r, q = H[k], HK[k]; p = r['tost'] if k == 'H1' else r.get('p_holm', r['p']); pk = q['tost'] if k == 'H1' else q.get('p_holm', q['p'])
    s = '--' if k == 'H1' else (f"{r['neg']}/{r['pos']}" if k in neg else f"{r['pos']}/{r['neg']}")
    L.append(' & '.join([h, lab, num(r['d'], 3), ci(r['ci90']), pv(p), s, o or 'not supported', num(q['d'], 3), pv(pk)]) + r' \\')
write(os.path.join(T, 'tab_k3.tex'), L + [r'\bottomrule', r'\end{tabular}', r'\end{table}'])

# ================================================================== supplement
FAMN = {'design': r'$2\times2$ design', 'ordering': 'orderings', 'generators': 'generators', 'baselines': 'comparators', 'design_fixed': r'$2\times2$ design, constant divisor', 'design_nonorm': r'$2\times2$ design and reversed ordering, no normalisation'}
GN = {'A': 'threshold-free measures and threshold 0.5', 'B': 'thresholds chosen for the measure', 'C': r'F1 at the G-mean threshold $t_G$'}
def longcomp(E, path, cap, lab, small=False):
    cols = r'@{}l@{\hspace{4pt}}lrrrrcrcc@{}'
    head = r'Difference & Measure & mean & $d_z$ & W/T/L & $p_H$ & 90\% CI & $p_{\mathrm{eq}}$ & family mean [95\% CI] & leave one family out \\'
    if small: cols = r'@{}l@{\hspace{4pt}}lrrrrrc@{}'; head = r'Difference & Measure & mean & $d_z$ & W/T/L & $p$ & $p_H$ & 90\% CI \\'
    nc = 8 if small else 10
    L = [r'\begin{longtable}{' + cols + '}', r'\caption{' + cap + r'}\label{' + lab + r'}\\', r'\toprule ' + head + r' \midrule\endfirsthead',
         r'\multicolumn{%d}{@{}l}{\emph{Table \thetable, continued}} \\ \toprule ' % nc + head + r' \midrule\endhead', r'\bottomrule\endfoot']
    for fam in FAMN:
        for g in 'ABC':
            rs = E['comp'].get(f'{fam}|{g}' + ('|nosmall' if small else ''))
            if not rs: continue
            L.append(r'\multicolumn{%d}{@{}l}{\emph{%s; %s}} \\*' % (nc, FAMN[fam], GN[g])); prev = None
            for r in rs:
                lab_ = '' if prev == (r['a'], r['b']) else tex(r['a']) + ' $-$ ' + tex(r['b']); prev = (r['a'], r['b'])
                x = [lab_, MN[r['m']], num(r['d']), num(r['dz'], 2), f"{r['w']}/{r['t']}/{r['l']}"]
                x += [pv(r['p']), pv(r['p_holm']), ci(r['ci90'])] if small else [pv(r['p_holm']), ci(r['ci90']), pv(r['tost']), num(r['fam'], 3) + ' ' + ci(r['fam_ci95']), ci(r['lofo'])]
                L.append(' & '.join(x) + r' \\')
    write(path, L + [r'\end{longtable}'])
note = (r' W/T/L: datasets with a difference above 0.005, within $\pm0.005$, below $-0.005$; $p_H$: Wilcoxon, Holm within each block; $p_{\mathrm{eq}}$: TOST with the 90\% interval shown; last column: range of the family mean when one family is left out.'
        r' $^{c}$: constant divisor of the loss; $^{u}$: embedding without normalisation.')
longcomp(K, os.path.join(S, 'comp_kbs.tex'), 'All paired comparisons on the 56 KEEL datasets.' + note, 'tab:s-comp-kbs'); longcomp(I, os.path.join(S, 'comp_kbs_ind.tex'), 'All paired comparisons on the 23 independent tasks. Columns as in Table~\\ref{tab:s-comp-kbs}.', 'tab:s-comp-ind')
longcomp(K, os.path.join(S, 'small_kbs.tex'), f"Paired comparisons on {K['n_datasets'] - len(K['small'])} of the 56 KEEL datasets, without the {len(K['small'])} datasets with at most 7 minority objects in a training fold; $p$: uncorrected Wilcoxon test, $p_H$: with Holm correction.", 'tab:s-small-kbs', True)
longcomp(I, os.path.join(S, 'small_kbs_ind.tex'), f"Paired comparisons on {I['n_datasets'] - len(I['small'])} of the 23 independent tasks, without the task with at most 7 minority objects in a training fold. Columns as in Table~\\ref{{tab:s-small-kbs}}.", 'tab:s-small-ind', True)

# interaction
L = [r'\begin{table}[H]', r'\centering', r'\caption{Main effects and interaction in the $2\times2$ design. Mechanism: mean effect of copies against loss weights over both allocations; allocation: mean effect of the difficulty against the equal allocation over both mechanisms;'
     r' interaction: effect of copies under the difficulty allocation minus their effect under the equal allocation. Mean over datasets with 95\% $t$ interval and uncorrected Wilcoxon $p$.}', r'\label{tab:s-inter}', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{@{}llrcrrcrrcr@{}}', r'\toprule',
     r' & & \multicolumn{3}{c}{mechanism} & \multicolumn{3}{c}{allocation} & \multicolumn{3}{c}{interaction} \\ \cmidrule(r){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}', r'Data & Measure & mean & 95\% CI & $p$ & mean & 95\% CI & $p$ & mean & 95\% CI & $p$ \\', r'\midrule']
for E, lab in ((K, 'KEEL'), (I, 'Ind.')):
    for tag, tl in (('', ''), ('fixed', ', constant divisor'), ('nonorm', ', no normalisation')):
        ks = [k for k in E['interaction'] if k.split('|')[0] == tag]
        for i, k in enumerate(ks):
            r = E['interaction'][k]; L.append(' & '.join([(lab + tl) if i == 0 else '', MN[k.split('|')[1]]] + [x for w in ('mech', 'alloc', 'inter') for x in (num(r[w]['d'], 3), ci(r[w]['ci95']), pv(r[w]['p']))]) + r' \\')
        if ks: L.append(r'\addlinespace[2pt]')
write(os.path.join(S, 'interaction.tex'), L + [r'\bottomrule', r'\end{tabular}', r'\end{table}'])

# criterion-specific F-beta and expected cost
for E, nm, title in ((K, 'kbs', 'KEEL'), (I, 'kbs_ind', 'independent tasks')):
    C = [1, 2, 5, 10, 20, 50]; nm_ = [m for m in ORDER if m in E['means']]
    L = [r'\begin{table}[H]', r'\centering', r'\caption{Thresholds chosen by inner cross-validation for the reported criterion, ' + title + r'. $F_\beta$; mean rank and mean of the normalised expected cost $\mathrm{NEC}_c=\frac{\pi_0\mathrm{FPR}+c\,\pi_1\mathrm{FNR}}{\min(\pi_0,c\,\pi_1)}$ of the test fold'
         r' (a missed minority object costs $c$ false alarms; 1 is the cost of the better constant classifier). All ' + str(len(nm_)) + r' pipelines are ranked together, average ranks for ties, so each rank column sums to ' + str(len(nm_) * (len(nm_) + 1) // 2) + r'.}',
         r'\label{tab:s-crit-' + nm + '}', r'\scriptsize', r'\setlength{\tabcolsep}{2.8pt}', r'\begin{tabular}{@{}lrrr@{\hspace{7pt}}rrrrrr@{\hspace{7pt}}rrrrrr@{}}', r'\toprule',
         r' & & & & \multicolumn{6}{c}{mean rank of the cost, $c=$} & \multicolumn{6}{c}{mean cost, $c=$} \\ \cmidrule(r){5-10}\cmidrule(l){11-16}', r'Pipeline & $F_{1/2}$ & F1 & $F_2$ & ' + ' & '.join(str(c) for c in C) + ' & ' + ' & '.join(str(c) for c in C) + r' \\', r'\midrule']
    for m in nm_:
        r = E['means'][m]; L.append(' & '.join([tex(m), f"{r['F05@tF05']:.3f}", f"{r['F1@tF1']:.3f}", f"{r['F2@tF2']:.3f}"] + [f"{E['cost'][str(c)]['rank'][m]:.1f}" for c in C] + [f"{E['cost'][str(c)]['mean'][m]:.2f}" for c in C]) + r' \\')
    write(os.path.join(S, f'crit_{nm}.tex'), L + [r'\bottomrule', r'\end{tabular}', r'\end{table}'])
L = [r'\begin{table}[H]', r'\centering', r'\caption{Tests of the $F_\beta$ differences iw-BCE($\dt$) minus comparator, thresholds chosen for the reported criterion. Wilcoxon tests with Holm correction over all rows of a benchmark.}', r'\label{tab:s-fbeta}', r'\scriptsize', r'\setlength{\tabcolsep}{4pt}',
     r'\begin{tabular}{@{}llrcrc@{\hspace{8pt}}rcrc@{}}', r'\toprule', r' & & \multicolumn{4}{c}{KEEL} & \multicolumn{4}{c}{Independent tasks} \\ \cmidrule(r){3-6}\cmidrule(l){7-10}', r'Comparator & Measure & mean & 90\% CI & $p_H$ & W/T/L & mean & 90\% CI & $p_H$ & W/T/L \\', r'\midrule']
pi = {(r['b'], r['m']): r for r in I['fbeta']}; prev = None
for r in K['fbeta']:
    q = pi.get((r['b'], r['m'])); f = lambda z: [num(z['d'], 3), ci(z['ci90']), pv(z['p_holm']), f"{z['w']}/{z['t']}/{z['l']}"] if z else [''] * 4
    L.append(' & '.join([tex(r['b']) if prev != r['b'] else '', {'F1@tF1': 'F1'}.get(r['m'], MN[r['m']])] + f(r) + f(q)) + r' \\'); prev = r['b']
write(os.path.join(S, 'fbeta_tests.tex'), L + [r'\bottomrule', r'\end{tabular}', r'\end{table}'])

# failure decomposition, own threshold tests, single-class folds by minority size, seed noise
L = [r'\begin{table}[H]', r'\centering', r'\caption{Decomposition of differences in G($t_G$) by run (fold and seed): contribution of the runs in which at least one of the two models labels all objects as one class (failure) and of the remaining, common runs; mean G($t_G$) of both pipelines in the common runs.}', r'\label{tab:s-decomp}', r'\scriptsize',
     r'\begin{tabular}{@{}llrrrrrr@{}}', r'\toprule', r'Data & Difference & total & failure & common runs & share common (\%) & first & second \\', r'\midrule']
for E, lab in ((K, 'KEEL'), (I, 'Ind.')):
    for i, (k, r) in enumerate(E['decomp'].items()):
        a, b = k.split('|'); L.append(' & '.join([lab if i == 0 else '', tex(a) + ' $-$ ' + tex(b), num(r['total'], 3), num(r['failure'], 3), num(r['rest'], 3), f"{100 * r['share_common']:.1f}", f"{r['common_mean_a']:.3f}", f"{r['common_mean_b']:.3f}"]) + r' \\')
write(os.path.join(S, 'decomp.tex'), L + [r'\bottomrule', r'\end{tabular}', r'\end{table}'])
L = [r'\begin{table}[H]', r'\centering', r'\caption{Where the loss of G-mean at $t_G$ comes from: gain when the refitted model gets the rate-transferred or the oracle threshold, split into the runs in which $t_G$ labels all objects as one class (fail) and the others (rest); number of failing runs, folds and datasets; share of failing runs (\%) by the number of minority objects in the training fold.}',
     r'\label{tab:s-gain}', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{@{}lrrrrrrr@{\hspace{7pt}}rrrrr@{}}', r'\toprule', r' & \multicolumn{2}{c}{rate} & \multicolumn{2}{c}{oracle} & \multicolumn{3}{c}{failing} & \multicolumn{5}{c}{failing runs (\%) by $N_1$} \\ \cmidrule(r){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(l){9-13}',
     r'Pipeline (KEEL) & fail & rest & fail & rest & runs & folds & datasets & $<$10 & 10--19 & 20--39 & 40--79 & $\ge$80 \\', r'\midrule']
for m in ORDER:
    g = K['gain'][m]; L.append(' & '.join([tex(m)] + [num(g[c], 3) for c in ('rate|fail', 'rate|rest', 'oracle|fail', 'oracle|rest')] + [str(g[c]) for c in ('n_fail', 'n_fail_folds', 'n_fail_ds')] + [f'{100 * v:.1f}' for v in K['single_by_n1'][m]]) + r' \\')
write(os.path.join(S, 'gain.tex'), L + [r'\bottomrule', r'\end{tabular}', r'\end{table}'])
L = [r'\begin{table}[H]', r'\centering', r'\caption{Training noise: mean over datasets of the standard deviation over the three seeds of the fold-averaged measure.}', r'\label{tab:s-seeds}', r'\scriptsize', r'\begin{tabular}{@{}lrrrrr@{\hspace{8pt}}rrrrr@{}}', r'\toprule',
     r' & \multicolumn{5}{c}{KEEL} & \multicolumn{5}{c}{Independent tasks} \\ \cmidrule(r){2-6}\cmidrule(l){7-11}', 'Pipeline & ' + ' & '.join([MN[c] for c in ('AUC', 'AP', 'G@05', 'F1@05', 'F1@tF1')] * 2) + r' \\', r'\midrule']
for m in ORDER:
    f = lambda E: [f"{E['seed_sd'][m][c]:.4f}" for c in ('AUC', 'AP', 'G@05', 'F1@05', 'F1@tF1')] if m in E['seed_sd'] else [''] * 5
    L.append(' & '.join([tex(m)] + f(K) + f(I)) + r' \\')
write(os.path.join(S, 'seed_noise.tex'), L + [r'\bottomrule', r'\end{tabular}', r'\end{table}'])
print('tables written')

# ================================================================== analysis-to-experiment map, mechanism under three conditions, outcomes of the predictions
if 'fixed_P3' in K and 'fixed_P3' in I:
    fx = lambda m: m + ' [fixed]'; nn = lambda m: m + ' [no norm]'; X = json.load(open(os.path.join(S, 'mixtures_numbers.json')))
    L = [r'\begin{table}[!tbp]', r'\centering', r'\caption{From the analysis to the experiments: the question each statement answers, what it predicts, where the prediction is tested, and the outcome.}', r'\label{tab:map}', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}', r'\renewcommand{\arraystretch}{1.12}',
         r'\begin{tabular}{@{}>{\raggedright\arraybackslash}p{1.75cm}>{\raggedright\arraybackslash}p{2.9cm}>{\raggedright\arraybackslash}p{3.45cm}>{\raggedright\arraybackslash}p{1.65cm}>{\raggedright\arraybackslash}p{3.0cm}@{}}', r'\toprule', r'Statement & Question & Prediction & Test & Outcome \\', r'\midrule']
    R = [('Lemma~\\ref{lem:expectation}', 'Do allocations differ only in who receives the copies?', 'same budget and class balance for all', 'by design', '--'),
         ('Proposition~\\ref{prop:limit}', 'Do copies and loss weights minimise the same function?', 'only with a constant divisor; a true effect of the mechanism survives it', '$2\\times2$ design, Section~\\ref{sec:rq2}', 'advantage of copies survives'),
         ('Proposition~\\ref{prop:noise}', 'What differs when the target is the same?', 'copies less noisy if $\\varphi N/N_1>m$; their advantage grows with the noise ratio', 'simulation, Section~\\ref{sec:rq2}', 'formula holds; weak relation to the advantage on KEEL, none confirmed on independent tasks'),
         ('Theorem~\\ref{thm:exchange}, Corollary~\\ref{cor:controls}', 'Can an allocation change the ranking or the operating point?', 'equal AUC; TPR and FPR higher for difficulty, lower for reversed weights', 'Sections~\\ref{sec:k7}, \\ref{sec:rq1}, \\ref{sec:k3}', 'AUC equivalent; shift confirmed for large samples and early training, almost absent in trained benchmark networks'),
         ('Corollary~\\ref{cor:resolution}', 'Does equal order imply equal ranking quality?', 'AP: difficulty $<$ equal $\\approx$ shuffled $<$ reversed, lost among easy minority objects', 'Sections~\\ref{sec:k7}, \\ref{sec:rq1}', 'confirmed on mixtures and KEEL; same sign, not significant, on independent tasks'),
         ('Proposition~\\ref{prop:range}', 'Why does a tuned threshold fail after refitting?', 'failures disappear without normalisation and without refitting', 'Section~\\ref{sec:rq3}', 'confirmed')]
    for r in R: L.append(' & '.join(r) + r' \\' + (r'\addlinespace[3pt]' if r is not R[-1] else ''))
    write(os.path.join(T, 'tab_map.tex'), L + [r'\bottomrule', r'\end{tabular}', r'\end{table}'])
    L = [r'\begin{table}[!tbp]', r'\centering', r'\caption{Effect of the mechanism, copies in the batch minus weights in the loss, under three conditions: usual implementation, constant divisor of the loss (same expected gradient, Proposition~\ref{prop:limit}a), and embedding without normalisation. Mean over datasets, 90\% CI,'
         r' Wilcoxon test with Holm correction as in Table~\ref{tab:mech}.}', r'\label{tab:cond}', r'\scriptsize', r'\setlength{\tabcolsep}{3.5pt}', r'\begin{tabular}{@{}lllrcrrcr@{}}', r'\toprule', r' & & & \multicolumn{3}{c}{KEEL (56)} & \multicolumn{3}{c}{Independent (23)} \\ \cmidrule(r){4-6}\cmidrule(l){7-9}', r'Weights & Measure & Condition & mean & 90\% CI & $p_H$ & mean & 90\% CI & $p_H$ \\', r'\midrule']
    for a, b, wl in ((U, WB, 'class level'), (D2, IL, 'object level')):
        for j, m in enumerate(('F1@tF1', 'AP')):
            for i, (fam, q, cl) in enumerate((('design', lambda z: z, 'usual'), ('design_fixed', fx, 'constant divisor'), ('design_nonorm', nn, 'no normalisation'))):
                r, z = get(K, f'{fam}|{grp(m)}', q(a), q(b), m), get(I, f'{fam}|{grp(m)}', q(a), q(b), m)
                L.append(' & '.join([wl if i == j == 0 else '', MN[m] if i == 0 else '', cl, num(r['d'], 3), ci(r['ci90']), pv(r['p_holm']), num(z['d'], 3), ci(z['ci90']), pv(z['p_holm'])]) + r' \\')
        if a == U: L.append(r'\addlinespace[2pt]')
    write(os.path.join(T, 'tab_cond.tex'), L + [r'\bottomrule', r'\end{tabular}', r'\end{table}'])
    # outcomes of P1-P10
    c = lambda v, nd=3: num(v, nd); rows = []; k7 = X['k7b']; A = lambda *t: rows.append(' & '.join(t) + r' \\')
    A('P1', r'differences in AUC and AP vanish with $N$', r'mixtures, $N=500\to32\,000$, difficulty $-$ equal', f"AP {c(k7['True|delta|500']['d_ap'])} $\\to$ {c(k7['True|delta|32000']['d_ap'])}; AUC {c(k7['True|delta|500']['d_auc'])} $\\to$ {c(k7['True|delta|32000']['d_auc'])}", r'in part: for $N_0/N_1=5$, not yet for 20')
    A('', 'shifts approach the population values', r'the same, TPR and FPR', f"TPR {c(k7['True|delta|500']['d_tpr'])} $\\to$ {c(k7['True|delta|32000']['d_tpr'])} (limit {c(k7['True|delta|32000']['pop_tpr'])}); FPR {c(k7['True|delta|500']['d_fpr'])} $\\to$ {c(k7['True|delta|32000']['d_fpr'])} (limit {c(k7['True|delta|32000']['pop_fpr'])})", 'yes')
    pl = X['plug']; A('P2', 'plug-in shift correlates with the observed one', 'KEEL, four correlations', '; '.join(f"${pl['kbs|delta|' + b][v]['rho']:+.2f}$" for b in ('reversed', 'uniform') for v in ('tpr', 'fpr')), 'no')
    for E, lab in ((K, 'KEEL'), (I, 'independent')):
        A('P3' if E is K else '', r'copies better with a constant divisor, F1($t_F$)' if E is K else '', lab, '; '.join(f"{c(r['d'])} (Holm $p$ {pv(r['p_holm'])})" for r in E['fixed_P3']), 'yes')
    for E, lab in ((K, 'KEEL'), (I, 'independent')):
        A('P4' if E is K else '', 'advantage grows with the noise ratio' if E is K else '', lab, '; '.join(f"$\\varrho={E['P4'][t + '|F1@tF1']['rho']:+.2f}$ ($p$ {pv(E['P4'][t + '|F1@tF1']['p'])})" for t in ('class', 'object')), 'weakly' if E is K else 'no')
    for E, lab in ((K, 'KEEL'), (I, 'independent')):
        o = E['norm_single']; s = sum(r['p_holm'] < .05 for r in o); A('P5' if E is K else '', 'fewer one-class runs without normalisation' if E is K else '', lab, f"{c(min(r['d'] for r in o))} to {c(max(r['d'] for r in o))}; Holm $p$ {pv(min(r['p_holm'] for r in o))} to {pv(max(r['p_holm'] for r in o))}", f"{'yes' if s == len(o) else 'same sign'}, {s} of {len(o)} networks significant")
    for E, lab in ((K, 'KEEL'), (I, 'independent')):
        o = E['own']; s = sum(r['p_holm'] < .05 for r in o); A('P6' if E is K else '', 'fewer one-class runs without refitting' if E is K else '', lab, f"{c(min(r['d'] for r in o))} to {c(max(r['d'] for r in o))}; Holm $p$ {pv(min(r['p_holm'] for r in o))} to {pv(max(r['p_holm'] for r in o))}", f"{'yes' if s == len(o) else 'same sign'}, {s} of {len(o)} networks significant")
    for E, lab in ((K, 'KEEL'), (I, 'independent')):
        A('P7' if E is K else '', 'AUC of difficulty and reversed equivalent without normalisation' if E is K else '', lab, f"{c(E['norm_H7']['d'], 4)}, 90\\% CI {ci(E['norm_H7']['ci90'], 4)}", 'yes')
    for E, lab in ((K, 'KEEL'), (I, 'independent')):
        A('P8' if E is K else '', 'AP of difficulty below reversed and equal without normalisation' if E is K else '', lab, '; '.join(f"{c(r['d'])} (Holm $p$ {pv(r['p_holm'])})" for r in E['norm_P8']), 'yes' if E is K else 'same sign, not significant')
    A('P9', 'AP predicted from the theoretical log-odds', r'mixtures, $N=2000$ and $32\,000$, difficulty', f"predicted {c(k7['True|delta|2000']['t_ap'])}, {c(k7['True|delta|32000']['t_ap'])}; observed {c(k7['True|delta|2000']['d_ap'])}, {c(k7['True|delta|32000']['d_ap'])}", 'sign and trend; size overestimated')
    q = X['P10']; A('P10', 'shift of TPR larger early in training', 'KEEL, difficulty $-$ reversed', f"steps 20--100: {c(q['early'])}; 1000--3000: {c(q['late'])}; $p$ {pv(q['p'])}", 'yes'); A('', 'early shift correlates with the plug-in shift', 'KEEL', f"$\\varrho={q['rho']:+.2f}$", 'no')
    write(os.path.join(S, 'outcomes.tex'), [r'\begin{table}[H]', r'\centering', r'\caption{Predictions of the second protocol and their outcomes.}', r'\label{tab:s-outcomes}', r'\scriptsize', r'\setlength{\tabcolsep}{4pt}',
          r'\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{3.9cm}>{\raggedright\arraybackslash}p{3.0cm}>{\raggedright\arraybackslash}p{5.0cm}>{\raggedright\arraybackslash}p{2.9cm}@{}}', r'\toprule', r' & Prediction & Data & Result & Supported \\', r'\midrule'] + rows + [r'\bottomrule', r'\end{tabular}', r'\end{table}'])
    # networks of the control runs
    ms = [f(m) for f in (lambda z: z, fx, nn) for m in (WB, IL, U, D2, RV) if f(m) in K['means']]; cs = ['AUC', 'AP', 'G@05', 'F1@05', 'G@tG', 'F1@tF1', 'single@tG', 'G@own', 'G@rate']
    L = [r'\begin{table}[H]', r'\centering', r'\caption{Networks of the control runs. $^{c}$: constant divisor of the loss; $^{u}$: embedding without normalisation; chosen: G-mean at $t_G$ and F1 at $t_F$; fail: folds (\%) with a single predicted class at $t_G$; own: threshold chosen for each inner model on its own held-out scores; rate: rate-fixed transfer.}', r'\label{tab:s-controls}', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}',
         r'\begin{tabular}{@{}l' + 'r' * 9 + r'@{\hspace{7pt}}' + 'r' * 9 + r'@{}}', r'\toprule', r' & \multicolumn{9}{c}{KEEL} & \multicolumn{9}{c}{Independent tasks} \\ \cmidrule(r){2-10}\cmidrule(l){11-19}',
         ' & ' + ' & '.join([r' & & \multicolumn{2}{c}{0.5} & \multicolumn{3}{c}{chosen} & \multicolumn{2}{c}{G-mean}'] * 2) + r' \\ \cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}\cmidrule(lr){13-14}\cmidrule(lr){15-17}\cmidrule(l){18-19}',
         'Pipeline & ' + ' & '.join(['AUC', 'AP', 'G', 'F1', 'G', 'F1', 'fail', 'own', 'rate'] * 2) + r' \\', r'\midrule']
    for i, m in enumerate(ms):
        if m in (fx(WB), nn(WB)): L.append(r'\addlinespace[2pt]')
        f = lambda E: [(f'{100 * E["means"][m][z]:.1f}' if z == 'single@tG' else f'{E["means"][m][z]:.3f}'.lstrip('0')) for z in cs]
        L.append(' & '.join([tex(m)] + f(K) + f(I)) + r' \\')
    write(os.path.join(S, 'controls.tex'), L + [r'\bottomrule', r'\end{tabular}', r'\end{table}']); print('map, conditions, outcomes written')

# ================================================================== narrow versions for the text width of the article: no leading zeros in the body of a table
import re
def compact(name, sep, D=T):
    f = os.path.join(D, name); out, body = [], False
    for ln in open(f).read().split('\n'):
        if ln.startswith(r'\midrule'): body = True
        elif ln.startswith(r'\bottomrule'): body = False
        elif body: ln = re.sub(r'(?<![\d.\w(])0\.(\d{3})', r'.\1', ln)
        out.append(re.sub(r'\\setlength\{\\tabcolsep\}\{[^}]*\}', lambda _: r'\setlength{\tabcolsep}{%spt}' % sep, ln))
    open(f, 'w').write('\n'.join(out))
compact('tab_main.tex', 4.0); compact('tab_mech.tex', 4.5); compact('tab_thr.tex', 2.6)
if os.path.exists(os.path.join(T, 'tab_cond.tex')): compact('tab_cond.tex', 2.9)
compact('tab_k3.tex', 2.6)

compact('interaction.tex', 2.6, S)
