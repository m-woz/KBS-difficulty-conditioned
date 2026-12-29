"""Definitions shared by the scripts that write the tables (LaTeX). Folders: results/tables/article and results/tables/supplement."""
import os, sys, json, math, re
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import paths
P = os.path.join(paths.RESULTS, 'tables'); T, S = os.path.join(P, 'article'), os.path.join(P, 'supplement'); os.makedirs(T, exist_ok=True); os.makedirs(S, exist_ok=True)
numbers = lambda name: json.load(open(os.path.join(paths.RESULTS, 'numbers', name + '.json')))
D2, U, SH, RV, KN, WB, IL = 'iw-BCE(delta)', 'iw-BCE(uniform)', 'iw-BCE(shuffled delta)', 'iw-BCE(reversed delta)', 'iw-BCE(kNN)', 'wBCE', 'iw-loss(delta)'
MN = {'AUC': 'AUC', 'AP': 'AP', 'G@05': 'G(0.5)', 'F1@05': 'F1(0.5)', 'G@tG': r'G($t_G$)', 'F1@tG': r'F1($t_G$)', 'F1@tF1': r'F1($t_F$)', 'F05@tF05': r'$F_{1/2}$', 'F2@tF2': '$F_2$', 'single': 'single'}


def base_tex(m, short=False):
    m = m.replace(' [fixed]', '$^{c}$').replace(' [no norm]', '$^{u}$').replace('delta', r'$\dt$').replace('->', r'$\to$').replace('(class weights)', '(cw)')
    return m
def num(x, nd=4, sign=True):
    s = f'{x:+.{nd}f}' if sign else f'{x:.{nd}f}'; z = '0.' + '0' * nd
    return '$' + s.replace('-' + z, z).replace('+' + z, z) + '$'
def pv(p):
    if p is None or (isinstance(p, float) and math.isnan(p)): return '--'
    return r'$<$.001' if p < .001 else (r'$>$.99' if p > .99 else f'{p:.3f}'.lstrip('0'))
def ci(c, nd=3): return '[' + num(c[0], nd) + ', ' + num(c[1], nd) + ']'
def get(E, fam, a, b, m):
    for r in E['comp'].get(fam, []):
        if (r['a'], r['b'], r['m']) == (a, b, m): return r
def grp(m): return 'A' if m in ('AUC', 'AP', 'G@05', 'F1@05') else ('C' if m == 'F1@tG' else 'B')
def write(path, L): open(path, 'w').write('\n'.join(L) + '\n')

ORDER = ['plain', WB, IL, U, D2, SH, RV, KN, 'Gauss(delta)', 'MVGen-adv', 'SMOTE->net', 'RB-CCR->net', 'Focal', 'LA', 'LDAM-DRW', 'CB',
         'RF', 'RF (class weights)', 'iw-RF(delta)', 'SMOTE->RF', 'RB-CCR->RF', 'SVM', 'SMOTE->SVM', 'RB-CCR->SVM', 'LightGBM', 'LightGBM (class weights)']
BRK = {'Gauss(delta)', 'SMOTE->net', 'Focal', 'RF', 'SVM', 'LightGBM'}


def tex(m):
    for a, b in ((' [fixed, no norm]', '$^{c,u}$'), (' [fixed, m=1]', '$^{c}$, $m=1$'), (' [fixed, m=8]', '$^{c}$, $m=8$'), (' [heads]', '')): m = m.replace(a, b)
    return base_tex(m)
fx = lambda m: m + ' [fixed]'; nn = lambda m: m + ' [no norm]'; fn = lambda m: m + ' [fixed, no norm]'; RG = 'iw-BCE(reversed delta, gate)'
n3 = lambda x: num(x, 3); u3 = lambda x: f'{x:.3f}'; pc = lambda x: f'{100 * x:.1f}'
Z0 = lambda r: ' & '.join(c if re.search(r'u\\le|<u|u>', c) else re.sub(r'(?<![\d.])0\.(\d{2,})', r'.\1', c) for c in r.split(' & '))          # .648 instead of 0.648 in the body of a table
def table(path, cap, lab, cols, head, rows, pos='H', size=r'\scriptsize', sep='4pt'):
    rows = [Z0(r) for r in rows]
    write(path, [r'\begin{table}[%s]' % pos, r'\centering', r'\caption{' + cap + '}', r'\label{' + lab + '}', size, r'\setlength{\tabcolsep}{' + sep + '}', r'\begin{tabular}{@{}' + cols + '@{}}', r'\toprule'] + head + [r'\midrule'] + rows + [r'\bottomrule', r'\end{tabular}', r'\end{table}'])
L_ = lambda *c: ' & '.join(c) + r' \\'; GAP = r'\addlinespace[2pt]'

