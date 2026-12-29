"""Main results of the article as a readable text. Usage: python summary.py [FOLDER]      FOLDER: folder with the JSON files (default: results/numbers); writes summary.md next to it."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import paths
FOLDER = sys.argv[1] if len(sys.argv) > 1 else os.path.join(paths.RESULTS, 'numbers'); N = json.load(open(os.path.join(FOLDER, 'final.json'))); _m = os.path.join(FOLDER, 'confirmation.json'); M = json.load(open(_m)) if os.path.exists(_m) else {}
B = [(c, l) for c, l in (('kbs', 'KEEL (56)'), ('kbs_ind', 'Independent (23)'), ('new83', 'New (83)')) if c in N]; out = ['# Main results', '']; add = out.append
RULES = (('A', 'unit length, refitted model, common threshold (rule A)'), ('SG', 'unit length, refitted model, threshold as in scikit-learn'), ('Aq', 'unit length, refitted model, threshold on the cosine scale'), ('EB', 'unit length, vote B if the threshold is outside the bounds'), ('R', 'unit length, vote of three refitted models (rule R)'),
         ('I', 'unit length, single inner models, common threshold (rule I)'), ('B', 'unit length, vote of the inner models, common threshold (rule B)'), ('C', 'unit length, vote of the inner models, own thresholds (rule C)'), ('nA', 'no normalisation, refitted model, common threshold (rule A)'), ('nB', 'no normalisation, vote, common threshold (rule B)'))
if B:
    add('Table 1 of the article: share of runs with a single predicted class (%) and G-mean, means of the four networks with the constant divisor.'); add(''); add('| Model and rule | ' + ' | '.join(f'{l}: one class | G' for _, l in B) + ' |'); add('|---|' + '---:|' * (2 * len(B)))
    for k, t in RULES: add(f'| {t} | ' + ' | '.join(f"{N[c]['T1'][k]['one']:.1f} | {N[c]['T1'][k]['G']:.3f}" for c, _ in B) + ' |')
S = {'kbs': 'scale_kbs', 'kbs_ind': 'scale_ind', 'new83': 'scale83'}
if B and all(S[c] in N for c, _ in B): add('| head with a fixed scale, refitted model, common threshold (rule A) | ' + ' | '.join(f"{N[S[c]]['T1']['A']['one']:.1f} | {N[S[c]]['T1']['A']['G']:.3f}" for c, _ in B) + ' |')
if 'W' in N:
    add(''); add('Table 2 of the article: share of runs with a single predicted class (%) on KEEL by objects and steps of the final model, matched seeds (all three).'); add(''); W = N['W']['all']['one']['means']; add('| objects | steps | ' + ' | '.join(W) + ' |'); add('|---|---|' + '---:|' * len(W))
    for c, o, s in (('si', '2/3', 'inner'), ('ai', 'all', 'inner'), ('sf', '2/3', 'full'), ('af', 'all', 'full')): add(f'| {o} | {s} | ' + ' | '.join(f'{100 * W[m][c]:.1f}' for m in W) + ' |')
if 'new' in M:
    add(''); add('Table 3 of the article: hypotheses on the 83 new tasks (mean difference, number of tasks with a positive / negative difference, exact two-sided p with Holm correction).'); add(''); add('| Hypothesis | Network or weights | difference | + / - | p |'); add('|---|---|---:|---:|---:|'); q = M['new']
    row = lambda h, w, r: add(f"| {h} | {w} | {r['d']:+.4f} | {r['pos']}/{r['neg']} | {r.get('p_holm', r['p']):.2g} |")
    for r in q['C1']['G|B-A']: row('C1: vote B minus rule A, G-mean', r['a'], r)
    for l in ('class', 'object'): row('C2: advantage of copies in F1, with minus without normalisation', l + ' weights', q['RQ3'][l]['inter']['A'])
    row('C3: reduction of C2 by the vote', 'mean of both', q['RQ3']['mean']['B'])
    for r in q['C4']: row('C4: share of one-class runs, with minus without normalisation', r['a'], r)
text = '\n'.join(out) + '\n'; print(text); open(os.path.join(os.path.dirname(os.path.abspath(FOLDER)), 'summary.md'), 'w').write(text)
