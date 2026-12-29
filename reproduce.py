#!/usr/bin/env python3
"""One entry point for all experiments of the article.

  python reproduce.py list                     blocks of experiments, where they are used in the article, computing time
  python reproduce.py published                statistics, tables and figures from the published results of every run (minutes, no training, no data needed)
  python reproduce.py test                     checks the installation: unit tests and, if the KEEL data are present, some runs of the article trained again
  python reproduce.py replicate                600 runs of the article trained again on any computer, means compared (10-30 minutes, KEEL data)
  python reproduce.py smoke                    the whole chain on one small synthetic dataset (a few minutes, no data needed)
  python reproduce.py data [PART ...]          downloads and prepares the data; parts: keel independent new texts images (default: all)
  python reproduce.py data keel FOLDER         the same with KEEL files that were downloaded by hand
  python reproduce.py train BLOCK [BLOCK ...]  trains one or more blocks; 'all' = everything; an interrupted run is continued by the same command
  python reproduce.py evaluate                 tables with one row per run from the stored scores (blocks that are not finished are skipped)
  python reproduce.py analyse                  statistics, tables and figures from results/per_run
  python reproduce.py verify                   independent recomputation of a part of results/per_run from the stored scores
  python reproduce.py compare                  compares results/numbers with the numbers of the article"""
import os, sys, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(HERE, 'code'); sys.path.insert(0, CODE)
import paths
# block: (label in the protocols, command, stores with the expected number of finished jobs, hours on 4 cores, article, supplement)
BLOCKS = {
    'mixtures':     ('K7',      'mixtures.py', {}, .1, 'Section 5.2', 'S12'),
    'convergence':  ('K7b',     'mixtures_convergence.py', {}, 9.3, 'Section 5.2, Figure 3', 'S12, S13'),
    'logits':       ('K11 E4',  'mixtures_logits.py', {}, 2.4, 'Section 5.2', 'S12'),
    'keel':         ('K1',      'train.py keel', {'kbs': 43680}, 9.5, 'Sections 5.2, 5.3', 'S3, S6-S11'),
    'independent':  ('K3',      'train.py independent', {'kbs_ind': 9660}, 4.8, 'Sections 5.2, 5.3', 'S6-S11'),
    'controls':     ('K9',      'train.py controls', {'kbs2': 16800, 'kbs2_ind': 6900}, 17, 'Sections 5.1-5.3, Tables 1, 2, Figure 2', 'S8, S10, S15'),
    'trajectories': ('K10',     'trajectories.py', {}, 13.6, 'Section 5.2', 'S12'),
    'cross':        ('K11 E2',  'train.py cross', {'kbs3': 6720, 'kbs3_ind': 2760}, 7.2, 'Sections 5.1-5.3, Table 1, Figure 2', 'S8, S10, S15'),
    'orderings':    ('K11 E1b', 'train.py orderings', {'kbs3': 5040, 'kbs3_ind': 2070}, 7.1, 'Section 5.1', 'S10'),
    'copies':       ('K11 E3',  'train.py copies', {'kbs3': 6720, 'kbs3_ind': 2760}, 9.5, 'Section 5.3', 'S13'),
    'variance':     ('K11 E3',  'gradient_variance.py', {}, 2.3, 'Section 5.3', 'S13'),
    'heads':        ('K11 E1c', 'train.py heads', {'kbs3': 3360, 'kbs3_ind': 690}, 1.0, 'Section 5.1', 'S10'),
    'size':         ('K13 F2',  'train.py size', {'kbs5_f2': 1120}, 2.9, 'Section 5.1', 'S14'),
    'new':          ('K13 F1',  'train.py new', {'kbs5_new': 20880}, 9.6, 'Sections 5.1, 5.4, Tables 1, 3, Figure 2', 'S14, S15'),
    'scale':        ('K13 F3',  'train.py scale', {'kbs5': 6720, 'kbs5_ind': 2760}, 3.5, 'Section 5.1, Table 1', 'S14, S15'),
    'embeddings':   ('K13 F5',  'train.py embeddings', {'kbs5_emb': 3360}, 3.1, 'Section 5.4, Table 3', 'S14'),
    'corrected':    ('K14 D',   'train.py corrected', {'kbs6_fix': 1920}, .9, 'Sections 5.1, 5.4, Tables 1, 3, Figure 2', 'S15'),
    'factorial':    ('K14 W',   'train.py factorial', {'kbs6_w': 2240}, 1.1, 'Section 5.1, Table 2', 'S15'),
    'scale_new':    ('K14 S',   'train.py scale_new', {'kbs6_scale': 9960}, 3.9, 'Section 5.1, Table 1', 'S15'),
    'leaves':       ('K14 L',   'train.py leaves', {'kbs6_leaf': 960}, 1.2, 'Section 5.4, Table 3', 'S15')}
TOTAL = dict(kbs=43680, kbs_ind=9660, kbs2=16800, kbs2_ind=6900, kbs3=21840, kbs3_ind=8280, kbs5_f2=1120, kbs5_new=20880, kbs5=6720, kbs5_ind=2760, kbs5_emb=3360, kbs6_fix=1920, kbs6_w=2240, kbs6_scale=9960, kbs6_leaf=960)
BENCH, IND = ('kbs', 'kbs2', 'kbs3'), ('kbs_ind', 'kbs2_ind', 'kbs3_ind')
EVALUATE = [  # script, arguments, stores that must be finished
    ('runs_metrics.py', 'keel', ('kbs', 'kbs2')), ('runs_metrics.py', 'independent', ('kbs_ind', 'kbs2_ind')), ('runs_metrics.py', 'keel third', ('kbs3',)), ('runs_metrics.py', 'independent third', ('kbs3_ind',)),
    ('runs_ranking.py', 'keel', ('kbs', 'kbs2')), ('runs_ranking.py', 'independent', ('kbs_ind', 'kbs2_ind')), ('runs_thresholds.py', 'keel', BENCH), ('runs_thresholds.py', 'independent', IND), ('runs_votes.py', 'keel', BENCH), ('runs_votes.py', 'independent', IND),
    ('runs_rules.py', 'keel', BENCH), ('runs_rules.py', 'independent', IND), ('runs_rules.py', 'new', ('kbs5_new', 'kbs6_fix')), ('runs_rules.py', 'new_first87', ('kbs5_new',)), ('runs_rules.py', 'keel_scale', ('kbs5',)), ('runs_rules.py', 'independent_scale', ('kbs5_ind',)),
    ('runs_rules.py', 'new_scale', ('kbs6_scale',)), ('runs_rules.py', 'embeddings', ('kbs5_emb',)), ('runs_rules.py', 'leaves', ('kbs6_leaf',)), ('runs_size.py', '', ('kbs5_f2',)), ('runs_factorial.py', '', ('kbs2', 'kbs6_w')), ('runs_mixtures.py', '', ())]
ANALYSE = ['stats_benchmarks.py', 'stats_mechanisms.py', 'stats_votes.py', 'stats_confirmation.py', 'stats_confirmation.py first', 'stats_final.py', 'tables_mixtures.py', 'tables_benchmarks.py', 'tables_mechanisms.py', 'tables_votes.py', 'tables_confirmation.py', 'tables_final.py', 'figures.py', 'summary.py']


def script(folder, line, env=None, quiet=False):
    """Runs one script; returns True if it finished without an error."""
    line = line.split() if isinstance(line, str) else line; print('>>> ' + ' '.join(line), flush=True); r = subprocess.run([sys.executable, *line], cwd=folder, env={**os.environ, **(env or {})}, **(dict(capture_output=True, text=True) if quiet else {}))
    if quiet and r.returncode: print('    failed: ' + (r.stderr.strip().split('\n') or ['?'])[-1], flush=True)
    return r.returncode == 0


def jobs(store):
    """Number of finished jobs of a store."""
    import glob
    if store in ('kbs5_f2', 'kbs6_w'): return len([f for f in glob.glob(os.path.join(paths.STORE, 'preds', store, '*', '*.npz')) if not f.endswith('.tmp.npz')])
    return len(glob.glob(os.path.join(paths.STORE, 'results', store, '*', '*', '*.json')))


def analyse(env=None):
    A = os.path.join(CODE, 'analysis'); bad = [l for l in ANALYSE if not script(A, l, env, quiet=True)]
    print('finished' + (f'; {len(bad)} scripts failed: {", ".join(bad)} (they need tables of blocks that are not finished)' if bad else ' without errors') + ', results in ' + (env or {}).get('TT_OUT', paths.RESULTS)); return not bad


def main(cmd, args):
    if cmd == 'list':
        print(f"{'block':13s}{'protocol':10s}{'hours':>6s}  {'article':46s}{'supplement':14s}command")
        for k, (l, c, st, h, a, s) in BLOCKS.items(): print(f'{k:13s}{l:10s}{h:6.1f}  {a:46s}{s:14s}python code/{c}')
        print(f'\nhours: wall-clock time of the original runs on 4 cores, {sum(v[3] for v in BLOCKS.values()):.0f} in total. Order: as listed; "factorial" needs "controls", "corrected" and "new" are analysed together.'); return True
    if cmd == 'published':
        out = os.path.join(paths.RESULTS, 'from_published'); ok = analyse(dict(TT_RUNS=os.path.join(paths.PUBLISHED, 'per_run'), TT_OUT=out)); return script(os.path.join(CODE, 'analysis'), ['compare.py', os.path.join(out, 'numbers')]) and ok
    if cmd in ('test', 'smoke', 'replicate'): return script(os.path.join(HERE, 'tests'), dict(test='test_installation.py', smoke='smoke.py', replicate='replicate_subset.py')[cmd])
    if cmd == 'data':
        P = os.path.join(HERE, 'data_prep')
        if args[:1] == ['keel'] and len(args) == 2: return subprocess.run([sys.executable, 'keel.py', os.path.abspath(args[1])], cwd=P).returncode == 0
        steps = dict(keel=['keel.py'], independent=['independent.py'], new=['new_tasks.py', 'corrected_tasks.py'], texts=['texts.py'], images=['images.py', 'leaves.py'])
        bad = [q for a in (args or steps) for q in steps[a] if not script(P, q)]; print('finished' if not bad else 'failed: ' + ', '.join(bad)); return not bad
    if cmd == 'train':
        if not args or [a for a in args if a not in BLOCKS and a != 'all']: raise SystemExit('blocks: all ' + ' '.join(BLOCKS))
        for b in (BLOCKS if 'all' in args else args):
            for l in ([BLOCKS[b][1] + ' bench', BLOCKS[b][1] + ' mix'] if b == 'variance' else [BLOCKS[b][1]]):
                if not script(CODE, l): raise SystemExit(f'block {b} stopped with an error; the same command continues it')
        return True
    if cmd == 'evaluate':
        n = {s: jobs(s) for s in TOTAL}; ok = True
        for s, a, need in EVALUATE:
            miss = [f'{q} ({n[q]} of {TOTAL[q]} jobs)' for q in need if n[q] < TOTAL[q]]
            if s == 'runs_mixtures.py': k = len([f for f in os.listdir(paths.parts('mixtures_logits')) if f.endswith('.npz') and '.tmp' not in f]); miss = [] if k >= 160 else [f'logits ({k} of 160 files)']
            if miss: print(f'--- {s} {a}: skipped, not finished: ' + ', '.join(miss)); continue
            ok &= script(os.path.join(CODE, 'analysis'), f'{s} {a}')
        return ok
    if cmd == 'analyse': return analyse()
    if cmd in ('verify', 'compare'): return script(os.path.join(CODE, 'analysis'), [cmd + '.py'] + [os.path.abspath(a) if os.path.isdir(a) else a for a in args])
    raise SystemExit(__doc__)


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help', 'help'): print(__doc__); sys.exit()
    sys.exit(0 if main(sys.argv[1], sys.argv[2:]) else 1)
