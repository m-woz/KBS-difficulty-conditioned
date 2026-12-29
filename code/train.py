"""Training of the networks and the classical models. Usage: python train.py BLOCK [BLOCK ...]; python train.py (without a block) prints the list.
Finished jobs are never repeated. Progress: work/progress.log."""
import os, sys
BLOCKS = {  # block: (label in the protocols, store, what, script)
    'keel':         ('K1',      'kbs',               '26 pipelines, 56 KEEL datasets'),
    'independent':  ('K3',      'kbs_ind',           '14 pipelines, 23 independent tasks'),
    'controls':     ('K9',      'kbs2, kbs2_ind',    'constant divisor; no normalisation; LDAM-DRW in double precision'),
    'cross':        ('K11 E2',  'kbs3, kbs3_ind',    'constant divisor without normalisation'),
    'orderings':    ('K11 E1b', 'kbs3, kbs3_ind',    'shuffled and reversed weights, constant divisor'),
    'copies':       ('K11 E3',  'kbs3, kbs3_ind',    'one and eight copies per draw'),
    'heads':        ('K11 E1c', 'kbs3, kbs3_ind',    'LA and focal loss with stored heads'),
    'size':         ('K13 F2',  'kbs5_f2',           'first experiment on objects, steps and seed, two networks'),
    'new':          ('K13 F1',  'kbs5_new',          'eight networks, 87 new tasks as first selected'),
    'scale':        ('K13 F3',  'kbs5, kbs5_ind',    'head with a fixed scale, KEEL and independent tasks'),
    'embeddings':   ('K13 F5',  'kbs5_emb',          'eight networks, frozen text and image embeddings'),
    'corrected':    ('K14 D',   'kbs6_fix',          'eight networks, eight corrected new tasks'),
    'factorial':    ('K14 W',   'kbs6_w',            'objects x steps x seed, four networks, KEEL (needs the block controls)'),
    'scale_new':    ('K14 S',   'kbs6_scale',        'head with a fixed scale, 83 new tasks'),
    'leaves':       ('K14 L',   'kbs6_leaf',         'eight networks, image embeddings with the photographs of a leaf kept together')}
SINGLE = ('keel', 'independent')          # the first two blocks stored scores in single precision (LDAM-DRW is repeated in double precision by 'controls')
if __name__ == '__main__':
    if len(sys.argv) < 2: print('\n'.join(f'{k:13s}{v[0]:9s}{v[2]}' for k, v in BLOCKS.items())); sys.exit()
    todo = sys.argv[1:]; bad = [b for b in todo if b not in BLOCKS]
    if bad: raise SystemExit(f'unknown block {bad}; known: {", ".join(BLOCKS)}')
    if len(todo) > 1:                     # one process per block, because the precision of the scores is fixed when the library is loaded
        import subprocess
        for b in todo: subprocess.run([sys.executable, os.path.abspath(__file__), b], check=True)
        sys.exit()
    b = todo[0]
    if b not in SINGLE: os.environ['SCORES_DOUBLE'] = '1' if b != 'controls' else '0'
    import paths, numpy as np, pipelines as P
    if b == 'controls': P.CTX['pred_dtype'] = np.float64          # stored in double precision, computed in single precision (except LDAM-DRW)
    if b == 'keel': P.run('kbs', P.keel(), P.ALL26)
    elif b == 'independent': P.run('kbs_ind', P.independent(), P.ALL14)
    elif b == 'controls': P.run('kbs2', P.keel(), P.CONTROLS); P.run('kbs2_ind', P.independent(), P.CONTROLS)
    elif b in ('cross', 'orderings', 'copies', 'heads'):
        MS = dict(cross=P.NONORM, orderings=P.ORDERED, copies=P.COPIES, heads=[P.LA_HEADS])[b]; P.run('kbs3', P.keel(), MS + ([P.FOCAL_HEADS] if b == 'heads' else [])); P.run('kbs3_ind', P.independent(), MS)
    elif b == 'size': import size_experiments as Z; Z.first(P.keel())
    elif b == 'factorial': import size_experiments as Z; Z.factorial(P.keel())
    elif b == 'new': P.run('kbs5_new', P.load('new_tasks.npz', 'new:')[0], P.EIGHT)
    elif b == 'scale': P.run('kbs5', P.keel(), P.SCALE); P.run('kbs5_ind', P.independent(), P.SCALE)
    elif b == 'embeddings':
        for f in ('texts.npz', 'images.npz'):
            for k, v in P.load(f, 'emb:')[0].items(): P.run('kbs5_emb', {k: v}, P.EIGHT)
    elif b == 'corrected': D, U = P.load('corrected_tasks.npz', 'fix:'); P.run('kbs6_fix', D, P.EIGHT, U)
    elif b == 'scale_new': D, U = P.new83(); P.run('kbs6_scale', D, P.SCALE, U)
    elif b == 'leaves':
        D, U = P.load('leaves.npz', 'leaf:', 'leaf_')
        for k in D: P.run('kbs6_leaf', {k: D[k]}, P.EIGHT, U)
