"""Image tasks with the photographs of one leaf kept together. Leaf numbers from leaf_grouping/leaf-map.json of the PlantVillage repository; photographs without an unambiguous leaf of their class are left out.
Kept: crops in which at least 10 leaves of the minority class remain in the sample and at least half of the photographs are mapped. Embeddings as in images.npz.
Writes data/leaves.npz. Run after images.py."""
import re, subprocess, numpy as np
from download import *
from collections import Counter
from sklearn.model_selection import train_test_split
PV = os.path.join(RAW, 'PlantVillage'); COMMIT = '7f7ecc7e1eaca78107e3affe7cb5abd9427e139a'; M = json.load(open(get('https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/' + COMMIT + '/leaf_grouping/leaf-map.json', 'leaf-map.json'))); Z = np.load(os.path.join(paths.DATA, 'images.npz')); os.chdir(PV); L = [q for q in subprocess.check_output(['git', '-c', 'core.quotepath=off', 'ls-tree', '-r', '--name-only', COMMIT, 'raw/color'], text=True).splitlines() if q.lower().endswith(('.jpg', '.jpeg', '.png'))]
crop, cls = (lambda q: q.split('/')[2].split('___')[0]), (lambda q: q.split('/')[2]); out = {}
for c in sorted({crop(q) for q in L}):                                 # same files and order as in images.py
    F = [q for q in L if crop(q) == c]; n = Counter(map(cls, F)); k = 'img_' + c.split(',')[0].split('_')[0].lower()
    if k + '__y' not in Z.files: continue
    m = min(n, key=n.get); y = np.array([cls(q) == m for q in F]).astype(int)
    if len(y) > 3000: i = np.sort(train_test_split(np.arange(len(y)), train_size=3000, stratify=y, random_state=0)[0]); F, y = [F[j] for j in i], y[i]
    assert (y == Z[k + '__y']).all(); g = []
    for q in F:
        b = re.sub(r'\.(jpe?g|png)$', '', q.split('___')[-1], flags=re.I).lower().strip(); h = {x for x in M.get(b, []) if x.startswith(cls(q) + ':::')}; g.append(h.pop() if len(h) == 1 else None)
    ok = np.array([x is not None for x in g]); u = {x: j for j, x in enumerate(sorted({x for x in g if x}))}; gi = np.array([u[x] if x else -1 for x in g]); l1 = len(set(gi[ok & (y == 1)])); keep = ok.mean() >= .5 and l1 >= 10
    print(k, 'photographs', len(y), 'mapped', int(ok.sum()), 'leaves', len(u), 'minority photographs', int(y[ok].sum()), 'minority leaves', l1, 'kept' if keep else 'left out')
    if keep: K = k.replace('img_', 'leaf_'); out[K + '__X'], out[K + '__y'], out[K + '__g'] = Z[k + '__X'][ok], y[ok].astype(np.int8), gi[ok].astype(np.int32)
np.savez_compressed(os.path.join(paths.DATA, 'leaves.npz'), **out); check('leaves.npz')
