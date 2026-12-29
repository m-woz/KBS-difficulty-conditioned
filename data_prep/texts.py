"""Texts: seven tasks from Reuters-21578 (ApteMod, NLTK). Categories with 60 to 600 documents, by decreasing size, every second one; a category is skipped if more than 20% of its documents belong to a chosen one; seven categories.
Tasks are disjoint: a document of two chosen categories is used for the smaller one only, the documents without a chosen category are divided at random (seed 0) into seven equal parts of negatives.
Features: mean of the word2vec vectors (Google News, the pruned sample of NLTK, 300 dimensions) of the words of the document, frozen; documents without a known word are dropped.
Writes data/texts.npz."""
import zipfile, re, numpy as np
from download import *
from collections import Counter
N = 'https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/'; z = zipfile.ZipFile(get(N + 'corpora/reuters.zip', 'reuters.zip')); cats = {l.split()[0]: l.split()[1:] for l in z.read('reuters/cats.txt').decode('latin-1').splitlines() if l.strip()}
n = Counter(c for v in cats.values() for c in v); C = sorted([c for c in n if 60 <= n[c] <= 600], key=lambda c: (-n[c], c)); docs = {c: {d for d, v in cats.items() if c in v} for c in C}; S, i = [], 0; print([(c, n[c]) for c in C])
while len(S) < 7 and i < len(C):
    c = C[i]
    if any(len(docs[c] & docs[s]) > .2 * n[c] for s in S): i += 1; continue
    S.append(c); i += 2
print('chosen', [(c, n[c]) for c in S])
w = zipfile.ZipFile(get(N + 'models/word2vec_sample.zip', 'word2vec_sample.zip')); name = [q for q in w.namelist() if q.endswith('.txt')][0]; V = {}
for l in w.read(name).decode('utf-8', 'ignore').splitlines():
    p = l.split(' ')
    if len(p) >= 301: V[p[0]] = np.array(p[1:301], np.float32)
print(len(V), 'vectors'); low = {}
for k in V: low.setdefault(k.lower(), k)
def emb(d):
    t = re.findall(r'[a-z]+', z.read('reuters/' + d).decode('latin-1').lower()); u = [V[q] if q in V else V[low[q]] for q in t if q in V or q in low]; return np.mean(u, 0) if u else None
Z = {d: emb(d) for d in sorted(cats)}; bad = [d for d in Z if Z[d] is None]; print(len(Z), 'documents,', len(bad), 'without a known word'); used, out = set(), {}; pos = {}
for c in sorted(S, key=lambda c: n[c]): pos[c] = sorted(d for d in docs[c] if d not in used and Z[d] is not None); used |= docs[c]
neg = np.array(sorted(d for d in cats if d not in used and Z[d] is not None)); np.random.default_rng(0).shuffle(neg)
for c, part in zip(S, np.array_split(neg, len(S))): D = pos[c] + list(part); y = np.r_[np.ones(len(pos[c])), np.zeros(len(part))].astype(np.int8); out[f'txt_{c}__X'], out[f'txt_{c}__y'] = np.stack([Z[d] for d in D]), y; print(c, len(y), y.sum(), round((len(y) - y.sum()) / y.sum(), 2))
np.savez_compressed(os.path.join(paths.DATA, 'texts.npz'), **out); check('texts.npz')
