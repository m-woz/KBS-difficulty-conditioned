"""Folders of the data preparation and downloads with a check of the MD5 sum. Files whose sum is listed in checksums.json but does not agree are reported: the source has changed since the experiments."""
import os, sys, json, hashlib, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'code'))
import paths
RAW = os.path.join(paths.DATA, 'raw'); os.makedirs(RAW, exist_ok=True)
SUMS = json.load(open(os.path.join(HERE, 'checksums.json'))) if os.path.exists(os.path.join(HERE, 'checksums.json')) else dict(raw={}, prepared={})


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def get(url, name):
    """Downloads url to data/raw/name unless the file exists, and returns the path."""
    path = os.path.join(RAW, name)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try: urllib.request.urlretrieve(url, path + '.part')
        except Exception as e: raise SystemExit(f'download failed: {url}\n  {e}\nDownload the file by hand and save it as {path}')
        os.replace(path + '.part', path)
    s = SUMS['raw'].get(name)
    if s and md5(path) != s: print(f'WARNING: {name} differs from the file used in the experiments (MD5 {md5(path)}, expected {s})')
    return path


def describe(X, y):
    import numpy as np
    X, y = np.asarray(X), np.asarray(y).astype(np.int8); v = X[np.isfinite(X)].astype(float)
    return dict(N=int(len(y)), N1=int(y.sum()), d=int(X.shape[1]), md5_y=hashlib.md5(y.tobytes()).hexdigest(), md5_X=hashlib.md5(np.ascontiguousarray(X, dtype=np.float64).tobytes()).hexdigest(), mean=float(v.mean()), rms=float((v ** 2).mean() ** .5))


def check(file):
    """Compares a prepared file with the one used in the experiments."""
    import numpy as np
    z = np.load(os.path.join(paths.DATA, file)); ref = SUMS['prepared'].get(file, {}); n = dict(identical=0, rounding=0, different=[]); have = [f[:-3] for f in z.files if f.endswith('__y')]
    for t in have:
        a, b = describe(z[t + '__X'], z[t + '__y']), ref.get(t)
        if b is None: n['different'].append(t); continue
        if a['md5_X'] == b['md5_X'] and a['md5_y'] == b['md5_y']: n['identical'] += 1
        elif a['md5_y'] == b['md5_y'] and a['d'] == b['d'] and abs(a['mean'] - b['mean']) < 1e-4 * b['rms'] and abs(a['rms'] - b['rms']) < 1e-4 * b['rms']: n['rounding'] += 1
        else: n['different'].append(t)
    miss = [t for t in ref if t not in have]; print(f"{file}: {len(have)} tasks, identical to the experiments: {n['identical']}, equal up to rounding: {n['rounding']}, different: {n['different'] or 'none'}" + (f', missing: {miss}' if miss else '')); return not n['different'] and not miss
