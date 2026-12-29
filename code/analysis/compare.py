"""Compares the statistics of a new computation with those of the article. Usage: python compare.py [FOLDER]      FOLDER: folder with the JSON files (default: results/numbers)
Prints for every file the number of compared values, how many are equal, the largest difference, and the main results side by side."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import paths


def walk(a, b, p, r):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in b: walk(a[k], b[k], f'{p}/{k}', r)
            else: r['missing'].append(f'{p}/{k}')
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)): walk(x, y, f'{p}/{i}', r)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if a == b or (a != a and b != b): r['equal'] += 1; return
        d = abs(a - b)
        if d <= 1e-9 * max(1, abs(a)): r['equal'] += 1
        else: r['diff'].append((d, p, a, b))
    elif a == b: r['equal'] += 1
    else: r['diff'].append((float('nan'), p, a, b))


def compare(folder, ref=os.path.join(paths.PUBLISHED, 'numbers'), show=3):
    ok = True
    for f in sorted(os.listdir(ref)):
        g = os.path.join(folder, f)
        if not os.path.exists(g): print(f'{f:28s} not computed'); continue
        r = dict(equal=0, diff=[], missing=[]); walk(json.load(open(os.path.join(ref, f))), json.load(open(g)), '', r); n = r['equal'] + len(r['diff']); ok &= not r['diff'] and not r['missing']
        print(f"{f:28s} {n:6d} values compared, {r['equal']} equal, {len(r['diff'])} different, {len(r['missing'])} missing")
        for d, p, a, b in sorted(r['diff'], key=lambda q: -q[0] if q[0] == q[0] else 0)[:show]: print(f'      {p}: article {a}, new {b}')
    return ok


if __name__ == '__main__':
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(paths.RESULTS, 'numbers'); ok = compare(folder); print('All values agree with the article.' if ok else 'There are differences, see above.')
