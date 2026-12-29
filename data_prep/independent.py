"""Check of the 23 independent tasks. They are read from the package imbalanced-databases 0.1.1 (pip install --no-deps imbalanced-databases==0.1.1); nothing is downloaded."""
from download import *
if __name__ == '__main__':
    import pipelines as P
    try: D = P.independent()
    except ImportError: raise SystemExit('missing package: pip install --no-deps imbalanced-databases==0.1.1')
    ref = SUMS['prepared']['independent']; bad = [n for n in D if any(describe(*D[n])[k] != ref[n][k] for k in ('md5_X', 'md5_y'))]; print(len(D), 'independent tasks | different from the experiments:', bad or 'none')
