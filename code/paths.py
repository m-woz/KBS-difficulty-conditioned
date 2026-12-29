"""All folders in one place (import paths also makes the modules of code/ and code/analysis/ importable). Set the environment variables to move large files to another disk.

TT_DATA   downloaded and prepared data            (default: <repository>/data)
TT_WORK   scores of every run, caches, parts      (default: <repository>/work, about 7 GB for all experiments)
TT_RUNS   tables with one row per run             (default: <repository>/results/per_run)
TT_OUT    statistics, LaTeX tables, figures       (default: <repository>/results)
TT_JOBS   number of parallel processes            (default: 4)"""
import os, sys
CODE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(CODE)
_p = lambda name, *d: os.path.abspath(os.environ.get(name) or os.path.join(REPO, *d))
DATA, WORK, RUNS, RESULTS = _p('TT_DATA', 'data'), _p('TT_WORK', 'work'), _p('TT_RUNS', 'results', 'per_run'), _p('TT_OUT', 'results')
PUBLISHED = os.path.join(REPO, 'published')       # the results of the article: per_run, numbers, tables, figures
STORE = os.path.join(WORK, 'store')              # results/<block>/<dataset>/<fold>/*.json, preds/... *.npz, cache/...
PARTS = os.path.join(WORK, 'parts')              # finished parts of the longer analyses
KEEL, RBCCR = os.path.join(DATA, 'keel'), os.path.join(DATA, 'RB-CCR')
JOBS = int(os.environ.get('TT_JOBS', 4))
_c = [CODE, os.path.join(CODE, 'analysis')]; os.environ['PYTHONPATH'] = os.pathsep.join(_c + [q for q in os.environ.get('PYTHONPATH', '').split(os.pathsep) if q and q not in _c])      # for the worker processes
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path[:0] = [q for q in _c if q not in sys.path]


def out(*parts):
    """Folder below TT_RUNS, created if necessary."""
    d = os.path.join(RUNS, *parts); os.makedirs(d, exist_ok=True); return d


def table(group, name):
    """Path of a table with one row per run, e.g. table('keel', 'rules') -> results/per_run/keel/rules.csv.gz."""
    f = os.path.join(RUNS, group, name); return f + '.csv.gz' if not os.path.splitext(name)[1] else f


def save(D, group, name):
    out(group); f = table(group, name); D.to_csv(f, index=False); print('written:', os.path.relpath(f, REPO), len(D), 'rows', flush=True)


GROUP = {'kbs': 'keel', 'kbs_ind': 'independent'}             # names of the two benchmarks in the stores and statistics -> folders


def parts(name):
    d = os.path.join(PARTS, name); os.makedirs(d, exist_ok=True); return d


def keel_names():
    return [l.strip() for l in open(os.path.join(REPO, 'data_prep', 'keel_names.txt')) if l.strip()]
