"""The 56 KEEL datasets and the reference code of RB-CCR (used by three pipelines). Usage: python keel.py [FOLDER]
FOLDER: folder with the .dat or .zip files if they have been downloaded by hand (https://sci2s.ugr.es/keel/imbalanced.php). The addresses of the files are those of urls.txt in the repository of RB-CCR."""
import glob, shutil, subprocess, zipfile
from download import *


def repository():
    if not os.path.exists(os.path.join(paths.RBCCR, 'algorithm.py')):
        subprocess.run(['git', 'clone', '-q', 'https://github.com/michalkoziarski/RB-CCR', paths.RBCCR], check=True); subprocess.run(['git', '-C', paths.RBCCR, 'checkout', '-q', '198b79df02c4df1ce37ce0e2cad070a7c582990c'], check=True)
    for f, s in SUMS['rbccr'].items():
        if md5(os.path.join(paths.RBCCR, f)) != s: print('WARNING: RB-CCR/' + f, 'differs from the version used in the experiments')


if __name__ == '__main__':
    repository(); os.makedirs(paths.KEEL, exist_ok=True); names = paths.keel_names(); url = {u.strip().split('/')[-1][:-4]: u.strip().replace('http://', 'https://') for u in open(os.path.join(paths.RBCCR, 'urls.txt')) if u.strip()}
    for n in names:
        out = os.path.join(paths.KEEL, n + '.dat')
        if not os.path.exists(out) and len(sys.argv) > 1:
            q = glob.glob(os.path.join(sys.argv[1], '**', glob.escape(n) + '.dat'), recursive=True) or glob.glob(os.path.join(sys.argv[1], '**', glob.escape(n) + '.zip'), recursive=True)
            if not q: raise SystemExit(f'{n}.dat or {n}.zip not found in {sys.argv[1]}')
            if q[0].endswith('.dat'): shutil.copy(q[0], out)
            else: zipfile.ZipFile(q[0]).extract(n + '.dat', paths.KEEL)
        if not os.path.exists(out): zipfile.ZipFile(get(url[n], 'keel/' + n + '.zip')).extract(n + '.dat', paths.KEEL)
    import pipelines as P
    D = P.keel(); bad = [n for n in D if describe(*D[n])['md5_X'] != SUMS['prepared']['keel'][n]['md5_X'] or describe(*D[n])['md5_y'] != SUMS['prepared']['keel'][n]['md5_y']]
    print(len(D), 'KEEL datasets in', paths.KEEL, '| different from the experiments:', bad or 'none')
