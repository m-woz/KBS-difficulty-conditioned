"""Images: tasks from PlantVillage (raw/color), one per crop: the rarest class of the crop against its other classes, kept if the imbalance ratio is at least 1.5 (rule on class counts only).
At most 3000 images per crop (stratified, seed 0). Features: output of the global average pooling of ResNet-50 v2 trained on ImageNet (ONNX model zoo, resnet50-v2-7), frozen; shorter side 256, centre crop 224.
Writes data/images.npz. Downloads about 0.4 GB of photographs and the network (0.1 GB)."""
import subprocess, urllib.parse, numpy as np, cv2, onnx, onnxruntime as ort
from download import *
from collections import Counter
from sklearn.model_selection import train_test_split
from concurrent.futures import ThreadPoolExecutor
PV = os.path.join(RAW, 'PlantVillage'); COMMIT = '7f7ecc7e1eaca78107e3affe7cb5abd9427e139a'
if not os.path.exists(os.path.join(PV, '.git')): subprocess.run(['git', 'clone', '-q', '--filter=blob:none', '--no-checkout', 'https://github.com/spMohanty/PlantVillage-Dataset', PV], check=True)
os.chdir(PV); L = [q for q in subprocess.check_output(['git', '-c', 'core.quotepath=off', 'ls-tree', '-r', '--name-only', COMMIT, 'raw/color'], text=True).splitlines() if q.lower().endswith(('.jpg', '.jpeg', '.png'))]
crop = lambda q: q.split('/')[2].split('___')[0]; cls = lambda q: q.split('/')[2]; T = {}
for c in sorted({crop(q) for q in L}):
    F = [q for q in L if crop(q) == c]; n = Counter(map(cls, F))
    if len(n) < 2: continue
    m = min(n, key=n.get); y = np.array([cls(q) == m for q in F]).astype(int); ir = (len(y) - y.sum()) / y.sum(); print(f'{c}: {len(y)} images, rarest {m} {y.sum()}, IR {ir:.2f}', '' if ir >= 1.5 else '-> excluded')
    if ir < 1.5: continue
    if len(y) > 3000: i = np.sort(train_test_split(np.arange(len(y)), train_size=3000, stratify=y, random_state=0)[0]); F, y = [F[j] for j in i], y[i]
    T[c.split(',')[0].split('_')[0].lower()] = (F, y)
files = sorted({q for F, _ in T.values() for q in F}); print(len(files), 'images')


def fetch(q):
    if os.path.exists(q) and os.path.getsize(q): return
    os.makedirs(os.path.dirname(q), exist_ok=True); u = 'https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/' + COMMIT + '/' + urllib.parse.quote(q)
    for k in range(5):
        try: b = urllib.request.urlopen(u, timeout=60).read(); break
        except Exception:
            if k == 4: raise
    open(q, 'wb').write(b)
with ThreadPoolExecutor(24) as ex: list(ex.map(fetch, files))
P = os.path.join(RAW, 'resnet50_features.onnx')
if not os.path.exists(P):
    g = onnx.load(get('https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/resnet/model/resnet50-v2-7.onnx', 'resnet50-v2-7.onnx')); gap = [n for n in g.graph.node if n.op_type == 'GlobalAveragePool'][0].output[0]; del g.graph.output[:]; g.graph.output.append(onnx.helper.make_tensor_value_info(gap, onnx.TensorProto.FLOAT, None)); onnx.save(g, P)
S = ort.InferenceSession(P, providers=['CPUExecutionProvider']); inp = S.get_inputs()[0].name; mu, sd = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)


def load(q):
    a = cv2.imdecode(np.fromfile(q, np.uint8), cv2.IMREAD_COLOR); h, w = a.shape[:2]; r = 256 / min(h, w); a = cv2.resize(a, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR); h, w = a.shape[:2]; a = a[(h - 224) // 2:(h + 224) // 2, (w - 224) // 2:(w + 224) // 2, ::-1]
    return ((a.astype(np.float32) / 255 - mu) / sd).transpose(2, 0, 1)


out = {}
with ThreadPoolExecutor(2) as ex:
    for c, (F, y) in T.items():
        Z = []
        for s in range(0, len(F), 32): Z.append(S.run(None, {inp: np.stack(list(ex.map(load, F[s:s + 32])))})[0].reshape(-1, 2048))
        out[f'img_{c}__X'], out[f'img_{c}__y'] = np.concatenate(Z).astype(np.float32), y.astype(np.int8); print(c, out[f'img_{c}__X'].shape, y.sum(), flush=True); np.savez_compressed(os.path.join(paths.DATA, 'images.npz'), **out)
check('images.npz')
