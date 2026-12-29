"""Threshold of scikit-learn's TunedThresholdClassifierCV (1.5 and later) from stored held-out scores: 100 equidistant thresholds between the smallest and the largest score of each inner fold, objective interpolated on 100 thresholds over the
whole range and averaged over the folds, first maximum. None if the scores of a fold are constant (the class then raises an error)."""
import numpy as np


def objective(y, s, th, crit):
    pos, neg = np.sort(s[y == 1]), np.sort(s[y == 0]); tpr = 1 - np.searchsorted(pos, th, side='left') / len(pos); tnr = np.searchsorted(neg, th, side='left') / len(neg); return np.sqrt(tpr * tnr) if crit == 'G' else (tpr + tnr) / 2


def tuned_threshold(y, oof, fid, crit, n=100):
    T, O = [], []
    for k in range(fid.max() + 1):
        s, v = oof[fid == k], y[fid == k]; th = np.linspace(s.min(), s.max(), n)
        if np.isclose(th[0], th[-1]): return None
        T.append(th); O.append(objective(v, s, th, crit))
    g = np.linspace(min(t.min() for t in T), max(t.max() for t in T), n); return float(g[np.mean([np.interp(g, t, o) for t, o in zip(T, O)], axis=0).argmax()])


if __name__ == '__main__':          # comparison with the class itself
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.model_selection import TunedThresholdClassifierCV
    from sklearn.metrics import make_scorer, confusion_matrix
    class Stored(ClassifierMixin, BaseEstimator):
        def fit(self, X, y): self.classes_ = np.array([0, 1]); return self
        def predict_proba(self, X): return np.column_stack([1 - X[:, 0], X[:, 0]])
        def predict(self, X): return (X[:, 0] >= .5).astype(int)
    def gm(y, p): tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel(); return np.sqrt(tp / (tp + fn) * tn / (tn + fp))
    rng = np.random.default_rng(0); d = 0
    for r in range(40):
        N = int(rng.integers(40, 400)); y = (rng.random(N) < .2).astype(int); y[:6] = 1; s = 1 / (1 + np.exp(-rng.normal(2.5 * y - 1, 1))); s = np.where(rng.random(N) < .5, .12 + .001 * s, s); fid = rng.integers(0, 3, N); fid[:6] = [0, 1, 2, 0, 1, 2]
        sp = [(np.where(fid != k)[0], np.where(fid == k)[0]) for k in range(3)]
        for c, sc in (('G', make_scorer(gm)), ('BA', 'balanced_accuracy')): m = TunedThresholdClassifierCV(Stored(), scoring=sc, cv=sp).fit(s[:, None], y); d = max(d, abs(m.best_threshold_ - tuned_threshold(y, s, fid, c)))
    print('largest difference to scikit-learn', d)
