"""Evaluate a saved XGBoost model (JSON) in pure Python: predictions and exact TreeSHAP contributions.

Why: the xgboost package needs a system library (OpenMP / libomp) that many Macs do not have.
The model file is plain JSON, so reading the trees directly lets the app run with only numpy.
Results match xgboost's own predict() and pred_contribs (checked in the GA2 notebook folder).

Missing values follow the training data: the model was trained on a sparse matrix, so a 0 is "missing"
and goes down each split's default branch.
"""
import json
import math


class Tree:
    __slots__ = ("left", "right", "feat", "cond", "default_left", "value", "cover")

    def __init__(self, t):
        self.left = t["left_children"]
        self.right = t["right_children"]
        self.feat = t["split_indices"]
        self.cond = t["split_conditions"]          # split threshold; for a leaf, the leaf value
        self.default_left = t["default_left"]
        self.value = t["split_conditions"]
        self.cover = t["sum_hessian"]

    def is_leaf(self, j):
        return self.left[j] == -1

    def child(self, j, x):
        v = x[self.feat[j]]
        if v == 0 or v != v:                       # missing
            return self.left[j] if self.default_left[j] else self.right[j]
        return self.left[j] if v < self.cond[j] else self.right[j]

    def predict(self, x):
        j = 0
        while not self.is_leaf(j):
            j = self.child(j, x)
        return self.value[j]

    def expected(self, j=0):
        if self.is_leaf(j):
            return self.value[j]
        l, r = self.left[j], self.right[j]
        return (self.cover[l] * self.expected(l) + self.cover[r] * self.expected(r)) / self.cover[j]

    # ---- TreeSHAP (Lundberg, Erion & Lee, 2018, Algorithm 2) ----
    def shap(self, x, phi):
        self._recurse(0, [], 1.0, 1.0, -1, x, phi)

    def _recurse(self, j, m, pz, po, pi, x, phi):
        m = _extend(m, pz, po, pi)
        if self.is_leaf(j):
            for i in range(1, len(m)):
                w = _unwound_sum(m, i)
                phi[m[i][0]] += w * (m[i][2] - m[i][1]) * self.value[j]
            return
        hot = self.child(j, x)
        cold = self.right[j] if hot == self.left[j] else self.left[j]
        d = self.feat[j]
        iz = io = 1.0
        for k in range(1, len(m)):
            if m[k][0] == d:
                iz, io = m[k][1], m[k][2]
                m = _unwind(m, k)
                break
        self._recurse(hot, m, iz * self.cover[hot] / self.cover[j], io, d, x, phi)
        self._recurse(cold, m, iz * self.cover[cold] / self.cover[j], 0.0, d, x, phi)


def _extend(m, pz, po, pi):
    l = len(m)
    m = [list(e) for e in m] + [[pi, pz, po, 1.0 if l == 0 else 0.0]]
    for i in range(l - 1, -1, -1):
        m[i + 1][3] += po * m[i][3] * (i + 1) / (l + 1)
        m[i][3] = pz * m[i][3] * (l - i) / (l + 1)
    return m


def _unwind(m, i):
    l = len(m) - 1
    n, o, z = m[l][3], m[i][2], m[i][1]
    m = [list(e) for e in m]
    for j in range(l - 1, -1, -1):
        if o != 0:
            t = m[j][3]
            m[j][3] = n * (l + 1) / ((j + 1) * o)
            n = t - m[j][3] * z * (l - j) / (l + 1)
        else:
            m[j][3] = m[j][3] * (l + 1) / (z * (l - j))
    for j in range(i, l):
        m[j][0], m[j][1], m[j][2] = m[j + 1][0], m[j + 1][1], m[j + 1][2]
    return m[:l]


def _unwound_sum(m, i):
    l = len(m) - 1
    o, z = m[i][2], m[i][1]
    n, total = m[l][3], 0.0
    for j in range(l - 1, -1, -1):
        if o != 0:
            t = n * (l + 1) / ((j + 1) * o)
            total += t
            n = m[j][3] - t * z * (l - j) / (l + 1)
        else:
            total += (m[j][3] / z) / ((l - j) / (l + 1))
    return total


class Booster:
    def __init__(self, path):
        js = json.load(open(path))
        learner = js["learner"]
        trees = learner["gradient_booster"]["model"]["trees"]
        self.trees = [Tree(t) for t in trees]
        bs = str(learner["learner_model_param"]["base_score"]).strip("[]")
        p = float(bs)
        self.base_margin = math.log(p / (1 - p))     # binary:logistic stores base_score as a probability
        self.n_features = int(learner["learner_model_param"]["num_feature"])
        self.bias = self.base_margin + sum(t.expected() for t in self.trees)

    def margin(self, x):
        return self.base_margin + sum(t.predict(x) for t in self.trees)

    def predict(self, x):
        return 1.0 / (1.0 + math.exp(-self.margin(x)))

    def contribs(self, x):
        """SHAP value per input column; the last item is the bias (average prediction, log-odds)."""
        phi = [0.0] * (self.n_features + 1)
        for t in self.trees:
            t.shap(x, phi)
        phi[-1] = self.bias
        return phi
