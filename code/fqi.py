"""Model-free offline RL baseline: finite-horizon fitted Q-iteration (extra trees).
Uses the same logged data and an observed-reward proxy with a toxicity penalty
(soft safety only, no chance constraint)."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sim import W, DOSE, T_WEEKS

NA = 3


def feats(o):
    return np.c_[o["logE"], o["logH"], o["X"], o["tox"], o["maxtox"], o["brisk"],
                 np.minimum(o["wsd"], 10), o["ndoses"], o["t"]]


def build(traj, feats=feats):
    S, A, R, S2, done = [], [], [], [], []
    for k in range(len(traj) - 1):
        o, o2, a = traj[k]["obs"], traj[k + 1]["obs"], traj[k]["a"]
        r = (W["cell"] * o2["logE"] / 3 + W["hum"] * o2["logH"] / 6
             + W["tum"] * 10 * (-(o2["X"] - o["X"])) - W["tox"] * (o2["tox"] >= 3)
             - W["dose"] * DOSE[a])
        S.append(feats(o)); A.append(a); R.append(r); S2.append(feats(o2))
        done.append(np.full(len(a), k == len(traj) - 2))
    return [np.concatenate(x) for x in (S, A, R, S2, done)]


def feasible(F):
    ok = np.ones((len(F), NA), bool)
    ok[F[:, 6] < 1, 1:] = False     # dosed last week
    ok[F[:, 7] >= 8, 1:] = False
    return ok


def disc_feats(disc):
    """One-hot encoding of the discretised decision state (same state as the
    proposed model) plus the week index."""
    def f(o):
        z = disc.transform(o)
        cols = [np.eye(c)[z[:, j]] for j, c in enumerate(disc.card)]
        return np.c_[np.concatenate(cols, 1), o["t"],
                     np.minimum(o["wsd"], 10), o["ndoses"]]
    return f


def fit_fqi(traj, iters=20, gamma=0.98, seed=0, feat_fn=None, safety=None):
    """feat_fn: state features (default: continuous readouts and history);
    safety: optional function obs -> (n, NA) boolean mask of admissible actions
    (e.g. the credible-bound screen of the proposed model), applied at decision time."""
    ff = feats if feat_fn is None else feat_fn
    S, A, R, S2, done = build(traj, ff)
    # feasibility columns: wsd and ndoses are the last two / positions 6,7
    def feas_of(F):
        ok = np.ones((len(F), NA), bool)
        ok[F[:, -2 if feat_fn is not None else 6] < 1, 1:] = False
        ok[F[:, -1 if feat_fn is not None else 7] >= 8, 1:] = False
        return ok
    X = np.c_[S, np.eye(NA)[A]]
    ok2 = feas_of(S2)
    model = None
    y = R.copy()
    for it in range(iters):
        model = ExtraTreesRegressor(n_estimators=60, min_samples_leaf=10,
                                    random_state=seed, n_jobs=1).fit(X, y)
        q2 = np.stack([model.predict(np.c_[S2, np.tile(np.eye(NA)[a], (len(S2), 1))])
                       for a in range(NA)], 1)
        q2 = np.where(ok2, q2, -np.inf).max(1)
        y = R + gamma * np.where(done, 0.0, q2)

    def pol(obs, co):
        F = ff(obs)
        q = np.stack([model.predict(np.c_[F, np.tile(np.eye(NA)[a], (len(F), 1))])
                      for a in range(NA)], 1)
        ok = feas_of(F)
        if safety is not None:
            ok = ok & safety(obs)
            ok[:, 0] = True
        q = np.where(ok, q, -np.inf)
        return q.argmax(1)
    return pol
