"""Collect every number quoted in the manuscript into results/numbers.txt."""
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

out = []


def P(s=""):
    out.append(s)


def ci(x):
    x = np.asarray(x, float)
    m = x.mean()
    h = 2.093 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return m, h


def wil(x):
    x = np.asarray(x, float)
    return wilcoxon(x).pvalue if (x != 0).any() else 1.0


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


REF = "Proposed"
d = pd.read_csv("results/main_comparison.csv")
cols = ["V", "doses", "resp30", "prog20", "logE24", "logH24", "g3_per_boost", "any_g3", "viol_rate",
        "pat_viol", "cum_risk", "p95_risk", "mean_interval"]
P("== MAIN (mean ± CI half-width; sd of V)")
for p, g in d.groupby("policy"):
    P(p + " | " + " | ".join(f"{c}={ci(g[c])[0]:.4f}±{ci(g[c])[1]:.4f}" for c in cols)
      + f" | sdV={g.V.std(ddof=1):.3f}")

P("== PAIRED (Proposed minus comparator), per endpoint, 95% paired t-interval")
ref = d[d.policy == REF].set_index("seed")
rows, pv = [], []
for p, g in d.groupby("policy"):
    if p == REF:
        continue
    g = g.set_index("seed").loc[ref.index]
    r = dict(policy=p)
    for c in ["V", "resp30", "prog20", "logE24", "logH24", "any_g3", "g3_per_boost", "viol_rate",
              "pat_viol", "cum_risk", "doses"]:
        m, h = ci(ref[c] - g[c])
        r[c] = (m, m - h, m + h)
    r["wins"] = int(((ref.V - g.V) > 0).sum())
    r["p"] = wil(ref.V - g.V)
    rows.append(r)
adj = holm([r["p"] for r in rows])
for r, a in zip(rows, adj):
    P(f"{r['policy']}: wins={r['wins']}/{len(ref)} p={r['p']:.2e} p_holm={a:.2e}")
    for c in ["V", "resp30", "prog20", "logE24", "logH24", "any_g3", "g3_per_boost", "viol_rate",
              "pat_viol", "cum_risk", "doses"]:
        m, lo, hi = r[c]
        P(f"   d{c} = {m:.4f} [{lo:.4f}, {hi:.4f}]")

for f, base, keys in [("ablation", "Full model", ["V", "doses", "resp30", "any_g3", "g3_per_boost",
                                                    "viol_rate", "pat_viol", "cum_risk", "fit_sec",
                                                    "n_params"])]:
    a = pd.read_csv(f"results/{f}.csv")
    P("== " + f)
    full = a[a.policy == base].set_index("seed")
    for p, g in a.groupby("policy"):
        g = g.set_index("seed").loc[full.index]
        diff = full.V - g.V
        P(p + " | " + " | ".join(f"{c}={ci(g[c])[0]:.4f}" for c in keys)
          + f" | full-minus={diff.mean():.4f}±{ci(diff)[1]:.4f} p={wil(diff):.2e}"
          + f" | d_anyg3(full-minus)={ci(full.any_g3 - g.any_g3)[0]:.4f}±{ci(full.any_g3 - g.any_g3)[1]:.4f}"
          + f" | d_viol={ci(full.viol_rate - g.viol_rate)[0]:.4f}±{ci(full.viol_rate - g.viol_rate)[1]:.4f}"
          + f" | d_resp={ci(full.resp30 - g.resp30)[0]:.4f}±{ci(full.resp30 - g.resp30)[1]:.4f}")

P("== FRONTIER")
fr = pd.read_csv("results/frontier.csv")
for (p, dl), g in fr.groupby(["policy", "delta_set"]):
    P(f"{p} delta={dl}: V={ci(g.V)[0]:.4f}±{ci(g.V)[1]:.4f} viol={g.viol_rate.mean():.4f} "
      f"anyg3={g.any_g3.mean():.4f} patviol={g.pat_viol.mean():.4f} resp={g.resp30.mean():.4f}")
pr_ = fr[fr.policy == "Proposed (ucb)"]
np_ = fr[fr.policy == "No prior (ucb)"]
for dl in sorted(fr.delta_set.unique()):
    a = pr_[pr_.delta_set == dl].set_index("seed")
    b = np_[np_.delta_set == dl].set_index("seed").loc[a.index]
    P(f"prior-minus-noprior delta={dl}: dV={ci(a.V - b.V)[0]:.4f}±{ci(a.V - b.V)[1]:.4f} "
      f"p={wil(a.V - b.V):.3f} dviol={ci(a.viol_rate - b.viol_rate)[0]:.4f}±{ci(a.viol_rate - b.viol_rate)[1]:.4f} "
      f"danyg3={ci(a.any_g3 - b.any_g3)[0]:.4f} dresp={ci(a.resp30 - b.resp30)[0]:.4f}")

P("== SENSITIVITY (L,k)")
s = pd.read_csv("results/sensitivity.csv")
for (L, k), g in s.groupby(["L", "k"]):
    P(f"L={L} k={k}: V={g.V.mean():.4f} viol={g.viol_rate.mean():.4f}")

P("== DATA SIZE")
ds = pd.read_csv("results/data_size.csv")
for (n, p), g in ds.groupby(["n_train", "policy"]):
    P(f"n={n} {p}: V={ci(g.V)[0]:.4f}±{ci(g.V)[1]:.4f} viol={g.viol_rate.mean():.4f} anyg3={g.any_g3.mean():.4f}")
for n in sorted(ds.n_train.unique()):
    a = ds[(ds.n_train == n) & (ds.policy == "Proposed")].set_index("seed")
    for other in ["No prior", "FQI (model-free)"]:
        b = ds[(ds.n_train == n) & (ds.policy == other)].set_index("seed").loc[a.index]
        x = a.V - b.V
        P(f"n={n} Proposed-minus-{other}: {ci(x)[0]:.4f}±{ci(x)[1]:.4f} p={wil(x):.2e} wins={(x > 0).sum()}")

P("== PRIOR ROBUSTNESS")
pr = pd.read_csv("results/prior_robustness.csv")
for n in sorted(pr.n_train.unique()):
    base = pr[(pr.n_train == n) & (pr.policy == "No prior")].set_index("seed")
    for p, g in pr[pr.n_train == n].groupby("policy"):
        g = g.set_index("seed").loc[base.index]
        x = g.V - base.V
        P(f"n={n} {p}: V={g.V.mean():.4f} dV={ci(x)[0]:.4f}±{ci(x)[1]:.4f} p={wil(x):.3f} "
          f"dviol={(g.viol_rate - base.viol_rate).mean():.4f}")

P("== PLATFORM")
pl = pd.read_csv("results/platform.csv")
for (pf, p), g in pl.groupby(["platform", "policy"]):
    P(f"{pf} {p}: V={g.V.mean():.4f} doses={g.doses.mean():.3f} iv={g.mean_interval.mean():.3f} "
      f"resp={g.resp30.mean():.4f} prog={g.prog20.mean():.4f} E24={g.logE24.mean():.4f} anyg3={g.any_g3.mean():.4f}")
for pf in ["circRNA", "mRNA"]:
    a = pl[(pl.platform == pf) & (pl.policy == "Proposed")].set_index("seed")
    b = pl[(pl.platform == pf) & (pl.policy == "Fixed q3w")].set_index("seed").loc[a.index]
    x = a.V - b.V
    P(f"{pf} Proposed-minus-q3w: {ci(x)[0]:.4f}±{ci(x)[1]:.4f} p={wil(x):.3f}")

P("== STRUCTURAL VARIANTS")
st = pd.read_csv("results/structural.csv")
sv = st[st.get("kind").isna()] if "kind" in st else st
for (v, p), g in sv.groupby(["variant", "policy"]):
    P(f"{v} | {p}: V={ci(g.V)[0]:.4f}±{ci(g.V)[1]:.4f} doses={g.doses.mean():.3f} resp={g.resp30.mean():.4f} "
      f"prog={g.prog20.mean():.4f} anyg3={g.any_g3.mean():.4f} viol={g.viol_rate.mean():.4f} "
      f"patviol={g.pat_viol.mean():.4f} iv={g.mean_interval.mean():.3f}")
for v in sv.variant.unique():
    a = sv[(sv.variant == v) & (sv.policy == REF)].set_index("seed")
    for p in sv.policy.unique():
        if p == REF:
            continue
        b = sv[(sv.variant == v) & (sv.policy == p)].set_index("seed").loc[a.index]
        x = a.V - b.V
        y = a.any_g3 - b.any_g3
        P(f"{v} Proposed-minus-{p}: dV={ci(x)[0]:.4f}±{ci(x)[1]:.4f} p={wil(x):.2e} wins={(x > 0).sum()} "
          f"danyg3={ci(y)[0]:.4f}±{ci(y)[1]:.4f} dresp={ci(a.resp30 - b.resp30)[0]:.4f}±{ci(a.resp30 - b.resp30)[1]:.4f}")

P("== NO HUMORAL REWARD (w_H = 0)")
nh = pd.read_csv("results/no_humoral_reward.csv")
for p, g in nh.groupby("policy"):
    P(f"{p}: V={ci(g.V)[0]:.4f}±{ci(g.V)[1]:.4f} doses={g.doses.mean():.3f} iv={g.mean_interval.mean():.3f} "
      f"resp={g.resp30.mean():.4f} anyg3={g.any_g3.mean():.4f} viol={g.viol_rate.mean():.4f} E24={g.logE24.mean():.4f} H24={g.logH24.mean():.4f}")
a = nh[nh.policy == REF].set_index("seed")
for p in nh.policy.unique():
    if p == REF:
        continue
    b = nh[nh.policy == p].set_index("seed").loc[a.index]
    x = a.V - b.V
    P(f"wH0 Proposed-minus-{p}: {ci(x)[0]:.4f}±{ci(x)[1]:.4f} p={wil(x):.2e} dresp={ci(a.resp30-b.resp30)[0]:.4f}±{ci(a.resp30-b.resp30)[1]:.4f}")

P("== CALIBRATION")
c = pd.read_csv("results/calibration.csv.gz")
q = pd.qcut(c.p_mean.rank(method="first"), 8, labels=False)
g = c.groupby(q).agg(p=("p_mean", "mean"), u=("p_ucb", "mean"), y=("y", "mean"), n=("y", "size"))
ece = float((g.n * (g.p - g.y).abs()).sum() / g.n.sum())
brier = float(((c.p_mean - c.y) ** 2).mean())
brier0 = float(((c.y.mean() - c.y) ** 2).mean())
from sklearn.metrics import roc_auc_score
P(f"n={len(c)} mean_p={c.p_mean.mean():.4f} obs={c.y.mean():.4f} ECE={ece:.4f} Brier={brier:.4f} "
  f"Brier0={brier0:.4f} AUC={roc_auc_score(c.y, c.p_mean):.3f} bins_obs_gt_ucb={(g.y > g.u).sum()}")
P(g.round(4).to_string())

P("== STRUCTURES")
S = json.load(open("results/structures.json"))
cnt = {}
for s_ in S:
    for ch, pa in s_["parents"].items():
        for x in pa:
            cnt[(ch, x)] = cnt.get((ch, x), 0) + 1
for k_, v in sorted(cnt.items(), key=lambda z: -z[1]):
    P(f"{k_[0]} <- {k_[1]}: {v}/{len(S)}")
P(f"fit time proposed: {np.mean([s_.get('t_fit_model', s_.get('t_fit_ktree')) for s_ in S]):.3f}s FQI: {np.mean([s_['t_fit_fqi'] for s_ in S]):.3f}s")

P("== RUNTIME")
rt = pd.read_csv("results/runtime.csv")
for k_, g in rt.groupby("k"):
    P(f"k={k_}: plan={g.plan_sec.mean():.4f}s [{g.plan_sec.min():.4f},{g.plan_sec.max():.4f}] "
      f"fit={g.fit_total_sec.mean():.3f}s params={g.n_params.mean():.0f}")

P("== CALIBRATION CHECKS (PITCH)")
cc = json.load(open("results/calib_checks.json"))
P(json.dumps(cc, indent=1))
P(pd.read_csv("results/pitch_param_table.csv").to_string())
P(pd.read_csv("results/pitch_pred_uncertainty.csv").to_string())

open("results/numbers.txt", "w").write("\n".join(out))
print("\n".join(out))
