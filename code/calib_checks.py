"""Identifiability normalisation, parameter table, bootstrap uncertainty and
solver verification for the kinetic module calibrated on PITCH (pitch_fit.py)."""
import json, sys, time
import numpy as np
import pandas as pd
from multiprocessing import Pool
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
import pitch_fit as pf
from mech import simulate, DEFAULT, PARAM_NAMES

M_REF, F_REF = DEFAULT["m"], DEFAULT["f"]


def normalise(p):
    """m*kB and f*kT are the identified combinations: fix m, f at reference values."""
    q = dict(p)
    q["kB"] = p["m"] * p["kB"] / M_REF
    q["kT"] = p["f"] * p["kT"] / F_REF
    q["m"], q["f"] = M_REF, F_REF
    return q


def rhs(t, x, p):
    R, A, G, Bm, Pc, H, E, M = x
    return [-p["kR"] * R, R - p["kA"] * A, p["g"] * A - p["dG"] * G,
            p["m"] * G - p["dBm"] * Bm, p["p"] * A * (1 + p["kB"] * Bm) - p["dP"] * Pc,
            Pc - p["dH"] * H, p["s"] * A * (1 + p["kT"] * M) - p["dE"] * E,
            p["f"] * A - p["dM"] * M]


def ivp(p, dose_days, dose_amt, days):
    """High-order adaptive reference (Radau, rtol 1e-9) with dose impulses."""
    x = np.zeros(8)
    out = np.zeros((len(days), 8))
    bounds = sorted(set([0.0] + list(dose_days) + [days.max()]))
    dd = dict(zip(dose_days, dose_amt))
    for a, b in zip(bounds[:-1], bounds[1:]):
        if a in dd:
            x[0] += dd[a]
        sel = (days >= a) & (days < b) if b < days.max() else (days >= a) & (days <= b)
        te = days[sel]
        sol = solve_ivp(rhs, (a, b), x, args=(p,), method="Radau", rtol=1e-9, atol=1e-12,
                        t_eval=te if len(te) else None, dense_output=False)
        if len(te):
            out[sel] = sol.y.T
        x = solve_ivp(rhs, (a, b), x, args=(p,), method="Radau", rtol=1e-9, atol=1e-12).y[:, -1]
    return out


def boot_one(args):
    b, theta, seed = args
    d = pf.load()
    tr = d[d.regimen == "LONG"]
    rng = np.random.default_rng(seed)
    ids = tr.id.unique()
    pick = rng.choice(ids, len(ids), replace=True)
    trb = pd.concat([tr[tr.id == i] for i in pick])
    sd = trb.groupby("assay").y.transform("std").values
    theta0 = np.r_[np.log([DEFAULT[k] for k in pf.FREE]), np.log(2e3), np.log(2.0)]
    def res(th):
        with np.errstate(all="ignore"):
            r_ = (pf.predict(th, trb) - trb.y.values) / sd
        return np.where(np.isfinite(r_), r_, 50.0)
    r = least_squares(res, theta, bounds=(theta0 - 6, theta0 + 6), loss="soft_l1",
                      f_scale=1.0, max_nfev=60, x_scale="jac")
    print("boot", b, r.nfev, flush=True)
    return r.x


def param_table(theta, TH):
    """Estimates in the normalised parameterisation (m, f fixed; kB, kT carry the
    identified products), box bounds, bootstrap 95% intervals and bound hits."""
    th0 = np.r_[np.log([DEFAULT[k] for k in pf.FREE]), np.log(2e3), np.log(2.0)]
    lo, hi = th0 - 6, th0 + 6
    names = pf.FREE + ["cH", "cE"]
    ix = {k: j for j, k in enumerate(names)}

    def natural(th):
        pb, cHb, cEb = pf.unpack(th)
        q = normalise(pb)
        q["cH"], q["cE"] = cHb, cEb
        return q
    est = natural(theta)
    B = [natural(th) for th in TH]
    rows = []
    for k in names:
        if k in ("m", "f"):
            continue
        if k == "kB":
            lb = np.exp(lo[ix["m"]] + lo[ix["kB"]]) / M_REF
            ub = np.exp(hi[ix["m"]] + hi[ix["kB"]]) / M_REF
            hit_lo = np.array([th[ix["m"]] + th[ix["kB"]] <= lo[ix["m"]] + lo[ix["kB"]] + 1e-3 for th in TH])
            at = ""
        elif k == "kT":
            lb = np.exp(lo[ix["f"]] + lo[ix["kT"]]) / F_REF
            ub = np.exp(hi[ix["f"]] + hi[ix["kT"]]) / F_REF
            hit_lo = np.array([th[ix["f"]] + th[ix["kT"]] <= lo[ix["f"]] + lo[ix["kT"]] + 1e-3 for th in TH])
            at = ""
        else:
            j = ix[k]
            lb, ub = np.exp(lo[j]), np.exp(hi[j])
            hit_lo = TH[:, j] <= lo[j] + 1e-3
            at = "lower" if theta[j] <= lo[j] + 1e-3 else ("upper" if theta[j] >= hi[j] - 1e-3 else "")
            hit_hi = TH[:, j] >= hi[j] - 1e-3
        q = np.quantile([b[k] for b in B], [0.025, 0.975])
        rows.append(dict(param=k, estimate=float(est[k]), lower_bound=float(lb), upper_bound=float(ub),
                         at_bound=at, boot_q025=float(q[0]), boot_q975=float(q[1]),
                         frac_boot_at_lower=float(np.mean(hit_lo)),
                         frac_boot_at_upper=float(np.mean(hit_hi)) if k not in ("kB", "kT") else np.nan))
    for k in ["kR", "g", "p", "s", "m", "f"]:
        rows.append(dict(param=k, estimate=float(est[k]), at_bound="fixed"))
    return pd.DataFrame(rows)


def main(nboot=100):
    fitj = json.load(open("results/pitch_fit.json"))
    theta = np.array(fitj["theta"])
    d = pf.load()
    tr, te = d[d.regimen == "LONG"], d[d.regimen == "SHORT"]
    p, cH, cE = pf.unpack(theta)
    # 1. invariance of the readouts under the normalisation
    pn = normalise(p)
    ivs = np.array([21.0, 77.0]); days = np.arange(0, 200.0)
    o1 = simulate(p, np.c_[np.zeros(2), ivs], np.ones((2, 2)), 200, dt=0.05, record_days=days)
    o2 = simulate(pn, np.c_[np.zeros(2), ivs], np.ones((2, 2)), 200, dt=0.05, record_days=days)
    inv = dict(max_rel_diff_H=float(np.nanmax(np.abs(o1["H"] - o2["H"]) / np.maximum(o1["H"], 1e-12))),
               max_rel_diff_E=float(np.nanmax(np.abs(o1["E"] - o2["E"]) / np.maximum(o1["E"], 1e-12))))
    # 2. Euler (dt = 0.05 d) versus Radau for both intervals, in readout units
    solver = []
    for iv in [21.0, 56.0, 77.0]:
        eu = simulate(p, [[0.0, iv]], [[1.0, 1.0]], 200, dt=0.05, record_days=days)
        rf = ivp(p, [0.0, iv], [1.0, 1.0], days)
        for nm, j, c, off in [("IgG", 5, cH, 60.0), ("ELISpot", 6, cE, 12.0)]:
            ye = np.log10(c * np.maximum(eu[["H", "E"][j - 5]][0], 0) + off)
            yr = np.log10(c * np.maximum(rf[:, j], 0) + off)
            solver.append(dict(context="PITCH two-dose", interval=iv, readout=nm,
                               max_abs_diff_log10=float(np.max(np.abs(ye - yr)))))
    # simulator setting: circRNA template, scaled responsiveness, eight three-weekly doses
    ps = dict(pn); ps["kR"] = 0.12; ps["s"] *= 0.15; ps["p"] *= 0.15
    dd = np.arange(8) * 21.0; days2 = np.arange(0, 168.0)
    eu = simulate(ps, [dd], [np.ones(8)], 168, dt=0.05, record_days=days2)
    rf = ivp(ps, list(dd), list(np.ones(8)), days2)
    for nm, key, j, c, off in [("IgG", "H", 5, cH, 60.0), ("ELISpot", "E", 6, cE, 12.0)]:
        ye = np.log10(c * np.maximum(eu[key][0], 0) + off)
        yr = np.log10(c * np.maximum(rf[:, j], 0) + off)
        solver.append(dict(context="Simulator, circRNA q3w x8", interval=21.0, readout=nm,
                           max_abs_diff_log10=float(np.max(np.abs(ye - yr)))))
    # 3. participant-level bootstrap of the calibration
    t0 = time.time()
    with Pool(2) as pool:
        TH = pool.map(boot_one, [(b, theta, 1000 + b) for b in range(nboot)])
    TH = np.array(TH)
    np.save("results/pitch_boot_theta.npy", TH)
    tab = param_table(theta, TH)
    tab.to_csv("results/pitch_param_table.csv", index=False)
    # 4. prediction uncertainty on the held-out short-interval arm
    pv = []
    for th in TH:
        yh = pf.predict(th, te)
        g = te.assign(yhat=yh).groupby(["assay", "visit"])
        pv.append(dict(((a, v), float(np.mean(np.abs(x.y - x.yhat)))) for (a, v), x in g))
    pvd = pd.DataFrame(pv)
    pu = pd.DataFrame(dict(q025=pvd.quantile(0.025), q975=pvd.quantile(0.975)))
    pu.index = [f"{a}|{v}" for a, v in pu.index]
    pu.to_csv("results/pitch_pred_uncertainty.csv")
    # interval effect predicted by each bootstrap fit (short minus long, day 28 after dose 2)
    ie = []
    for th in TH:
        pb, cHb, cEb = pf.unpack(th)
        o = simulate(pb, [[0, 24.0], [0, 77.0]], np.ones((2, 2)), 200, dt=0.05,
                     record_days=np.array([24 + 28.0, 77 + 28.0]))
        yH = np.log10(cHb * np.maximum(o["H"], 0) + 60.0)
        yE = np.log10(cEb * np.maximum(o["E"], 0) + 12.0)
        ie.append(dict(IgG=float(yH[0, 0] - yH[1, 1]), ELISpot=float(yE[0, 0] - yE[1, 1])))
    ie = pd.DataFrame(ie)
    # observation offsets: empirical floors of the assays
    a = pd.read_csv("data/pitch_msd.csv", na_values=["NULL"])
    e = pd.read_csv("data/pitch_elispot.csv", na_values=["NULL"])
    ev = (e.S1_PITCH_SFU.fillna(0) + e.S2_PITCH_SFU.fillna(0))
    pre = e[e.visit_reason.astype(str).str.contains("V1plus28|preV2") == False]
    offsets = dict(IgG_min=float(a.Cov_2S_MSD.min()), IgG_q01=float(a.Cov_2S_MSD.quantile(0.01)),
                   IgG_q05=float(a.Cov_2S_MSD.quantile(0.05)),
                   ELISpot_min=float(ev.min()), ELISpot_q05=float(ev.quantile(0.05)),
                   ELISpot_q10=float(ev.quantile(0.10)), ELISpot_q25=float(ev.quantile(0.25)))
    json.dump(dict(invariance=inv, solver=solver, boot_n=int(len(TH)), boot_sec=time.time() - t0,
                   interval_effect_boot=dict(IgG=list(ie.IgG.quantile([0.025, 0.5, 0.975])),
                                             ELISpot=list(ie.ELISpot.quantile([0.025, 0.5, 0.975]))),
                   offsets=offsets, n_test_by_visit=te.groupby(["assay", "visit"]).size().to_dict().__repr__()),
              open("results/calib_checks.json", "w"), indent=1)
    # normalised parameters for the simulator (dynamics identical)
    fitj["params_normalised"] = estn
    json.dump(fitj, open("results/pitch_fit.json", "w"), indent=2)
    print(tab.round(5).to_string())
    print(json.dumps(dict(invariance=inv, solver=solver), indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "table":      # rebuild the table from saved fits
        th = np.array(json.load(open("results/pitch_fit.json"))["theta"])
        t = param_table(th, np.load("results/pitch_boot_theta.npy"))
        t.to_csv("results/pitch_param_table.csv", index=False)
        print(t.to_string())
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
