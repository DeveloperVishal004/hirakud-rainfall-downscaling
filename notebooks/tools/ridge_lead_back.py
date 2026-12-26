"""How many forecast days before lead L should the input contain? Ridge regression on the ensemble-mean fields at leads L-back..L,
back = 0,1,2,3,5,7,10,14. Same ridge code as notebook 3 (one model per lead window, penalty chosen on 2016-2017).
Fit on 2004-2015 and judged on 2016-2017 (selection); the test years 2018-2022 are printed only for information.
Run from the repository root: python notebooks/tools/ridge_lead_back.py"""
import numpy as np
d = np.load("notebooks/outputs/hirakud_dataset.npz", allow_pickle=True)
w = d["basin_frac"] / d["basin_frac"].sum(); obs = d["y"] @ w; iy = d["init_year"]
x = d["x_mean"].reshape(532, 30, -1); n_init, n_lead = obs.shape
WINDOWS = [(1, 7), (8, 15), (16, 23), (24, 30)]; ALPHAS = 10.0 ** np.arange(0, 7.5, 0.5)
tr, va, te = (np.isin(iy, r) for r in (range(2004, 2016), [2016, 2017], range(2018, 2023)))
def rows(m, lo, hi):
    ii = np.where(m)[0]; ll = np.arange(lo - 1, hi); return np.repeat(ii, len(ll)), np.tile(ll, len(ii))
def feats(ii, ll, back):
    off = np.arange(-back, 1); return x[ii[:, None], np.clip(ll[:, None] + off[None], 0, n_lead - 1)].reshape(len(ii), -1)
def rmse(p, ii, ll): return float(np.sqrt(np.mean((p - obs[ii, ll]) ** 2)))
print("back  days  | validation RMSE (mm/day) by window  | all | test RMSE (information only)")
for back in (0, 1, 2, 3, 5, 7, 10, 14):
    v_se, t_se, nv, nt, line_v, line_t = 0.0, 0.0, 0, 0, [], []
    for lo, hi in WINDOWS:
        a = rows(tr, lo, hi); b = rows(va, lo, hi); c = rows(te, lo, hi); ab = rows(tr | va, lo, hi)
        Xa, ya = feats(*a, back), obs[a]; mu, sd = Xa.mean(0), Xa.std(0) + 1e-6; A = (Xa - mu) / sd
        ev, U = np.linalg.eigh(A @ A.T); uy = U.T @ (ya - ya.mean()); K = ((feats(*b, back) - mu) / sd) @ A.T
        path = np.array([K @ (U @ (uy / (ev + al))) + ya.mean() for al in ALPHAS]); errs = ((path - obs[b][None]) ** 2).mean(1)
        al = ALPHAS[errs.argmin()]; pv = path[errs.argmin()]; line_v.append(rmse(pv, *b)); v_se += ((pv - obs[b]) ** 2).sum(); nv += len(pv)
        Xf, yf = feats(*ab, back), obs[ab]; mu, sd = Xf.mean(0), Xf.std(0) + 1e-6; Af = (Xf - mu) / sd
        coef = np.linalg.solve(Af @ Af.T + al * np.eye(len(Af)), yf - yf.mean()); pt = ((feats(*c, back) - mu) / sd) @ (Af.T @ coef) + yf.mean()
        line_t.append(rmse(pt, *c)); t_se += ((pt - obs[c]) ** 2).sum(); nt += len(pt)
    print(f"{back:4d}  {back+1:4d}  | " + " ".join(f"{v:6.2f}" for v in line_v) + f" | {np.sqrt(v_se/nv):5.2f} | " + " ".join(f"{v:6.2f}" for v in line_t) + f" | {np.sqrt(t_se/nt):5.2f}")
