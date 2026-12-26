"""Score Dong et al.'s quantile-mapping benchmark (EC-QM, cnn/quantile_mapping.py) with notebook 3's definitions, next to
raw ECMWF, the 12-network notebook CNN and the 40-network script CNN. Run from the repository root:
    python notebooks/tools/score_qm.py
It re-uses notebooks/tools/score_script_cnn.py for the aligned arrays (obs, raw, CNN 12, CNN 40, climatology, test mask).
EC-QM: one empirical wet-day CDF pair per fine cell and lead, calibrated on 2004-2017, applied to 2018-2022 (data/processed/ec_qm_v2_fixed.npz)."""
import io, contextlib, runpy
import numpy as np, pandas as pd

with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path("notebooks/tools/score_script_cnn.py")
obs, raw, cnn12, cnn40, clim, is_te, init, ecm = (g[k] for k in ("obs", "raw", "cnn12", "cnn40", "clim", "is_te", "init", "ecm"))
d = np.load("notebooks/outputs/hirakud_dataset.npz", allow_pickle=True)
z = np.load("data/processed/ec_qm_v2_fixed.npz", allow_pickle=True)
w = d["basin_frac"] / d["basin_frac"].sum()
pos = {t: i for i, t in enumerate(init)}
ii = np.array([pos[t] for t in pd.DatetimeIndex(z["init"])]); ll = z["lead"].astype(int) - 1
qm_m = np.full((532, 30, 10, 224), np.nan, np.float32); qm_m[ii, ll] = z["ec_qm"]
qm_members = qm_m @ w                         # (532, 30, 10) basin-weighted, one value per member
qm = qm_members.mean(-1)                      # ensemble mean of the mapped members
assert np.isfinite(qm[is_te]).all(), "EC-QM missing in test rows"

PROD = {"Raw ECMWF": raw, "EC-QM (Dong benchmark)": qm, "CNN 12 (notebook)": cnn12, "CNN 40 (script, Dong design)": cnn40}
WIN = [(1, 7), (8, 15), (16, 23), (24, 30), (1, 30)]; LAB = [f"{a}-{b}" for a, b in WIN]; SL = [slice(a - 1, b) for a, b in WIN]
rm = lambda f, s: float(np.sqrt(np.mean((f[is_te][:, s] - obs[is_te][:, s]) ** 2)))
co = lambda f, s: float(np.corrcoef(f[is_te][:, s].ravel(), obs[is_te][:, s].ravel())[0, 1])
bi = lambda f, s: 100 * (f[is_te][:, s].sum() - obs[is_te][:, s].sum()) / obs[is_te][:, s].sum()
sk = lambda f, s: 1 - np.mean((f[is_te][:, s] - obs[is_te][:, s]) ** 2) / np.mean((clim[is_te][:, s] - obs[is_te][:, s]) ** 2)
print("TEST 2018-22, catchment-mean daily rain, notebook-3 definitions\n")
for title, fn, fmt in (("RMSE (mm/day)", rm, "%8.2f"), ("Correlation", co, "%8.2f"), ("Bias (%)", bi, "%+8.1f"), ("Skill vs climatology", sk, "%+8.2f")):
    print(title); print("%-30s" % "" + "".join("%8s" % l for l in LAB))
    for n, f in PROD.items(): print("%-30s" % n + "".join(fmt % fn(f, s) for s in SL))
    print()

te_i = np.where(is_te)[0]; rng = np.random.default_rng(0); boot = rng.integers(0, len(te_i), size=(2000, len(te_i)))   # same recipe as notebook 3
SE = {n: np.stack([np.mean((f[te_i][:, s] - obs[te_i][:, s]) ** 2, axis=1) for s in SL[:4]], 1) for n, f in PROD.items()}
print("Bootstrap, RMSE gap (mm/day) [95% range]; negative = first product better")
for a, b in (("EC-QM (Dong benchmark)", "Raw ECMWF"), ("CNN 12 (notebook)", "EC-QM (Dong benchmark)"), ("CNN 40 (script, Dong design)", "EC-QM (Dong benchmark)")):
    line = "%-30s minus %-24s" % (a, b)
    for k, lab in enumerate(LAB[:4]):
        gp = np.sqrt(SE[a][boot, k].mean(1)) - np.sqrt(SE[b][boot, k].mean(1)); lo, hi = np.percentile(gp, [2.5, 97.5]); line += " | %s %+.2f [%+.2f,%+.2f]" % (lab, gp.mean(), lo, hi)
    print(line)

blocks = lambda a: a[:, :30].reshape(a.shape[0], 6, 5).sum(-1)
thr = np.percentile(blocks(obs), 90); ob = blocks(obs)[is_te].ravel(); hv = ob >= thr
print("\nHeavy 5-day blocks (>= %.0f mm; %d of %d): RMSE mm / bias %%" % (thr, hv.sum(), len(hv)))
for n, f in PROD.items():
    fb = blocks(f)[is_te].ravel(); print("%-30s %6.1f / %+5.0f%%   (light blocks RMSE %.1f)" % (n, np.sqrt(np.mean((fb[hv] - ob[hv]) ** 2)), 100 * (fb[hv].sum() - ob[hv].sum()) / ob[hv].sum(), np.sqrt(np.mean((fb[~hv] - ob[~hv]) ** 2))))

def crps(ens, yv):
    m = ens.shape[1]; t1 = np.abs(ens - yv[:, None]).mean(1); s = np.sort(ens, 1); wg = 2 * np.arange(1, m + 1) - m - 1
    return float((t1 - 0.5 * 2 * (s * wg).sum(1) / (m * (m - 1))).mean())
valid_all = (init.values[:, None] + pd.to_timedelta(np.arange(1, 31), unit="D").values[None]).astype("datetime64[D]")
ser = pd.Series(obs.ravel(), index=pd.DatetimeIndex(valid_all.ravel())); ser = ser[ser.index.year <= 2017].groupby(level=0).mean()
dt, vt = ser.index.dayofyear.values, ser.values
dte = pd.DatetimeIndex(valid_all[is_te].ravel()).dayofyear.values
clim_ens = np.array([np.quantile(vt[np.abs(((dt - dd + 183) % 366) - 183) <= 7], np.linspace(0, 1, 40)) for dd in dte]).reshape(-1, 30, 40)
print("\nCRPS skill vs climatology ensemble (higher is better)"); print("%-30s" % "" + "".join("%8s" % l for l in LAB))
for n, e in (("Raw ECMWF ensemble (10)", ecm), ("EC-QM members (10)", qm_members), ("CNN 40 members (10)", g["cnn40_members"])):
    row = []
    for s in SL:
        c = crps(e[is_te][:, s].reshape(-1, 10), obs[is_te][:, s].ravel()); c0 = crps(clim_ens[:, s].reshape(-1, 40), obs[is_te][:, s].ravel()); row.append(1 - c / c0)
    print("%-30s" % n + "".join("%+8.2f" % r for r in row))
