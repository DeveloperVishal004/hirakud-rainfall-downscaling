"""Score the script CNN (cnn/, one network per ECMWF member and lead window, 40 networks) with notebook 3's definitions,
next to raw ECMWF and the notebook CNN (12 networks). Run from the repository root:  python notebooks/tools/score_script_cnn.py

Alignment: rows of data/processed/percell_v2_fixed_pw_lr1e-4.npz are matched to notebook 1's forecasts by (valid date - lead);
the observed target of every matched row equals notebook 1's `y` exactly (checked below)."""
import numpy as np, pandas as pd

d = np.load("notebooks/outputs/hirakud_dataset.npz", allow_pickle=True)
z = np.load("data/processed/percell_v2_fixed_pw_lr1e-4.npz", allow_pickle=True)
nb = np.load("notebooks/outputs/pred_cnn.npz", allow_pickle=True)
ecm = np.load("notebooks/outputs/ec_members_basin.npz", allow_pickle=True)["ec_members"]          # (532, 30, 10) raw members, basin mean

init = pd.DatetimeIndex(d["init"]); iy = d["init_year"]; y = d["y"]
w = d["basin_frac"] / d["basin_frac"].sum()
assert np.array_equal(z["cells"], d["cells"])
valid = pd.DatetimeIndex(z["valid"]); lead = z["lead"].astype(int)
pos = {t: i for i, t in enumerate(init)}
ii = np.array([pos[t] for t in valid - pd.to_timedelta(lead, unit="D")]); ll = lead - 1
assert np.nanmax(np.abs(z["target"] - y[ii, ll])) == 0, "script rows are not aligned with notebook 1"
mem = np.full((532, 30, 10, 224), np.nan, np.float32); mem[ii, ll] = z["pred_members"]

obs = y @ w
tp_i = [str(c) for c in d["channels"]].index("tp")
raw = d["x_mean"][:, :, tp_i][:, :, d["patch_rows"][:, 1], d["patch_cols"][:, 1]] @ w
cnn12 = np.nanmean(nb["pred"], 0) @ w                         # notebook CNN, mean of 3 seeds
cnn40_members = mem @ w                                        # (532, 30, 10): script CNN, one value per ECMWF member
cnn40 = cnn40_members.mean(-1)
PROD = {"Raw ECMWF": raw, "CNN 12 (notebook)": cnn12, "CNN 40 (script, Dong design)": cnn40}

is_tr, is_va, is_te = (np.isin(iy, r) for r in (range(2004, 2016), [2016, 2017], range(2018, 2023)))
WIN = [(1, 7), (8, 15), (16, 23), (24, 30), (1, 30)]; LAB = [f"{a}-{b}" for a, b in WIN]
SL = [slice(a - 1, b) for a, b in WIN]

# climatology exactly as in notebook 3 (fitted on training + validation years for the test years)
valid_all = (init.values[:, None] + pd.to_timedelta(np.arange(1, 31), unit="D").values[None]).astype("datetime64[D]")
doy = pd.DatetimeIndex(valid_all.ravel()).dayofyear.values.reshape(532, 30)
def climatology(fit):
    m = fit[:, None] & np.ones(30, bool)[None]
    s = pd.Series(obs[m]).groupby(doy[m]).mean().reindex(range(1, 367)).interpolate(limit_direction="both")
    v = np.r_[s.values[-7:], s.values, s.values[:7]]
    return np.convolve(v, np.ones(15) / 15, "valid")[doy - 1]
clim = climatology(is_tr | is_va)

def rmse(f, s): return float(np.sqrt(np.mean((f[is_te][:, s] - obs[is_te][:, s]) ** 2)))
def corr(f, s): return float(np.corrcoef(f[is_te][:, s].ravel(), obs[is_te][:, s].ravel())[0, 1])
def bias(f, s): return 100 * (f[is_te][:, s].sum() - obs[is_te][:, s].sum()) / obs[is_te][:, s].sum()
def skill(f, s): return 1 - np.mean((f[is_te][:, s] - obs[is_te][:, s]) ** 2) / np.mean((clim[is_te][:, s] - obs[is_te][:, s]) ** 2)

print("TEST 2018-22, catchment-mean daily rain, notebook-3 definitions\n")
for title, fn, fmt in (("RMSE (mm/day, lower is better)", rmse, "%8.2f"), ("Correlation", corr, "%8.2f"), ("Bias (% of observed total)", bias, "%+8.1f"), ("Skill vs climatology (1 - MSE/MSE_clim)", skill, "%+8.2f")):
    print(title); print("%-30s" % "" + "".join("%8s" % l for l in LAB))
    for n, f in PROD.items(): print("%-30s" % n + "".join(fmt % fn(f, s) for s in SL))
    print()

# bootstrap over the 140 test forecast dates (same recipe as notebook 3: 2000 resamples, seed 0)
te_i = np.where(is_te)[0]; rng = np.random.default_rng(0); boot = rng.integers(0, len(te_i), size=(2000, len(te_i)))
SE = {n: np.stack([np.mean((f[te_i][:, s] - obs[te_i][:, s]) ** 2, axis=1) for s in SL[:4]], 1) for n, f in PROD.items()}
def gap(a, b, k): return np.sqrt(SE[a][boot, k].mean(1)) - np.sqrt(SE[b][boot, k].mean(1))
print("Bootstrap, RMSE gap (mm/day) and 95% range; negative = first product is better")
for a, b in (("CNN 12 (notebook)", "Raw ECMWF"), ("CNN 40 (script, Dong design)", "Raw ECMWF"), ("CNN 12 (notebook)", "CNN 40 (script, Dong design)")):
    line = "%-30s minus %-28s" % (a, b)
    for k, lab in enumerate(LAB[:4]):
        g = gap(a, b, k); lo, hi = np.percentile(g, [2.5, 97.5]); line += " | %s %+.2f [%+.2f,%+.2f]" % (lab, g.mean(), lo, hi)
    print(line)

# rain summed over a period (what a reservoir accumulates)
print("\nRain summed over days 16-30: correlation / skill vs climatology")
tot = lambda a: a[:, 15:30].sum(1)
for n, f in PROD.items():
    o, c, p = tot(obs)[is_te], tot(clim)[is_te], tot(f)[is_te]; print("%-30s corr %.2f  skill %+.2f" % (n, np.corrcoef(p, o)[0, 1], 1 - np.mean((p - o) ** 2) / np.mean((c - o) ** 2)))

# heavy 5-day blocks (observed block total >= 90th percentile of all observed 5-day totals)
blocks = lambda a: a[:, :30].reshape(a.shape[0], 6, 5).sum(-1)
thr = np.percentile(blocks(obs), 90); ob = blocks(obs)[is_te].ravel(); hv = ob >= thr
print("\nHeavy 5-day blocks (>= %.0f mm; %d of %d test blocks): RMSE mm / bias %%" % (thr, hv.sum(), len(hv)))
for n, f in PROD.items():
    fb = blocks(f)[is_te].ravel(); print("%-30s %6.1f / %+5.0f%%" % (n, np.sqrt(np.mean((fb[hv] - ob[hv]) ** 2)), 100 * (fb[hv].sum() - ob[hv].sum()) / ob[hv].sum()))

# probabilistic score of the two 10-member ensembles that exist (raw ECMWF members and the script CNN members), as in notebook 6
def crps(ens, yv):
    m = ens.shape[1]; t1 = np.abs(ens - yv[:, None]).mean(1); s = np.sort(ens, 1); wg = 2 * np.arange(1, m + 1) - m - 1
    return float((t1 - 0.5 * 2 * (s * wg).sum(1) / (m * (m - 1))).mean())
ser = pd.Series(obs.ravel(), index=pd.DatetimeIndex(valid_all.ravel())); ser = ser[ser.index.year <= 2017].groupby(level=0).mean()
dt, vt = ser.index.dayofyear.values, ser.values
dte = pd.DatetimeIndex(valid_all[is_te].ravel()).dayofyear.values
clim_ens = np.array([np.quantile(vt[np.abs(((dt - dd + 183) % 366) - 183) <= 7], np.linspace(0, 1, 40)) for dd in dte]).reshape(-1, 30, 40)
print("\nCRPS skill vs climatology ensemble (higher is better)")
print("%-30s" % "" + "".join("%8s" % l for l in LAB))
for n, e in (("Raw ECMWF ensemble (10)", ecm), ("CNN 40 members (10)", cnn40_members)):
    row = []
    for s in SL:
        c = crps(e[is_te][:, s].reshape(-1, 10), obs[is_te][:, s].ravel()); c0 = crps(clim_ens[:, s].reshape(-1, 40), obs[is_te][:, s].ravel()); row.append(1 - c / c0)
    print("%-30s" % n + "".join("%+8.2f" % r for r in row))
