import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "SimpleITK", "remotezip"], check=False)

import os, glob, math, time, shutil, tempfile, struct, zlib, io, warnings
import numpy as np, pandas as pd, cv2, requests
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import beta as beta_dist
from sklearn.ensemble import GradientBoostingRegressor
warnings.filterwarnings("ignore")

CFG = dict(
    OUT="/kaggle/working/pass_out", TMP="/tmp/pass_tmp",
    ACOUSLIC_URL="https://zenodo.org/records/12697994/files/acouslic-ai-train-set.zip?download=1",
    FRAME_STRIDE=2, N_SWEEPS=6, BACKBONE="fpdb_ft",
    DELTA=0.1, ALPHA=0.1, K_LIST=[0, 1, 2, 5], TOLS=[0.05, 0.10],
    TRAIN_SPLITS=5, EVAL_RESPLITS=40, HEAD_STEPS=600, HEAD_SCANS_PER_BATCH=16, SEED=0,
)
os.makedirs(CFG["OUT"], exist_ok=True); os.makedirs(CFG["TMP"], exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV)


def find_input(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else None


def cached(name):
    p = os.path.join(CFG["OUT"], name)
    if not os.path.exists(p) and find_input(name):
        shutil.copy(find_input(name), p); print("using cached", name)
    return p if os.path.exists(p) else None


fp = cached("acouslic_features.npz")
if fp is None:
    raise SystemExit("acouslic_features.npz not found. Add your saved PASS notebook output via 'Add data' and re-run.")
A = dict(np.load(fp, allow_pickle=True))
CASES = [str(c) for c in A["case_ids"]]
LABELS = [np.asarray(y) for y in A["labels"]]
FEATS = [np.asarray(f) for f in A[f"f_{CFG['BACKBONE']}"]]
print(f"{len(CASES)} cases, {len(LABELS[0])} frames each (first case)")

SESSION = requests.Session()


def fetch_range(url, start, end, tries=30):
    buf = bytearray(); pos = start; fails = 0
    while pos <= end:
        try:
            r = SESSION.get(url, headers={"Range": f"bytes={pos}-{end}"}, stream=True, timeout=(30, 120))
            if r.status_code != 206: raise IOError(f"HTTP {r.status_code}")
            for chunk in r.iter_content(1 << 20):
                buf += chunk; pos += len(chunk)
            fails = 0
        except Exception as ex:
            fails += 1
            if fails > tries: raise
            wait = min(60, 2 ** min(fails, 6))
            print(f"    dropped at {pos - start:,}/{end - start + 1:,} ({type(ex).__name__}); retry {fails} in {wait}s", flush=True)
            time.sleep(wait)
    return bytes(buf[: end - start + 1])


def read_zip_member(url, info):
    hdr = fetch_range(url, info.header_offset, info.header_offset + 29)
    sig, *_, n_name, n_extra = struct.unpack("<IHHHHHIIIHH", hdr)
    if sig != 0x04034B50: raise IOError("bad local header")
    start = info.header_offset + 30 + n_name + n_extra
    comp = fetch_range(url, start, start + info.compress_size - 1)
    raw = comp if info.compress_type == 0 else zlib.decompress(comp, -15)
    if zlib.crc32(raw) & 0xFFFFFFFF != info.CRC: raise IOError("CRC mismatch")
    return raw


def zip_index(url, tries=10):
    from remotezip import RemoteZip
    for i in range(tries):
        try:
            with RemoteZip(url) as rz: return rz.infolist()
        except Exception as ex:
            print(f"index read failed ({type(ex).__name__}), retry {i + 1}"); time.sleep(10 * (i + 1))
    raise IOError("could not read the zip index")


def ellipse_circumference_mm(binary, sx, sy):
    cs, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs: return np.nan
    c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    if len(c) < 5: return np.nan
    c *= np.array([sx, sy], np.float32)
    (_, _), (w, h), _ = cv2.fitEllipse(c)
    a, b = w / 2.0, h / 2.0
    return float(math.pi * (3 * (a + b) - math.sqrt(max((3 * a + b) * (a + 3 * b), 0.0))))


def frame_acs(msk, spacing):
    keep = msk[:: CFG["FRAME_STRIDE"]]
    out = np.full(len(keep), np.nan, np.float32)
    for j in np.flatnonzero(keep.reshape(len(keep), -1).any(1)):
        out[j] = ellipse_circumference_mm(keep[j] > 0, spacing[0], spacing[1])
    sweep = (np.arange(len(keep)) * CFG["FRAME_STRIDE"] * CFG["N_SWEEPS"]) // len(msk)
    return out, sweep.astype(np.int8)


def load_acs():
    path = cached("acouslic_ac_v1.npz")
    if path:
        z = np.load(path, allow_pickle=True)
        return list(z["ac"]), list(z["sweep"]), pd.read_csv(io.StringIO(str(z["ref_csv"])))
    import SimpleITK as sitk
    url = CFG["ACOUSLIC_URL"]; infos = zip_index(url)
    msks = {os.path.basename(i.filename)[:-4]: i for i in infos
            if i.filename.lower().endswith(".mha") and "mask" in i.filename.lower()}
    csvs = [i for i in infos if i.filename.lower().endswith(".csv")]
    print("csv files in zip:", [c.filename for c in csvs])
    ref_csv = None
    for c in csvs:
        df = pd.read_csv(io.BytesIO(read_zip_member(url, c)))
        print(f"--- {c.filename}: {df.shape}\n{df.head(3).to_string()}")
        if ref_csv is None and any(df[col].astype(str).isin(set(CASES)).any() for col in df.columns):
            ref_csv = df
    case_dir = os.path.join(CFG["OUT"], "ac_cases"); os.makedirs(case_dir, exist_ok=True)
    tot = sum(msks[c].compress_size for c in CASES if c in msks)
    print(f"{len(msks)} masks in zip; fetching {len(CASES)} ({tot / 1e9:.2f} GB compressed)")
    t0 = time.time()
    for ci, cid in enumerate(CASES):
        out_f = os.path.join(case_dir, cid + ".npz")
        if os.path.exists(out_f): continue
        if cid not in msks: print("no mask for", cid); continue
        d = tempfile.mkdtemp(dir=CFG["TMP"])
        try:
            mp = os.path.join(d, "m.mha"); open(mp, "wb").write(read_zip_member(url, msks[cid]))
            img = sitk.ReadImage(mp); msk = sitk.GetArrayFromImage(img); sp = img.GetSpacing()
        finally:
            shutil.rmtree(d, ignore_errors=True)
        ac, sw = frame_acs(msk, sp)
        np.savez(out_f, ac=ac, sweep=sw, spacing=np.array(sp))
        if ci % 20 == 0 or ci == len(CASES) - 1:
            print(f"  {ci + 1}/{len(CASES)} spacing={tuple(round(s, 3) for s in sp)} "
                  f"annotated frames={int(np.isfinite(ac).sum())} {(time.time() - t0) / 60:.1f} min", flush=True)
    parts = [np.load(os.path.join(case_dir, c + ".npz")) for c in CASES]
    ac = [p["ac"] for p in parts]; sw = [p["sweep"] for p in parts]
    ref_txt = ref_csv.to_csv(index=False) if ref_csv is not None else "none\n"
    obj = lambda L: np.array(L + [None], dtype=object)[:-1]
    np.savez(os.path.join(CFG["OUT"], "acouslic_ac_v1.npz"), ac=obj(ac), sweep=obj(sw), ref_csv=np.array(ref_txt))
    return ac, sw, pd.read_csv(io.StringIO(ref_txt))


AC, SWEEP, REFDF = load_acs()

lab_all = np.concatenate(LABELS); ac_all = np.concatenate(AC)
print(f"frames with mask label>0: {(lab_all > 0).sum()}, of which AC fitted: {np.isfinite(ac_all[lab_all > 0]).sum()}; "
      f"AC on unlabelled frames: {np.isfinite(ac_all[lab_all == 0]).sum()}")


def build_reference():
    mask_ref = np.array([np.nanmedian(a[y == 1]) if (y == 1).any() else np.nan for a, y in zip(AC, LABELS)])
    per_case = {}
    df = REFDF
    idcol = next((c for c in df.columns if df[c].astype(str).isin(set(CASES)).any()), None)
    if idcol is not None:
        cols = [c for c in df.columns if c != idcol and pd.api.types.is_numeric_dtype(df[c]) and "sweep" in c.lower()]
        cols = sorted(cols, key=lambda c: int("".join(ch for ch in c if ch.isdigit()) or 0))
        print("reference table: id column", idcol, "sweep columns", cols)
        for _, row in df.iterrows():
            v = row[cols].astype(float).values if cols else np.array([np.nan])
            v = np.where(v > 0, v, np.nan); per_case[str(row[idcol])] = v
    csv_pat = np.array([np.nanmedian(per_case[c]) if c in per_case and np.isfinite(per_case[c]).any() else np.nan
                        for c in CASES])
    both = np.isfinite(csv_pat) & np.isfinite(mask_ref)
    if both.sum() >= 20:
        ratio = np.median(csv_pat[both] / mask_ref[both])
        if 0.07 < ratio < 0.14:
            print("reference table looks like cm -> converting to mm"); csv_pat *= 10
            per_case = {k: v * 10 for k, v in per_case.items()}
        r = np.corrcoef(csv_pat[both], mask_ref[both])[0, 1]
        mae = np.mean(np.abs(csv_pat[both] - mask_ref[both]))
        print(f"reference vs mask-derived AC (optimal frames): n={both.sum()}, r={r:.3f}, MAE={mae:.1f} mm "
              "(measurement floor of an ellipse fit to ground-truth masks)")
    use_csv = np.isfinite(csv_pat).mean() >= 0.5
    print("reference used:", "expert per-sweep table" if use_csv else "median AC of optimal frames (fallback)")
    refs = []
    for i, c in enumerate(CASES):
        if use_csv:
            v = per_case.get(c, np.array([np.nan]))
            pat = np.nanmedian(v) if np.isfinite(v).any() else np.nan
            fr = np.array([v[s] if s < len(v) and np.isfinite(v[s]) else pat for s in SWEEP[i]], dtype=float)
        else:
            fr = np.full(len(AC[i]), mask_ref[i])
        refs.append(fr)
    has = np.array([np.isfinite(r).any() for r in refs])
    print(f"patients with a reference AC: {has.sum()}/{len(CASES)}")
    return refs


REF = build_reference()

GRID = np.concatenate([np.linspace(0, 1, 1001), [np.inf]])


def fa_curve(score, err):
    e = np.sort(score[err == 1]); return len(e) - np.searchsorted(e, GRID, side="left")


def env_tau(curve, lam):
    bad = np.where(curve > lam)[0]
    return GRID[0] if len(bad) == 0 else GRID[bad[-1] + 1]


def pass_thr(taus, delta, rng=None):
    taus = np.sort(taus); n = len(taus); m = math.floor(delta * (n + 1) + 1e-12); r = n + 1 - m
    if rng is not None and rng.random() < delta * (n + 1) - m: r -= 1
    if r > n: return np.inf
    return GRID[0] if r <= 0 else taus[r - 1]


def pass_pac_thr(taus, delta, alpha):
    taus = np.sort(taus); n = len(taus); rs = np.arange(1, n + 1)
    ok = np.flatnonzero(beta_dist.sf(1 - delta, rs, n + 1 - rs) >= 1 - alpha)
    return taus[ok[0]] if len(ok) else np.inf


def pooled_fa_thr(streams, k):
    tot = sum(fa_curve(st[0], st[1]) for st in streams) / len(streams)
    return GRID[np.where(tot <= k)[0][0]]


def descriptor(score):
    s = np.sort(score)[::-1]; top = np.pad(s[:10], (0, max(0, 10 - len(s))))
    qs = np.quantile(score, [0.5, 0.75, 0.9, 0.95, 0.99])
    return np.concatenate([top, qs, [score.mean(), score.std(), (score > 0.5).mean(), (score > 0.9).mean(), np.log(len(score) + 1)]])


def top20(score): return float(np.sort(score)[::-1][:20].mean())


class ConstantQuantile:
    def __init__(self, c): self.c = c
    def predict(self, D): return np.full(len(D), self.c)


def fit_q(D, tau, delta, folds=5, seed=0):
    tau = np.minimum(np.asarray(tau, float), 1.001); a = 1 - delta
    make = lambda: GradientBoostingRegressor(loss="quantile", alpha=a, n_estimators=100, max_depth=2, learning_rate=0.05,
                                             subsample=0.8, min_samples_leaf=5, random_state=seed)
    pin = lambda y, q: float(np.mean(np.maximum(a * (y - q), (a - 1) * (y - q))))
    idx = np.random.default_rng(seed).permutation(len(tau)); lm = lc = 0.0
    for p in np.array_split(idx, folds):
        tr = np.setdiff1d(idx, p)
        lm += pin(tau[p], make().fit(D[tr], tau[tr]).predict(D[p])); lc += pin(tau[p], np.quantile(tau[tr], a))
    return make().fit(D, tau) if lm < lc else ConstantQuantile(np.quantile(tau, a))


def apass_thresholds(q, D_cal, tau_cal, D_test, delta):
    r_s = np.sort(np.minimum(tau_cal, 1.001) - q.predict(D_cal)); n = len(r_s); r = math.ceil((1 - delta) * (n + 1))
    if r > n: return np.full(len(D_test), np.inf)
    t = q.predict(D_test) + r_s[r - 1]
    return GRID[np.minimum(np.searchsorted(GRID, t, side="left"), len(GRID) - 1)]


def measure(st, t):
    s, e, ac, ref = st[0], st[1], st[2], st[3]
    acc = np.flatnonzero(s >= t)
    if len(acc) == 0: return 0, 0, np.nan
    j = acc[np.argmax(s[acc])]
    if not np.isfinite(ac[j]) or not np.isfinite(ref[j]): return 1, 1, np.nan
    return 1, 0, abs(ac[j] - ref[j]) / ref[j]


def evaluate_split(fit, cal, test, k, delta, alpha, rng):
    pool = fit + cal; nT = len(test)
    taus_pool = np.array([env_tau(fa_curve(st[0], st[1]), k) for st in pool])
    taus_cal = np.array([env_tau(fa_curve(st[0], st[1]), k) for st in cal])
    taus_fit = np.array([env_tau(fa_curve(st[0], st[1]), k) for st in fit])
    thr = {"Top-1 always": np.full(nT, -1.0), "Softmax>0.9": np.full(nT, 0.9),
           "Pooled-rate": np.full(nT, pooled_fa_thr(pool, k)),
           "PASS": np.full(nT, pass_thr(taus_pool, delta)), "PASS-R": np.full(nT, pass_thr(taus_pool, delta, rng)),
           "PASS-PAC": np.full(nT, pass_pac_thr(taus_pool, delta, alpha))}
    q = fit_q(np.stack([descriptor(st[0]) for st in fit]), taus_fit, delta)
    thr["A-PASS"] = apass_thresholds(q, np.stack([descriptor(st[0]) for st in cal]), taus_cal,
                                     np.stack([descriptor(st[0]) for st in test]), delta)
    g_fit = [top20(st[0]) for st in fit]
    for ng, nm in [(3, "PASS-G3"), (2, "PASS-G2")]:
        ed = np.quantile(g_fit, np.linspace(0, 1, ng + 1)[1:-1])
        gc = np.searchsorted(ed, [top20(st[0]) for st in cal], side="right")
        gt = np.searchsorted(ed, [top20(st[0]) for st in test], side="right")
        th = {g: (pass_thr(taus_cal[gc == g], delta) if (gc == g).any() else np.inf) for g in np.unique(gt)}
        thr[nm] = np.array([th[g] for g in gt])
    thr["Oracle"] = np.array([env_tau(fa_curve(st[0], st[1]), k) for st in test])
    tert = np.searchsorted(np.quantile(g_fit, [1 / 3, 2 / 3]), [top20(st[0]) for st in test], side="right")
    has_ref = np.array([np.isfinite(st[3]).any() for st in test])
    res = {}
    for mth, T in thr.items():
        fa = np.array([int(((st[0] >= t) & (st[1] == 1)).sum()) for st, t in zip(test, T)])
        mres = np.array([measure(st, t) for st, t in zip(test, T)], dtype=float)
        served, wrong, rel = mres[:, 0], mres[:, 1], mres[:, 2]
        m = dict(violation=float((fa > k).mean()), served=float(served.mean()), wrong_frame=float(wrong.mean()))
        ok_rel = np.isfinite(rel)
        m["med_abs_err_pct"] = float(np.median(rel[ok_rel]) * 100) if ok_rel.any() else np.nan
        for tol in CFG["TOLS"]:
            unsafe = (wrong == 1) | (ok_rel & (np.nan_to_num(rel) > tol))
            good = (served == 1) & ~unsafe
            tg = int(tol * 100)
            m[f"unsafe_{tg}"] = float(unsafe.mean())
            m[f"unsafe_given_served_{tg}"] = float(unsafe[served == 1].mean()) if served.any() else 0.0
            m[f"good_{tg}"] = float(good[has_ref].mean()) if has_ref.any() else np.nan
            for b, nm in enumerate(["low", "mid", "high"]):
                sel = tert == b
                m[f"unsafe_{tg}_{nm}"] = float(unsafe[sel].mean()) if sel.any() else np.nan
        res[mth] = m
    return res


class Head(nn.Module):
    def __init__(self, d):
        super().__init__(); self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))
    def forward(self, x): return self.net(x)


def train_head(F_list, Y_list, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    Xs = [torch.tensor(f.astype(np.float32)) for f in F_list]; Ys = [torch.tensor((y == 1).astype(np.float32)) for y in Y_list]
    h = Head(Xs[0].shape[1]).to(DEV); opt = torch.optim.AdamW(h.parameters(), lr=1e-3, weight_decay=1e-2)
    pos = sum(float(y.sum()) for y in Ys); tot = sum(len(y) for y in Ys)
    pw = torch.tensor(max(1.0, (tot - pos) / max(pos, 1)) ** 0.5, device=DEV)
    for _ in range(CFG["HEAD_STEPS"]):
        idx = rng.choice(len(Xs), min(CFG["HEAD_SCANS_PER_BATCH"], len(Xs)), replace=False)
        loss = sum(F.binary_cross_entropy_with_logits(h(Xs[i].to(DEV))[:, 0], Ys[i].to(DEV), pos_weight=pw) for i in idx) / len(idx)
        opt.zero_grad(); loss.backward(); opt.step()
    h.eval(); return h


def scores(h, F_list):
    with torch.no_grad():
        return [torch.sigmoid(h(torch.tensor(f.astype(np.float32), device=DEV))[:, 0]).float().cpu().numpy() for f in F_list]


from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score

TOL_MEAS = 0.10


def meas_tau(st, tol=TOL_MEAS):
    s, ac, ref = st[0], st[2], st[3]
    j = int(np.argmax(s))
    if np.isfinite(ac[j]) and np.isfinite(ref[j]) and abs(ac[j] - ref[j]) / ref[j] <= tol:
        return GRID[0]
    return GRID[min(np.searchsorted(GRID, s[j], side="right"), len(GRID) - 1)]


def feats_shift(st):
    s = st[0]; return np.array([top20(s), s.mean(), (s > 0.5).mean(), np.quantile(s, 0.99)])


def shift_weights(cal, test):
    X = np.stack([feats_shift(st) for st in cal + test]); y = np.r_[np.zeros(len(cal)), np.ones(len(test))]
    mu, sd = X.mean(0), X.std(0) + 1e-9; X = (X - mu) / sd
    clf = LogisticRegression(C=1.0, max_iter=1000)
    try:
        p_cv = cross_val_predict(clf, X, y, cv=5, method="predict_proba")[:, 1]; auc = roc_auc_score(y, p_cv)
    except Exception:
        auc = np.nan
    p = np.clip(clf.fit(X, y).predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    w = p / (1 - p) * (len(cal) / len(test))
    return np.minimum(w[: len(cal)], 1e4), np.minimum(w[len(cal):], 1e4), auc


def wpass_thr(taus, w_cal, w_test, delta):
    o = np.argsort(taus); t = taus[o]; w = w_cal[o]; cw = np.cumsum(w); out = np.empty(len(w_test))
    for j, wt in enumerate(w_test):
        idx = np.searchsorted(cw / (cw[-1] + wt), 1 - delta - 1e-12)
        out[j] = t[idx] if idx < len(t) else np.inf
    return out


def group_thr(cal_scores, taus_cal, test_scores, delta, ng=3, edges_from=None):
    ref = edges_from if edges_from is not None else cal_scores + test_scores
    ed = np.quantile(ref, np.linspace(0, 1, ng + 1)[1:-1])
    gc = np.searchsorted(ed, cal_scores, side="right"); gt = np.searchsorted(ed, test_scores, side="right")
    th = {g: (pass_thr(taus_cal[gc == g], delta) if (gc == g).any() else np.inf) for g in np.unique(gt)}
    return np.array([th[g] for g in gt])


def outcomes(test, T, k=None):
    res = {}
    if k is not None:
        fa = np.array([int(((st[0] >= t) & (st[1] == 1)).sum()) for st, t in zip(test, T)])
        hit = np.array([bool(((st[0] >= t) & (st[1] == 0)).any()) for st, t in zip(test, T)])
        res.update(violation=float((fa > k).mean()), yield_=float(hit.mean()))
    m = np.array([measure(st, t) for st, t in zip(test, T)], dtype=float)
    served, wrong, rel = m[:, 0], m[:, 1], m[:, 2]
    unsafe = (wrong == 1) | (np.isfinite(rel) & (np.nan_to_num(rel) > TOL_MEAS))
    res.update(served=float(served.mean()), unsafe_10=float(unsafe.mean()),
               good_10=float(((served == 1) & ~unsafe).mean()))
    return res, unsafe


def subset_stream(st, sweeps, sweep_idx):
    keep = np.isin(sweep_idx, sweeps)
    return tuple(a[keep] for a in st)


def run_shift_split(streams, sw_idx, scen, k, delta, r2, loss):
    n = len(streams); z = np.array([top20(st[0]) for st in streams]); z = (z - z.mean()) / (z.std() + 1e-9)
    if scen == "none":
        p = r2.permutation(n); cal_i, test_i = p[: n // 2], p[n // 2:]
    elif scen == "score-soft":
        to_cal = r2.random(n) < 1 / (1 + np.exp(1.5 * z)); cal_i, test_i = np.flatnonzero(to_cal), np.flatnonzero(~to_cal)
    elif scen == "score-hard":
        o = np.argsort(z); c, t = o[: 2 * n // 3], o[2 * n // 3:]
        cal_i = r2.choice(c, int(0.8 * len(c)), replace=False); test_i = r2.choice(t, int(0.8 * len(t)), replace=False)
    elif scen in ("sweep", "sweep-same"):
        p = r2.permutation(n); cal_i, test_i = p[: n // 2], p[n // 2:]
    cal = [streams[i] for i in cal_i]; test = [streams[i] for i in test_i]
    if scen == "sweep":
        cal = [subset_stream(st, [0, 1, 2], sw_idx[i]) for st, i in zip(cal, cal_i)]
        test = [subset_stream(st, [3, 4, 5], sw_idx[i]) for st, i in zip(test, test_i)]
    elif scen == "sweep-same":
        cal = [subset_stream(st, [0, 1, 2], sw_idx[i]) for st, i in zip(cal, cal_i)]
        test = [subset_stream(st, [0, 1, 2], sw_idx[i]) for st, i in zip(test, test_i)]
    tau_f = (lambda st: env_tau(fa_curve(st[0], st[1]), k)) if loss == "frame" else meas_tau
    taus_cal = np.array([tau_f(st) for st in cal]); nT = len(test)
    w_cal, w_test, auc = shift_weights(cal, test)
    mw_p = mannwhitneyu([top20(st[0]) for st in cal], [top20(st[0]) for st in test]).pvalue
    thr = {"PASS": np.full(nT, pass_thr(taus_cal, delta)),
           "W-PASS": wpass_thr(taus_cal, w_cal, w_test, delta),
           "PASS-G3": group_thr([top20(st[0]) for st in cal], taus_cal, [top20(st[0]) for st in test], delta),
           "Oracle": np.array([tau_f(st) for st in test])}
    out = {}
    for mth, T in thr.items():
        res, unsafe = outcomes(test, T, k if loss == "frame" else None)
        if loss == "meas":
            res["violation"] = res["unsafe_10"]
        res.update(auc=auc, flagged=float(mw_p < 0.05), n_cal=len(cal), n_test=nT)
        out[mth] = res
    return out


def run_mlpass_split(fit, cal, test, delta, alpha, rng):
    taus_m = np.array([meas_tau(st) for st in fit + cal]); taus_m_cal = np.array([meas_tau(st) for st in cal])
    nT = len(test); g_fit = [top20(st[0]) for st in fit]
    thr = {"Top-1 always": np.full(nT, -1.0), "Softmax>0.9": np.full(nT, 0.9),
           "PASS frame k=0": np.full(nT, pass_thr(np.array([env_tau(fa_curve(st[0], st[1]), 0) for st in fit + cal]), delta)),
           "ML-PASS": np.full(nT, pass_thr(taus_m, delta)), "ML-PASS-PAC": np.full(nT, pass_pac_thr(taus_m, delta, alpha)),
           "ML-PASS-G3": group_thr([top20(st[0]) for st in cal], taus_m_cal, [top20(st[0]) for st in test], delta, edges_from=g_fit),
           "Oracle": np.array([meas_tau(st) for st in test])}
    tert = np.searchsorted(np.quantile(g_fit, [1 / 3, 2 / 3]), [top20(st[0]) for st in test], side="right")
    out = {}
    for mth, T in thr.items():
        res, unsafe = outcomes(test, T)
        for b, nm in enumerate(["low", "mid", "high"]):
            res[f"unsafe_10_{nm}"] = float(unsafe[tert == b].mean()) if (tert == b).any() else np.nan
        out[mth] = res
    return out


SCEN = ["none", "score-soft", "score-hard", "sweep-same", "sweep"]
shift_rows, ml_rows = [], []; n = len(CASES); t0 = time.time()
for split in range(CFG["TRAIN_SPLITS"]):
    rng = np.random.default_rng(1000 + split); perm = rng.permutation(n); tr, rest = perm[: n // 2], perm[n // 2:]
    h = train_head([FEATS[i] for i in tr], [LABELS[i] for i in tr], seed=split)
    S = scores(h, [FEATS[i] for i in rest]); sw_idx = [SWEEP[i] for i in rest]
    for var in ["strict", "lenient"]:
        streams = [(sc, ((LABELS[i] == 0) if var == "lenient" else (LABELS[i] != 1)).astype(int), AC[i], REF[i])
                   for sc, i in zip(S, rest)]
        for rs in range(CFG["EVAL_RESPLITS"]):
            r2 = np.random.default_rng(10_000 * split + rs)
            for scen in SCEN:
                for loss, k in [("frame", 0), ("frame", 2), ("meas", None)]:
                    if loss == "meas" and var == "strict":
                        continue
                    for mth, m in run_shift_split(streams, sw_idx, scen, k, CFG["DELTA"], np.random.default_rng(r2.integers(1 << 30)), loss).items():
                        shift_rows.append(dict(variant=var if loss == "frame" else "measurement", loss=loss, k=k if k is not None else -1,
                                               scenario=scen, split=split, resplit=rs, method=mth, **m))
            if var == "lenient":
                p2 = r2.permutation(len(streams)); t3 = len(streams) // 3
                fit = [streams[i] for i in p2[:t3]]; cal = [streams[i] for i in p2[t3:2 * t3]]; test = [streams[i] for i in p2[2 * t3:]]
                for delta in [0.10, 0.05]:
                    for mth, m in run_mlpass_split(fit, cal, test, delta, CFG["ALPHA"], r2).items():
                        ml_rows.append(dict(delta=delta, split=split, resplit=rs, method=mth, **m))
    print(f"split {split} done, {(time.time() - t0) / 60:.1f} min", flush=True)

SH = pd.DataFrame(shift_rows); SH.to_csv(os.path.join(CFG["OUT"], "shift_raw.csv"), index=False)
ML = pd.DataFrame(ml_rows); ML.to_csv(os.path.join(CFG["OUT"], "mlpass_raw.csv"), index=False)


def summarize(df, keys, metrics, name):
    ps = df.groupby(keys + ["split"])[metrics].mean(); g = ps.groupby(keys)
    mean, sd, ns = g.mean(), g.std(), g.size(); half = sd.mul(2.776 / np.sqrt(ns), axis=0)
    out = pd.concat({"mean": mean, "lo": mean - half, "hi": mean + half}, axis=1)
    out.to_csv(os.path.join(CFG["OUT"], name)); return mean, out


pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
mS, sS = summarize(SH, ["variant", "k", "scenario", "method"],
                   ["violation", "yield_", "served", "unsafe_10", "good_10", "auc", "flagged", "n_cal", "n_test"], "shift_summary.csv")
print("\n=== (A) Shift test. violation = share of test patients breaking the budget (target <= 0.10); "
      "for the measurement loss it is the unsafe-AC rate. auc / flagged: label-free shift diagnostic ===")
print(mS.round(3).to_string())
print("\n=== (A) 95% intervals over training splits: violation ===")
print(sS.loc[:, [("mean", "violation"), ("lo", "violation"), ("hi", "violation")]].round(3).to_string())
mM, sM = summarize(ML, ["delta", "method"], ["served", "unsafe_10", "good_10", "unsafe_10_low", "unsafe_10_mid", "unsafe_10_high"],
                   "mlpass_summary.csv")
print("\n=== (B) Guarantee on the measurement itself (unsafe = non-abdomen frame or AC error > 10%) ===")
print(mM.round(3).to_string())
print("\n=== (B) 95% intervals: unsafe_10 and good_10 ===")
print(sM.loc[:, [(s, c) for s in ("mean", "lo", "hi") for c in ("unsafe_10", "good_10")]].round(3).to_string())
print("\nAll outputs in", CFG["OUT"])
