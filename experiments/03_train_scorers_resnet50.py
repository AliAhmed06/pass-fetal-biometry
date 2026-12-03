import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm", "SimpleITK", "remotezip"], check=False)

import os, glob, math, time, shutil, tempfile, struct, zlib, io, warnings
import numpy as np, pandas as pd, cv2, requests
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import beta as beta_dist
from sklearn.ensemble import GradientBoostingRegressor
warnings.filterwarnings("ignore")

CFG = dict(
    OUT="/kaggle/working/pass_out", TMP="/tmp/pass_tmp",
    ACOUSLIC_URL="https://zenodo.org/records/12697994/files/acouslic-ai-train-set.zip?download=1",
    FRAME_STRIDE=2, N_SWEEPS=6, IMG=224, N_ACOUSLIC=300,
    ARCHS={"E2E-ConvNeXt-T": ("convnext_tiny", 3, 1e-4, "convnext_tiny"),
           "ResNet-50 (A3-style)": ("resnet50", 3, 1e-4, "resnet50"),
           "ResNet-50 (A3-style, 10 ep)": ("resnet50", 10, 3e-4, "resnet50_ep10")},
    NEG_PER_POS=6, BATCH=48, WD=0.05,
    DELTA=0.1, ALPHA=0.1, K_LIST=[0, 1, 2, 5], TOLS=[0.05, 0.10],
    TRAIN_SPLITS=5, EVAL_RESPLITS=40, HEAD_STEPS=600, HEAD_SCANS_PER_BATCH=16,
    MAX_HOURS_BEFORE_TRAINING=6.0, SEED=0,
)
TOL_MEAS = 0.10
os.makedirs(CFG["OUT"], exist_ok=True); os.makedirs(CFG["TMP"], exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T_START = time.time(); SESSION = requests.Session()
print("device:", DEV)

GRID = np.concatenate([np.linspace(0, 1, 1001), [np.inf]])


def find_input(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else None


def cached(name):
    p = os.path.join(CFG["OUT"], name)
    if not os.path.exists(p) and find_input(name):
        shutil.copy(find_input(name), p); print("using cached", name)
    return p if os.path.exists(p) else None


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
    taus_m = np.array([meas_tau(st) for st in pool]); taus_m_cal = np.array([meas_tau(st) for st in cal])
    thr["ML-PASS"] = np.full(nT, pass_thr(taus_m, delta))
    thr["ML-PASS-G3"] = group_thr([top20(st[0]) for st in cal], taus_m_cal, [top20(st[0]) for st in test], delta, edges_from=g_fit)
    thr["Oracle"] = np.array([env_tau(fa_curve(st[0], st[1]), k) for st in test])
    tert = np.searchsorted(np.quantile(g_fit, [1 / 3, 2 / 3]), [top20(st[0]) for st in test], side="right")
    has_ref = np.array([np.isfinite(st[3]).any() for st in test])
    res = {}
    for mth, T in thr.items():
        fa = np.array([int(((st[0] >= t) & (st[1] == 1)).sum()) for st, t in zip(test, T)])
        hit = np.array([bool(((st[0] >= t) & (st[1] == 0)).any()) for st, t in zip(test, T)])
        mres = np.array([measure(st, t) for st, t in zip(test, T)], dtype=float)
        served, wrong, rel = mres[:, 0], mres[:, 1], mres[:, 2]
        m = dict(violation=float((fa > k).mean()), yield_=float(hit.mean()), served=float(served.mean()),
                 wrong_frame=float(wrong.mean()))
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


def meas_tau(st, tol=TOL_MEAS):
    s, ac, ref = st[0], st[2], st[3]
    j = int(np.argmax(s))
    if np.isfinite(ac[j]) and np.isfinite(ref[j]) and abs(ac[j] - ref[j]) / ref[j] <= tol:
        return GRID[0]
    return GRID[min(np.searchsorted(GRID, s[j], side="right"), len(GRID) - 1)]


def group_thr(cal_scores, taus_cal, test_scores, delta, ng=3, edges_from=None):
    ref = edges_from if edges_from is not None else cal_scores + test_scores
    ed = np.quantile(ref, np.linspace(0, 1, ng + 1)[1:-1])
    gc = np.searchsorted(ed, cal_scores, side="right"); gt = np.searchsorted(ed, test_scores, side="right")
    th = {g: (pass_thr(taus_cal[gc == g], delta) if (gc == g).any() else np.inf) for g in np.unique(gt)}
    return np.array([th[g] for g in gt])


FRAME_DIR = os.path.join(CFG["OUT"], "frames224"); os.makedirs(FRAME_DIR, exist_ok=True)


def frame_path(cid, kind):
    name = f"{cid}.npy" if kind == "img" else f"{cid}_meta.npz"
    p = os.path.join(FRAME_DIR, name)
    if os.path.exists(p): return p
    hits = glob.glob(f"/kaggle/input/**/frames224/{name}", recursive=True)
    return hits[0] if hits else None


def build_frame_cache():
    ref_p = cached("acouslic_reference.csv")
    url = CFG["ACOUSLIC_URL"]; infos = None
    def index():
        nonlocal infos
        if infos is None: infos = zip_index(url)
        return infos
    if ref_p is None:
        csvs = [i for i in index() if i.filename.lower().endswith("fetal_abdominal_circumferences_per_sweep.csv")]
        pd.read_csv(io.BytesIO(read_zip_member(url, csvs[0]))).to_csv(os.path.join(CFG["OUT"], "acouslic_reference.csv"), index=False)
    cases_p = cached("acouslic_cases.txt")
    if cases_p is None:
        imgs = sorted((i for i in index() if i.filename.lower().endswith(".mha") and "mask" not in i.filename.lower()),
                      key=lambda i: i.filename)[: CFG["N_ACOUSLIC"]]
        open(os.path.join(CFG["OUT"], "acouslic_cases.txt"), "w").write("\n".join(os.path.basename(i.filename)[:-4] for i in imgs))
    cases = open(cached("acouslic_cases.txt")).read().split()
    todo = [c for c in cases if not (frame_path(c, "img") and frame_path(c, "meta"))]
    print(f"frame cache: {len(cases) - len(todo)}/{len(cases)} cases present")
    if todo:
        import SimpleITK as sitk
        mha = {os.path.basename(i.filename)[:-4] + ("|m" if "mask" in i.filename.lower() else "|i"): i
               for i in index() if i.filename.lower().endswith(".mha")}
        t0 = time.time()
        for ci, cid in enumerate(todo):
            d = tempfile.mkdtemp(dir=CFG["TMP"])
            try:
                ip, mp = os.path.join(d, "i.mha"), os.path.join(d, "m.mha")
                open(ip, "wb").write(read_zip_member(url, mha[cid + "|i"])); open(mp, "wb").write(read_zip_member(url, mha[cid + "|m"]))
                vol = sitk.GetArrayFromImage(sitk.ReadImage(ip)); mimg = sitk.ReadImage(mp)
                msk = sitk.GetArrayFromImage(mimg); sp = mimg.GetSpacing()
            except Exception as ex:
                print(f"  {cid} skipped: {ex!r}"); continue
            finally:
                shutil.rmtree(d, ignore_errors=True)
            if vol.dtype != np.uint8:
                vol = (255 * (vol - vol.min()) / max(vol.max() - vol.min(), 1)).astype(np.uint8)
            ac, sw = frame_acs(msk, sp)
            keep = msk[:: CFG["FRAME_STRIDE"]].reshape(len(ac), -1)
            lab = np.where((keep == 1).any(1), 1, np.where((keep == 2).any(1), 2, 0)).astype(np.int8)
            fr = np.stack([cv2.resize(v, (CFG["IMG"], CFG["IMG"]), interpolation=cv2.INTER_AREA) for v in vol[:: CFG["FRAME_STRIDE"]]])
            np.save(os.path.join(FRAME_DIR, f"{cid}.npy"), fr)
            np.savez(os.path.join(FRAME_DIR, f"{cid}_meta.npz"), labels=lab, ac=ac, sweep=sw)
            print(f"  {ci + 1}/{len(todo)} {cid}: optimal {int((lab == 1).sum())}, suboptimal {int((lab == 2).sum())}, "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
    return cases


CASES = build_frame_cache()
CASES = [c for c in CASES if frame_path(c, "img") and frame_path(c, "meta")]
print(f"{len(CASES)} cases in the frame cache")
hours = (time.time() - T_START) / 3600
if hours > CFG["MAX_HOURS_BEFORE_TRAINING"]:
    raise SystemExit(f"Phase 1 took {hours:.1f} h. Save this version, attach its output via 'Add data', and run again "
                     "(phase 1 will be skipped).")

META = [np.load(frame_path(c, "meta")) for c in CASES]
LABELS = [m["labels"] for m in META]; AC = [m["ac"] for m in META]; SWEEP = [m["sweep"] for m in META]
REFDF = pd.read_csv(cached("acouslic_reference.csv"))
FRAMES = [np.load(frame_path(c, "img"), mmap_mode="r") for c in CASES]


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


import timm
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_input(batch_uint8, train=False):
    x = torch.from_numpy(np.ascontiguousarray(batch_uint8)).float().div(255.).unsqueeze(1).to(DEV)
    if train:
        flip = torch.rand(len(x), device=DEV) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
        g = (0.8 + 0.4 * torch.rand(len(x), 1, 1, 1, device=DEV)); b = 0.1 * (torch.rand(len(x), 1, 1, 1, device=DEV) - 0.5)
        x = (x * g + b).clamp(0, 1)
    return (x.repeat(1, 3, 1, 1) - MEAN.to(DEV)) / STD.to(DEV)


def train_cnn(arch, train_idx, seed, epochs, lr):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = timm.create_model(arch, pretrained=True, num_classes=3).to(DEV)
    pos = [(i, j) for i in train_idx for j in np.flatnonzero(LABELS[i] > 0)]
    neg_all = [(i, j) for i in train_idx for j in np.flatnonzero(LABELS[i] == 0)]
    cls_counts = np.bincount([LABELS[i][j] for i, j in pos], minlength=3); n_neg = min(len(neg_all), CFG["NEG_PER_POS"] * len(pos))
    cls_counts[0] = n_neg
    w = torch.tensor((cls_counts.sum() / np.maximum(cls_counts, 1)) ** 0.5, dtype=torch.float32, device=DEV); w = w / w.mean()
    steps = epochs * math.ceil((len(pos) + n_neg) / CFG["BATCH"])
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=CFG["WD"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=DEV == "cuda"); m.train(); step = 0
    for ep in range(epochs):
        sel = pos + [neg_all[t] for t in rng.choice(len(neg_all), n_neg, replace=False)]
        order = rng.permutation(len(sel))
        for b0 in range(0, len(order), CFG["BATCH"]):
            idx = [sel[t] for t in order[b0: b0 + CFG["BATCH"]]]
            xb = np.stack([FRAMES[i][j] for i, j in idx]); yb = torch.tensor([int(LABELS[i][j]) for i, j in idx], device=DEV)
            yb = torch.where(yb == 1, torch.full_like(yb, 2), torch.where(yb == 2, torch.ones_like(yb), yb))
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                loss = F.cross_entropy(m(to_input(xb, train=True)), yb, weight=w)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); step += 1
        print(f"    {arch} epoch {ep + 1}/{epochs} loss {loss.item():.3f}", flush=True)
    m.eval(); return m


def infer_cnn(m, idx):
    out = []
    with torch.no_grad(), torch.autocast(DEV, enabled=DEV == "cuda"):
        for i in idx:
            fr = FRAMES[i]
            p = [torch.softmax(m(to_input(np.asarray(fr[b: b + 128]))).float(), 1).cpu().numpy() for b in range(0, len(fr), 128)]
            out.append(np.concatenate(p))
    return out


FEAT_P = cached("acouslic_features.npz")
FEATS = None
if FEAT_P:
    Z = np.load(FEAT_P, allow_pickle=True); fid = [str(c) for c in Z["case_ids"]]
    if set(CASES) <= set(fid):
        pos_of = {c: k for k, c in enumerate(fid)}
        F_ALL = Z["f_fpdb_ft"]
        FEATS = [np.array(F_ALL[pos_of[c]], dtype=np.float16, copy=True) for c in CASES]
        del F_ALL
        print("frozen-feature scorer included", flush=True)
    else:
        print("acouslic_features.npz case ids do not match the frame cache: frozen scorer skipped", flush=True)
    del Z
    import gc; gc.collect()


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


def head_probs(h, idx):
    with torch.no_grad():
        out = []
        for i in idx:
            p = torch.sigmoid(h(torch.tensor(FEATS[i].astype(np.float32), device=DEV))[:, 0]).float().cpu().numpy()
            out.append(np.stack([1 - p, np.zeros_like(p), p], 1))
        return out


def a3_rule(st, k):
    P = st[4]; cls = P.argmax(1)
    if (cls == 2).any():
        c = np.flatnonzero(cls == 2); j = c[np.argmax(P[c, 2])]
    elif (cls == 1).any():
        c = np.flatnonzero(cls == 1); j = c[np.argmax(P[c, 1])]
    else:
        return dict(fa=0, hit=0, served=0, wrong=0, rel=np.nan)
    ac, ref = st[2][j], st[3][j]
    bad = not (np.isfinite(ac) and np.isfinite(ref))
    return dict(fa=int(st[1][j] == 1), hit=int(st[1][j] == 0), served=1, wrong=int(bad),
                rel=np.nan if bad else abs(ac - ref) / ref)


def a3_metrics(test, k, tert):
    r = [a3_rule(st, k) for st in test]
    fa = np.array([x["fa"] for x in r]); served = np.array([x["served"] for x in r]); wrong = np.array([x["wrong"] for x in r])
    rel = np.array([x["rel"] for x in r], dtype=float); ok = np.isfinite(rel)
    m = dict(violation=float((fa > k).mean()), yield_=float(np.mean([x["hit"] for x in r])), served=float(served.mean()),
             wrong_frame=float(wrong.mean()), med_abs_err_pct=float(np.median(rel[ok]) * 100) if ok.any() else np.nan)
    for tol in CFG["TOLS"]:
        unsafe = (wrong == 1) | (ok & (np.nan_to_num(rel) > tol)); tg = int(tol * 100)
        m[f"unsafe_{tg}"] = float(unsafe.mean()); m[f"good_{tg}"] = float(((served == 1) & ~unsafe).mean())
        m[f"unsafe_given_served_{tg}"] = float(unsafe[served == 1].mean()) if served.any() else 0.0
        for b, nm in enumerate(["low", "mid", "high"]):
            m[f"unsafe_{tg}_{nm}"] = float(unsafe[tert == b].mean()) if (tert == b).any() else np.nan
    return m


n = len(CASES); rows = []; t0 = time.time()
PROB_DIR = os.path.join(CFG["OUT"], "e2e_probs"); os.makedirs(PROB_DIR, exist_ok=True)
for split in range(CFG["TRAIN_SPLITS"]):
    rng = np.random.default_rng(1000 + split); perm = rng.permutation(n); tr, rest = perm[: n // 2], perm[n // 2:]
    scorers = {}
    for name, (arch, epochs, lr, tag) in CFG["ARCHS"].items():
        pf = os.path.join(PROB_DIR, f"{tag}_split{split}.npz")
        pin = glob.glob(f"/kaggle/input/**/e2e_probs/{tag}_split{split}.npz", recursive=True)
        if not os.path.exists(pf) and pin: shutil.copy(pin[0], pf)
        if os.path.exists(pf):
            z = np.load(pf, allow_pickle=True); probs = list(z["probs"]); print(f"split {split}: {name} loaded from cache", flush=True)
        else:
            print(f"split {split}: training {name}", flush=True)
            m = train_cnn(arch, tr, seed=split, epochs=epochs, lr=lr); probs = infer_cnn(m, rest); del m; torch.cuda.empty_cache()
            np.savez(pf, probs=np.array(probs + [None], dtype=object)[:-1], rest=rest)
        scorers[name] = probs
    if FEATS is not None:
        scorers["Frozen ConvNeXt-T + head"] = head_probs(train_head([FEATS[i] for i in tr], [LABELS[i] for i in tr], seed=split), rest)
    for name, probs in scorers.items():
        for var in ["strict", "lenient"]:
            streams = []
            for P, i in zip(probs, rest):
                y = LABELS[i]; s = P[:, 2] if (var == "strict" or name.startswith("Frozen")) else P[:, 2] + P[:, 1]
                err = (y == 0).astype(int) if var == "lenient" else (y != 1).astype(int)
                streams.append((np.clip(s, 0, 1), err, AC[i], REF[i], P))
            for k in CFG["K_LIST"]:
                for rs in range(CFG["EVAL_RESPLITS"]):
                    r2 = np.random.default_rng(10_000 * split + rs); p2 = r2.permutation(len(streams)); t3 = len(streams) // 3
                    fit = [streams[i] for i in p2[:t3]]; cal = [streams[i] for i in p2[t3:2 * t3]]; test = [streams[i] for i in p2[2 * t3:]]
                    res = evaluate_split(fit, cal, test, k, CFG["DELTA"], CFG["ALPHA"], r2)
                    if not name.startswith("Frozen"):
                        tert = np.searchsorted(np.quantile([top20(st[0]) for st in fit], [1 / 3, 2 / 3]),
                                               [top20(st[0]) for st in test], side="right")
                        res["A3 rule"] = a3_metrics(test, k, tert)
                    for mth, mm in res.items():
                        rows.append(dict(scorer=name, variant=var, k=k, split=split, resplit=rs, method=mth, **mm))
    print(f"split {split} done, {(time.time() - t0) / 60:.1f} min", flush=True)

res = pd.DataFrame(rows); res.to_csv(os.path.join(CFG["OUT"], "e2e_raw.csv"), index=False)
metrics = [c for c in res.columns if c not in ("scorer", "variant", "k", "split", "resplit", "method")]
ps = res.groupby(["scorer", "variant", "k", "method", "split"])[metrics].mean(); g = ps.groupby(["scorer", "variant", "k", "method"])
mean, sd, ns = g.mean(), g.std(), g.size(); half = sd.mul(2.776 / np.sqrt(ns), axis=0)
summ = pd.concat({"mean": mean, "lo": mean - half, "hi": mean + half}, axis=1); summ.to_csv(os.path.join(CFG["OUT"], "e2e_summary.csv"))
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 1000)
print("\n=== Frame-level oracle yield by scorer (how much any threshold could serve) ===")
print(mean.xs("Oracle", level="method")["yield_"].unstack("k").round(3).to_string())
print("\n=== Main metrics, k = 0 and 2 ===")
cols = ["violation", "yield_", "served", "wrong_frame", "unsafe_10", "good_10", "unsafe_10_low", "unsafe_10_mid", "unsafe_10_high"]
print(mean[cols][mean.index.get_level_values("k").isin([0, 2])].round(3).to_string())
print("\nAll outputs in", CFG["OUT"])
