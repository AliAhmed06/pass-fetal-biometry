import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch", "timm", "SimpleITK", "remotezip", "scikit-learn"], check=False)

import os, glob, math, time, shutil, tempfile, struct, zlib, io, warnings
import numpy as np, pandas as pd, cv2, requests
import torch, torch.nn as nn, torch.nn.functional as F
from scipy import stats
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")

CFG = dict(
    OUT="/kaggle/working/pass_out", TMP="/tmp/pass_tmp",
    ACOUSLIC_URL="https://zenodo.org/records/12697994/files/acouslic-ai-train-set.zip?download=1",
    FRAME_STRIDE=2, N_SWEEPS=6, IMG=224, DELTA=0.1, TRAIN_SPLITS=5, EVAL_RESPLITS=40,
    SEG_EPOCHS=12, SEG_BATCH=32, MIN_MASK_PX=50, SEED=0,
    N_ACOUSLIC=300, ALPHA=0.1, SN_EPOCHS=5, SN_LR=3e-4, NEG_PER_POS=6, BATCH=48, WD=0.05,
)
TOL = 0.10
os.makedirs(CFG["OUT"], exist_ok=True); os.makedirs(CFG["TMP"], exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SESSION = requests.Session(); print("device:", DEV)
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


_FRAME_INDEX = None


def frame_path(cid, kind):
    global _FRAME_INDEX
    name = f"{cid}.npy" if kind == "img" else f"{cid}_meta.npz"
    p = os.path.join(FRAME_DIR, name)
    if os.path.exists(p): return p
    if _FRAME_INDEX is None:
        _FRAME_INDEX = {}
        for root, _, files in os.walk("/kaggle/input", followlinks=True):
            if os.path.basename(root) == "frames224":
                for f in files: _FRAME_INDEX.setdefault(f, os.path.join(root, f))
        print(f"frame index: {len(_FRAME_INDEX)} cached frame files found in attached inputs", flush=True)
    return _FRAME_INDEX.get(name)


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


def top20(score): return float(np.sort(score)[::-1][:20].mean())

def frame_acs(msk, spacing):
    keep = msk[:: CFG["FRAME_STRIDE"]]
    out = np.full(len(keep), np.nan, np.float32)
    for j in np.flatnonzero(keep.reshape(len(keep), -1).any(1)):
        out[j] = ellipse_circumference_mm(keep[j] > 0, spacing[0], spacing[1])
    sweep = (np.arange(len(keep)) * CFG["FRAME_STRIDE"] * CFG["N_SWEEPS"]) // len(msk)
    return out, sweep.astype(np.int8)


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


def above(s): return GRID[min(np.searchsorted(GRID, s, side="right"), len(GRID) - 1)]
def tau_m(q, key): return GRID[0] if q[key][1] == 0 else above(q["smax"])


def unsafe_count_curve(s, u):
    return fa_curve(np.asarray(s), np.asarray(u))


def crc_thr(s, u, delta):
    n = len(s); ok = np.flatnonzero((unsafe_count_curve(s, u) + 1) / (n + 1) <= delta)
    return GRID[ok[0]] if len(ok) else np.inf


def pac_thr(tm, delta, alpha):
    tm = np.sort(tm); n = len(tm)
    r = next((r for r in range(1, n + 1) if stats.beta.sf(1 - delta, r, n + 1 - r) >= 1 - alpha), None)
    return np.inf if r is None else tm[r - 1]


def hb_pvalue(rhat, n, delta):
    a = min(rhat, delta)
    h1 = (a * math.log(a / delta) if a > 0 else 0.0) + (1 - a) * math.log((1 - a) / (1 - delta))
    return min(math.exp(-n * h1), math.e * stats.binom.cdf(math.ceil(n * rhat), n, delta))


def ltt_thr(s, u, delta, alpha):
    n = len(s); cnt = unsafe_count_curve(s, u); best = np.inf
    for k in range(len(GRID) - 1, -1, -1):
        if hb_pvalue(cnt[k] / n, n, delta) > alpha: break
        best = GRID[k]
    return best


def sgr_thr(s, u, served, r_star, alpha):
    s, u, served = map(np.asarray, (s, u, served)); order = np.sort(np.unique(s)); n = len(s)
    k_steps = max(1, math.ceil(math.log2(n))); a = alpha / k_steps
    def bound(t):
        acc = (s >= t) & (served == 1); m = int(acc.sum())
        if m == 0: return 0.0
        k = int(u[acc].sum()); return 1.0 if k >= m else float(stats.beta.ppf(1 - a, k + 1, m - k))
    lo, hi, best = 0, len(order) - 1, np.inf
    for _ in range(k_steps):
        if lo > hi: break
        mid = (lo + hi) // 2
        if bound(order[mid]) <= r_star: best, hi = order[mid], mid - 1
        else: lo = mid + 1
    return best


def platt_rule(s, u, delta):
    s, u = np.asarray(s), np.asarray(u)
    if u.min() == u.max(): return lambda x: GRID[0] if u.max() == 0 else np.inf
    lr = LogisticRegression(C=1e4).fit(s.reshape(-1, 1), u)
    return lambda x: x if lr.predict_proba([[x]])[0, 1] <= delta else np.inf


def group_thr(fit, cal, test, key, delta, gkey):
    ed = np.quantile([q[gkey] for q in fit], [1 / 3, 2 / 3])
    gc = np.searchsorted(ed, [q[gkey] for q in cal], side="right"); gt_ = np.searchsorted(ed, [q[gkey] for q in test], side="right")
    tm_cal = np.array([tau_m(q, key) for q in cal])
    tg = {g: (pass_thr(tm_cal[gc == g], delta) if (gc == g).any() else np.inf) for g in range(3)}
    return [tg[g] for g in gt_]


def thresholds(fit, cal, test, key, delta, alpha):
    pool = fit + cal
    s = [q["smax"] for q in pool]; u = [q[key][1] for q in pool]; sv = [q[key][0] for q in pool]
    tm = np.array([tau_m(q, key) for q in pool])
    platt = platt_rule(s, u, delta); N = len(test)
    return {
        "Top-1 always": [-1.0] * N,
        "Softmax>0.9": [0.9] * N,
        "Platt risk <= delta": [platt(q["smax"]) for q in test],
        "SGR (selective risk <= delta)": [sgr_thr(s, u, sv, delta, alpha)] * N,
        "CRC": [crc_thr(s, u, delta)] * N,
        "LTT (HB, PAC)": [ltt_thr(s, u, delta, alpha)] * N,
        "ML-PASS (ours)": [pass_thr(tm, delta)] * N,
        "ML-PASS-PAC (ours)": [pac_thr(tm, delta, alpha)] * N,
        "ML-PASS-G3 (ours)": group_thr(fit, cal, test, key, delta, "top20"),
        "Oracle": [tau_m(q, key) for q in test],
    }


import segmentation_models_pytorch as smp
_IMN_M = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); _IMN_S = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def hc_in(x):
    x = torch.from_numpy(np.ascontiguousarray(x)).float().div(255.).unsqueeze(1).to(DEV)
    return (x.repeat(1, 3, 1, 1) - _IMN_M.to(DEV)) / _IMN_S.to(DEV)


import zipfile, re
MC = dict(OUT=os.path.join(CFG["OUT"], "multicentre"), IMG=256, EPOCHS=30, BATCH=16, TOLS=[0.03, 0.05, 0.10],
          ZIP="https://ndownloader.figshare.com/files/66050144",
          RAW="https://raw.githubusercontent.com/surgical-vision/Multicentre-Fetal-Biometry/main/data/annotations/")
os.makedirs(MC["OUT"], exist_ok=True)
ANAT = {"Head": ("ofd", "bpd"), "Abdomen": ("tad", "apad")}
CSVS = {"Head": [("FP", "FP/Head.csv"), ("HC18", "HC18/Head.csv"), ("UCL", "UCL/px_to_mm/Head.csv")],
        "Abdomen": [("FP", "FP/Abdomen.csv"), ("UCL", "UCL/px_to_mm/Abdomen.csv")]}


def ellipse_perimeter(d1, d2):
    a, b = d1 / 2.0, d2 / 2.0
    return math.pi * (3 * (a + b) - math.sqrt(max((3 * a + b) * (a + 3 * b), 0.0)))


def mc_download():
    zp = os.path.join(CFG["TMP"], "mfb.zip")
    if find_input("Multicentre-Fetal-Biometry-2026.zip"): return find_input("Multicentre-Fetal-Biometry-2026.zip")
    if os.path.exists(zp):
        try:
            zipfile.ZipFile(zp).close(); return zp
        except Exception: pass
    for k in range(10):
        try:
            with SESSION.get(MC["ZIP"], stream=True, timeout=(30, 600)) as r:
                r.raise_for_status()
                with open(zp, "wb") as f:
                    for ch in r.iter_content(1 << 22): f.write(ch)
            zipfile.ZipFile(zp).close(); return zp
        except Exception as ex:
            print(f"  multicentre download failed ({type(ex).__name__}: {ex}), retry {k + 1}", flush=True); time.sleep(15 * (k + 1))
    raise IOError("could not download the multicentre dataset")


def mc_load(anat):
    p = os.path.join(MC["OUT"], f"mc_{anat}_v2_256.npz")
    if not os.path.exists(p) and find_input(f"mc_{anat}_v2_256.npz"): shutil.copy(find_input(f"mc_{anat}_v2_256.npz"), p)
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True); return {k: z[k] for k in z.files}
    zf = zipfile.ZipFile(mc_download()); names = zf.namelist()
    imgs = {}
    for n in names:
        parts = n.split("/")
        if anat in parts and "images" in parts and not n.endswith("/"): imgs.setdefault(os.path.basename(n), n)
    rows = []
    for src, rel in CSVS[anat]:
        hit = [n for n in names if n.endswith("annotations/" + rel)]
        txt = zf.read(hit[0]).decode() if hit else SESSION.get(MC["RAW"] + rel, timeout=120).text
        d = pd.read_csv(io.StringIO(txt)); d["src"] = src; rows.append(d)
    d = pd.concat(rows, ignore_index=True); d = d[d.px_to_mm_rate.notna() & d.image_name.isin(imgs.keys())].reset_index(drop=True)
    k1, k2 = ANAT[anat]
    out = dict(img=[], msk=[], pix=[], ref=[], subj=[], grp=[], name=[])
    for _, r in d.iterrows():
        im = cv2.imdecode(np.frombuffer(zf.read(imgs[r.image_name]), np.uint8), cv2.IMREAD_GRAYSCALE)
        if im is None: continue
        H, W = im.shape
        pts = np.array([[r[f"{k}_{e}_x"], r[f"{k}_{e}_y"]] for k in (k1, k2) for e in (1, 2)], float)
        if not np.isfinite(pts).all(): continue
        ps = float(r.px_to_mm_rate); v1 = pts[1] - pts[0]; L1 = np.linalg.norm(v1); L2 = np.linalg.norm(pts[3] - pts[2])
        if L1 < 5 or L2 < 5: continue
        c = (pts[0] + pts[1] + pts[2] + pts[3]) / 4.0; ang = math.degrees(math.atan2(v1[1], v1[0]))
        full = np.zeros((H, W), np.uint8); cv2.ellipse(full, ((float(c[0]), float(c[1])), (float(L1), float(L2)), ang), 1, -1)
        sid = r.SubjectID if "SubjectID" in r and pd.notna(r.SubjectID) else re.match(r"(?:Patient)?0*(\d+)", r.image_name).group(1)
        dev = "Aloka" if str(r.get("Algo")) == "AlokaFit" else "GE"
        out["img"].append(cv2.resize(im, (MC["IMG"], MC["IMG"]), interpolation=cv2.INTER_AREA))
        out["msk"].append(cv2.resize(full, (MC["IMG"], MC["IMG"]), interpolation=cv2.INTER_NEAREST))
        out["pix"].append((W * ps / MC["IMG"], H * ps / MC["IMG"])); out["ref"].append(ellipse_perimeter(L1 * ps, L2 * ps))
        out["subj"].append(f"{r.src}:{int(float(sid))}"); out["grp"].append(f"{r.src}-{dev}"); out["name"].append(r.image_name)
    out = {k: np.array(v) for k, v in out.items()}
    np.savez_compressed(p, **out); return out


def mc_batch(D, b, rng):
    X, Y = [], []
    for i in b:
        a, t = D["img"][i], D["msk"][i]
        M = cv2.getRotationMatrix2D((MC["IMG"] / 2, MC["IMG"] / 2), rng.uniform(-30, 30), rng.uniform(0.8, 1.2)); M[:, 2] += rng.uniform(-15, 15, 2)
        a = cv2.warpAffine(a, M, (MC["IMG"], MC["IMG"])); t = cv2.warpAffine(t, M, (MC["IMG"], MC["IMG"]), flags=cv2.INTER_NEAREST)
        if rng.random() < 0.5: a, t = a[:, ::-1], t[:, ::-1]
        a = np.clip(255 * (a / 255.0) ** rng.uniform(0.7, 1.4), 0, 255).astype(np.uint8); X.append(a); Y.append(t)
    return np.stack(X), np.stack(Y)


def mc_train(D, idx, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=3, classes=1).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    steps = MC["EPOCHS"] * math.ceil(len(idx) / MC["BATCH"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=steps, pct_start=0.1)
    dice = smp.losses.DiceLoss("binary"); bce = nn.BCEWithLogitsLoss(); scaler = torch.cuda.amp.GradScaler(enabled=DEV == "cuda")
    net.train()
    for ep in range(MC["EPOCHS"]):
        order = rng.permutation(idx)
        for b0 in range(0, len(order), MC["BATCH"]):
            x, y = mc_batch(D, order[b0: b0 + MC["BATCH"]], rng)
            yt = torch.from_numpy(np.ascontiguousarray(y)).float().unsqueeze(1).to(DEV)
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                z = net(hc_in(x)); loss = dice(z, yt) + bce(z, yt)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        if (ep + 1) % 10 == 0: print(f"    ellipse seg epoch {ep + 1}/{MC['EPOCHS']} loss {loss.item():.3f}", flush=True)
    net.eval(); return net


def mc_predict(D, net, idx):
    out = []
    with torch.no_grad(), torch.autocast(DEV, enabled=DEV == "cuda"):
        for b0 in range(0, len(idx), 64):
            b = idx[b0: b0 + 64]; P = torch.sigmoid(net(hc_in(D["img"][b])).float()).cpu().numpy()[:, 0]
            for i, pm in zip(b, P):
                m = (pm > 0.5).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(m)
                if n > 1: m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
                conf = float(2 * (pm * m).sum() / max(pm.sum() + m.sum(), 1e-6))
                circ = ellipse_circumference_mm(m, *D["pix"][i]) if m.sum() >= 200 else np.nan
                g = D["msk"][i] > 0; dc = 2 * (g & (m > 0)).sum() / max(g.sum() + m.sum(), 1)
                out.append((i, circ, conf, dc))
    return out


def cat_group_thr(cal, test, key, delta, gkey):
    tm_cal = np.array([tau_m(q, key) for q in cal]); gc = np.array([q[gkey] for q in cal])
    tg = {g: pass_thr(tm_cal[gc == g], delta) if (gc == g).any() else np.inf for g in set(gc) | {q[gkey] for q in test}}
    return [tg[q[gkey]] for q in test]


def worst_of_means(mean_df, cols):
    return mean_df[cols].max(axis=1)


RUN_PART_B = False
if not RUN_PART_B or find_input("multicentre_v2_summary.csv"):
    print("PART B skipped (already done).", flush=True)
else:
    mc_rows, mc_ptab = [], []; t0 = time.time(); BIG = {}
    for anat in ["Abdomen", "Head"]:
        D = mc_load(anat); subj = D["subj"]; S = np.array(sorted(set(subj)))
        firsts = {s: min(np.flatnonzero(subj == s), key=lambda k: D["name"][k]) for s in S}
        gsub = pd.Series({s: D["grp"][firsts[s]] for s in S})
        exp_cal = gsub.value_counts() / 2 / 3
        merge = {}
        for g, nexp in exp_cal.items():
            if nexp < 15:
                same = [h for h in exp_cal.index if h != g and h.split("-")[1] == g.split("-")[1] and exp_cal[h] >= 15]
                merge[g] = max(same, key=lambda h: exp_cal[h]) if same else g
        BIG[anat] = [g for g in exp_cal.index if exp_cal[g] >= 15]
        rc = np.array([ellipse_circumference_mm(D["msk"][k], *D["pix"][k]) for k in range(len(D["ref"]))])
        print(f"\n{anat}: {len(subj)} images, {len(S)} subjects; subjects per group: {gsub.value_counts().to_dict()}; merged: {merge}; "
              f"reference check (ellipse fit on the 256-px reference mask vs the landmark ellipse): median "
              f"{np.median(np.abs(rc - D['ref']) / D['ref']) * 100:.2f}%", flush=True)
        for split in range(CFG["TRAIN_SPLITS"]):
            rng = np.random.default_rng(4000 + split); sp = rng.permutation(S); s_tr = set(sp[: len(sp) // 2])
            tr = np.flatnonzero(np.isin(subj, list(s_tr))); ev = np.array([firsts[s] for s in sp[len(sp) // 2:]])
            net = mc_train(D, tr, seed=split); pat = []
            for i, cp, conf, dc in mc_predict(D, net, ev):
                g0 = str(D["grp"][i]); q = dict(i=i, smax=conf, top20=conf, grp=merge.get(g0, g0), grp0=g0)
                for tol in MC["TOLS"]:
                    if not np.isfinite(cp): q[tol] = (0, 0, 0); continue
                    bad = abs(cp - D["ref"][i]) / D["ref"][i] > tol; q[tol] = (1, int(bad), int(not bad))
                pat.append(q)
                mc_ptab.append(dict(anatomy=anat, split=split, name=D["name"][i], group=g0, conf=conf, dice=dc, circ_pred=cp, circ_ref=D["ref"][i]))
            del net; torch.cuda.empty_cache()
            groups0 = sorted(set(map(str, D["grp"])))
            for rs in range(CFG["EVAL_RESPLITS"]):
                r2 = np.random.default_rng(10_000 * split + rs); p2 = r2.permutation(len(pat)); t3 = len(pat) // 3
                fit = [pat[k] for k in p2[:t3]]; cal = [pat[k] for k in p2[t3:2 * t3]]; test = [pat[k] for k in p2[2 * t3:]]
                g_test = np.array([q["grp0"] for q in test])
                for tol in MC["TOLS"]:
                    T = thresholds(fit, cal, test, tol, CFG["DELTA"], CFG["ALPHA"])
                    T["ML-PASS-G site x device (ours)"] = cat_group_thr(cal, test, tol, CFG["DELTA"], "grp")
                    for mth, TT in T.items():
                        o = np.array([q[tol] if q["smax"] >= t else (0, 0, 0) for q, t in zip(test, TT)])
                        r = dict(anatomy=anat, tolerance=tol, method=mth, split=split, resplit=rs, served=o[:, 0].mean(),
                                 unsafe=o[:, 1].mean(), correct=o[:, 2].mean(), viol=float(o[:, 1].mean() > CFG["DELTA"]))
                        for g in groups0: r[f"unsafe[{g}]"] = o[g_test == g, 1].mean() if (g_test == g).any() else np.nan
                        mc_rows.append(r)
            print(f"  {anat} split {split} done, {(time.time() - t0) / 60:.1f} min", flush=True)

    MR = pd.DataFrame(mc_rows); MR.to_csv(os.path.join(MC["OUT"], "multicentre_v2_raw.csv"), index=False)
    MP = pd.DataFrame(mc_ptab); MP.to_csv(os.path.join(MC["OUT"], "multicentre_v2_patient_table.csv"), index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_rows", 400); pd.set_option("display.max_columns", 40)
    summ = []
    for anat in ["Abdomen", "Head"]:
        A_ = MR[MR.anatomy == anat].dropna(axis=1, how="all")
        mmet = [c for c in A_.columns if c in ("served", "unsafe", "correct", "viol") or c.startswith("unsafe[")]
        mg = A_.groupby(["tolerance", "method", "split"])[mmet].mean().groupby(["tolerance", "method"])
        mmean, mhalf = mg.mean(), mg.std().mul(2.776 / np.sqrt(mg.size()), axis=0)
        mmean["worst_group_mean"] = worst_of_means(mmean, [f"unsafe[{g}]" for g in BIG[anat]])
        MS = pd.concat({"mean": mmean, "lo": mmean - mhalf, "hi": mmean + mhalf}, axis=1); summ.append(MS.assign(anatomy=anat))
        v = MP[(MP.anatomy == anat) & MP.circ_pred.notna()]; e = (v.circ_pred - v.circ_ref).abs() / v.circ_ref
        print(f"\n=== {anat}: median Dice {MP[MP.anatomy == anat].dice.median():.3f}; median relative error {e.median() * 100:.2f}%; "
              f"within 3/5/10%: {(e <= .03).mean():.3f}/{(e <= .05).mean():.3f}/{(e <= .10).mean():.3f}; referred (no mask): "
              f"{MP[MP.anatomy == anat].circ_pred.isna().mean():.3f}; median error by group (%): "
              f"{v.assign(e=e).groupby('group').e.median().mul(100).round(2).to_dict()} ===")
        for tol in MC["TOLS"]:
            print(f"\n--- {anat}, unsafe = error > {tol * 100:g}% (delta = alpha = 0.10); worst_group_mean over groups with "
                  f">= 15 expected calibration subjects {BIG[anat]} ---")
            print(mmean.loc[tol].round(3).to_string())
            print("95% intervals of the unsafe rate per group")
            print(MS.xs(tol, level="tolerance").loc[:, [(a, b) for a in ("lo", "hi") for b in ["unsafe"] + [f"unsafe[{g}]" for g in BIG[anat]]]].round(3).to_string())
    pd.concat(summ).to_csv(os.path.join(MC["OUT"], "multicentre_v2_summary.csv"))
    print(f"\nPART B (multicentre) finished in {(time.time() - t0) / 60:.1f} min.", flush=True)
print("Starting PART A (ACOUSLIC-AI).\n", flush=True)

FRAME_DIR = os.path.join(CFG["OUT"], "frames224"); os.makedirs(FRAME_DIR, exist_ok=True)
cp = cached("acouslic_cases.txt"); rp = cached("acouslic_reference.csv")
if cp is None or rp is None:
    build_frame_cache(); cp = cached("acouslic_cases.txt"); rp = cached("acouslic_reference.csv")
CASES = [c for c in open(cp).read().split() if frame_path(c, "img") and frame_path(c, "meta")]
print(len(CASES), "cases with cached frames")
if len(CASES) < 300:
    print(">>> Cached frames not found in the attached inputs: rebuilding them (about 3 h, resumable). "
          "To skip this next time, attach this run's saved output.", flush=True)
    build_frame_cache()
    CASES = [c for c in open(cp).read().split() if frame_path(c, "img") and frame_path(c, "meta")]
    print(len(CASES), "cases with cached frames after rebuilding")
need = [f"{t}_split{k}.npz" for t in ("convnext_tiny", "resnet50_ep10") for k in range(CFG["TRAIN_SPLITS"])]
have = {os.path.basename(p) for p in glob.glob("/kaggle/input/**/*.npz", recursive=True) + glob.glob(os.path.join(CFG["OUT"], "e2e_probs/*.npz"))}
missing = [f for f in need if f not in have]
if missing:
    print(f">>> {len(missing)} saved scorer files not attached: the scorers are retrained here with the same settings "
          "as 03_train_scorers_resnet50.py (adds about 3-4 h; the probabilities are saved in this run's output for next time).", flush=True)
META = [np.load(frame_path(c, "meta")) for c in CASES]
LABELS = [m["labels"] for m in META]; AC = [m["ac"] for m in META]; SWEEP = [m["sweep"] for m in META]
FRAMES = [np.load(frame_path(c, "img"), mmap_mode="r") for c in CASES]
REFDF = pd.read_csv(rp)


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


def load_masks224():
    p = cached("acouslic_masks224.npz")
    if p:
        z = np.load(p, allow_pickle=True); return z["masks"].item(), z["pix"].item()
    import SimpleITK as sitk
    url = CFG["ACOUSLIC_URL"]; infos = zip_index(url)
    msks = {os.path.basename(i.filename)[:-4]: i for i in infos if i.filename.lower().endswith(".mha") and "mask" in i.filename.lower()}
    masks, pix = {}, {}; t0 = time.time()
    for ci, cid in enumerate(CASES):
        d = tempfile.mkdtemp(dir=CFG["TMP"])
        try:
            mp = os.path.join(d, "m.mha"); open(mp, "wb").write(read_zip_member(url, msks[cid]))
            img = sitk.ReadImage(mp); m = sitk.GetArrayFromImage(img); sp = img.GetSpacing()
        finally:
            shutil.rmtree(d, ignore_errors=True)
        keep = m[:: CFG["FRAME_STRIDE"]]; H, W = keep.shape[1:]
        masks[cid] = {int(j): cv2.resize((keep[j] > 0).astype(np.uint8), (CFG["IMG"], CFG["IMG"]), interpolation=cv2.INTER_NEAREST)
                      for j in np.flatnonzero(keep.reshape(len(keep), -1).any(1))}
        pix[cid] = (W * sp[0] / CFG["IMG"], H * sp[1] / CFG["IMG"])
        if ci % 50 == 0: print(f"  masks {ci + 1}/{len(CASES)} {(time.time() - t0) / 60:.1f} min", flush=True)
    np.savez(os.path.join(CFG["OUT"], "acouslic_masks224.npz"), masks=np.array(masks, dtype=object), pix=np.array(pix, dtype=object))
    return masks, pix


MASKS, PIX = load_masks224()
d224 = [abs(ellipse_circumference_mm(MASKS[c][j] > 0, *PIX[c]) - AC[i][j]) / AC[i][j]
        for i, c in enumerate(CASES) for j in MASKS[c] if np.isfinite(AC[i][j])]
print(f"AC from 224-px expert masks vs full resolution: median relative difference {np.median(d224) * 100:.2f}%")

import segmentation_models_pytorch as smp
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(DEV); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(DEV)


def to_in(x_uint8):
    x = torch.from_numpy(np.ascontiguousarray(x_uint8)).float().div(255.).unsqueeze(1).to(DEV)
    return (x.repeat(1, 3, 1, 1) - MEAN) / STD


def train_seg(train_idx, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=3, classes=1).to(DEV)
    pos = [(i, j) for i in train_idx for j in MASKS[CASES[i]]]
    neg_all = [(i, j) for i in train_idx for j in np.flatnonzero(LABELS[i] == 0)]
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    dice = smp.losses.DiceLoss("binary"); bce = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=DEV == "cuda"); net.train()
    for ep in range(CFG["SEG_EPOCHS"]):
        sel = pos + [neg_all[t] for t in rng.choice(len(neg_all), len(pos), replace=False)]
        order = rng.permutation(len(sel))
        for b0 in range(0, len(order), CFG["SEG_BATCH"]):
            idx = [sel[t] for t in order[b0: b0 + CFG["SEG_BATCH"]]]
            x = np.stack([FRAMES[i][j] for i, j in idx])
            y = np.stack([MASKS[CASES[i]].get(int(j), np.zeros((CFG["IMG"], CFG["IMG"]), np.uint8)) for i, j in idx])
            if rng.random() < 0.5: x, y = x[:, :, ::-1], y[:, :, ::-1]
            yt = torch.from_numpy(np.ascontiguousarray(y)).float().unsqueeze(1).to(DEV)
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                z = net(to_in(x)); loss = dice(z, yt) + bce(z, yt)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        print(f"    seg epoch {ep + 1}/{CFG['SEG_EPOCHS']} loss {loss.item():.3f}", flush=True)
    net.eval(); return net


def segment(net, i, js):
    with torch.no_grad(), torch.autocast(DEV, enabled=DEV == "cuda"):
        p = torch.sigmoid(net(to_in(np.stack([FRAMES[i][j] for j in js])))).float().cpu().numpy()[:, 0]
    out = []
    for pm in p:
        b = (pm > 0.5).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(b)
        if n > 1: b = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
        out.append(b if b.sum() >= CFG["MIN_MASK_PX"] else np.zeros_like(b))
    return out


def pred_ac(i, mask):
    return ellipse_circumference_mm(mask > 0, *PIX[CASES[i]]) if mask.any() else np.nan


def outcome(i, j, ac_pred_j, has_mask):
    if not has_mask: return 0, 0, 0
    ref = REF[i][j]
    if LABELS[i][j] == 0 or not np.isfinite(ref) or not np.isfinite(ac_pred_j): return 1, 1, 0
    bad = abs(ac_pred_j - ref) / ref > TOL
    return 1, int(bad), int(not bad)


def a3_frame(P):
    cls = P.argmax(1)
    if (cls == 2).any(): c = np.flatnonzero(cls == 2); return int(c[np.argmax(P[c, 2])])
    if (cls == 1).any(): c = np.flatnonzero(cls == 1); return int(c[np.argmax(P[c, 1])])
    return None


SN_CFG = {"SN64": [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512]}
SN_LABELS = ["3VV", "4CH", "Abdominal", "Background", "Brain (Cb.)", "Brain (Tv.)", "Femur", "Kidneys", "Lips",
             "LVOT", "Profile", "RVOT", "Spine (cor.)", "Spine (sag.)"]
ABD = SN_LABELS.index("Abdominal")


class SonoNet(nn.Module):
    def __init__(self, num_labels=14):
        super().__init__()
        layers, conv, cin = [], [], 1
        for v in SN_CFG["SN64"]:
            if v == "M":
                conv.append(nn.MaxPool2d(2)); layers.append(nn.Sequential(*conv)); conv = []
            else:
                conv.append(nn.Sequential(nn.Conv2d(cin, v, 3, padding=1, bias=False), nn.BatchNorm2d(v, eps=1e-4), nn.ReLU(inplace=True)))
                cin = v
        layers.append(nn.Sequential(*conv)); self.features = nn.Sequential(*layers)
        self.adaption = self.make_adaption(512, num_labels)

    @staticmethod
    def make_adaption(c, k):
        return nn.Sequential(nn.Conv2d(c, c // 2, 1, bias=False), nn.BatchNorm2d(c // 2), nn.ReLU(inplace=True),
                             nn.Conv2d(c // 2, k, 1, bias=False), nn.BatchNorm2d(k))

    def forward(self, x):
        x = self.adaption(self.features(x))
        return F.avg_pool2d(x, x.size()[2:]).flatten(1)


def sononet_pretrained():
    p = cached("SonoNet64.pth")
    if p is None:
        url = "https://raw.githubusercontent.com/rdroste/SonoNet_PyTorch/master/sononet/SonoNet64.pth"
        r = SESSION.get(url, timeout=600); r.raise_for_status()
        p = os.path.join(CFG["OUT"], "SonoNet64.pth"); open(p, "wb").write(r.content)
    m = SonoNet(14); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True), strict=True)
    return m.to(DEV)


def sn_input(batch_uint8, train=False):
    x = torch.from_numpy(np.ascontiguousarray(batch_uint8)).float().unsqueeze(1).to(DEV)
    if train:
        flip = torch.rand(len(x), device=DEV) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
    x = F.interpolate(x, size=(224, 288), mode="bilinear", align_corners=False)
    mu = x.mean((1, 2, 3), keepdim=True); sd = x.std((1, 2, 3), keepdim=True).clamp_min(1e-3)
    return 255.0 * (x - mu) / sd


def sn_infer(m, idx, k):
    out = []
    m.eval()
    with torch.no_grad(), torch.autocast(DEV, enabled=DEV == "cuda"):
        for i in idx:
            fr = FRAMES[i]
            out.append(np.concatenate([torch.softmax(m(sn_input(np.asarray(fr[b: b + 128]))).float(), 1).cpu().numpy()
                                       for b in range(0, len(fr), 128)]))
    return out


def sononet_zero_shot():
    p = cached("sononet_zs.npz")
    if p:
        z = np.load(p, allow_pickle=True); return list(z["p_abd"]), list(z["argmax"])
    m = sononet_pretrained(); t1 = time.time()
    P = sn_infer(m, range(len(CASES)), 14)
    p_abd = [q[:, ABD].astype(np.float32) for q in P]; am = [q.argmax(1).astype(np.int8) for q in P]
    nfr = sum(len(q) for q in P)
    print(f"SonoNet-64 zero-shot: {nfr} frames, {(time.time() - t1) / nfr * 1000:.2f} ms per frame; "
          f"share of annotated frames predicted 'Abdominal': "
          f"{np.mean(np.concatenate([a[y > 0] == ABD for a, y in zip(am, LABELS)])):.3f}; "
          f"of unannotated frames: {np.mean(np.concatenate([a[y == 0] == ABD for a, y in zip(am, LABELS)])):.3f}", flush=True)
    np.savez(os.path.join(CFG["OUT"], "sononet_zs.npz"), p_abd=np.array(p_abd + [None], dtype=object)[:-1],
             argmax=np.array(am + [None], dtype=object)[:-1])
    del m; torch.cuda.empty_cache(); return p_abd, am


def sononet_finetune(train_idx, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = sononet_pretrained(); m.adaption = SonoNet.make_adaption(512, 3).to(DEV)
    pos = [(i, j) for i in train_idx for j in np.flatnonzero(LABELS[i] > 0)]
    neg_all = [(i, j) for i in train_idx for j in np.flatnonzero(LABELS[i] == 0)]
    cls_counts = np.bincount([LABELS[i][j] for i, j in pos], minlength=3); n_neg = min(len(neg_all), CFG["NEG_PER_POS"] * len(pos))
    cls_counts[0] = n_neg
    w = torch.tensor((cls_counts.sum() / np.maximum(cls_counts, 1)) ** 0.5, dtype=torch.float32, device=DEV); w = w / w.mean()
    steps = CFG["SN_EPOCHS"] * math.ceil((len(pos) + n_neg) / CFG["BATCH"])
    opt = torch.optim.AdamW(m.parameters(), lr=CFG["SN_LR"], weight_decay=CFG["WD"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=CFG["SN_LR"], total_steps=steps, pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=DEV == "cuda"); m.train()
    for ep in range(CFG["SN_EPOCHS"]):
        sel = pos + [neg_all[t] for t in rng.choice(len(neg_all), n_neg, replace=False)]
        order = rng.permutation(len(sel))
        for b0 in range(0, len(order), CFG["BATCH"]):
            idx = [sel[t] for t in order[b0: b0 + CFG["BATCH"]]]
            xb = np.stack([FRAMES[i][j] for i, j in idx]); yb = torch.tensor([int(LABELS[i][j]) for i, j in idx], device=DEV)
            yb = torch.where(yb == 1, torch.full_like(yb, 2), torch.where(yb == 2, torch.ones_like(yb), yb))
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                loss = F.cross_entropy(m(sn_input(xb, train=True)), yb, weight=w)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        print(f"    SonoNet-64 fine-tune epoch {ep + 1}/{CFG['SN_EPOCHS']} loss {loss.item():.3f}", flush=True)
    m.eval(); return m


CKPT = os.path.join(CFG["OUT"], "unet_ckpt"); os.makedirs(CKPT, exist_ok=True)
PROB_DIR = os.path.join(CFG["OUT"], "e2e_probs"); os.makedirs(PROB_DIR, exist_ok=True)


def get_unet(tr, split):
    name = f"unet_split{split}.pt"; p = os.path.join(CKPT, name)
    if not os.path.exists(p) and find_input(name): shutil.copy(find_input(name), p)
    if os.path.exists(p):
        net = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1).to(DEV)
        net.load_state_dict(torch.load(p, map_location=DEV, weights_only=True)); net.eval(); print("  U-Net loaded from cache"); return net
    net = train_seg(tr, seed=split); torch.save(net.state_dict(), p); return net


E2E_ARCHS = {"convnext_tiny": ("convnext_tiny", 3, 1e-4), "resnet50_ep10": ("resnet50", 10, 3e-4)}


def to_input(batch_uint8, train=False):
    x = torch.from_numpy(np.ascontiguousarray(batch_uint8)).float().div(255.).unsqueeze(1).to(DEV)
    if train:
        flip = torch.rand(len(x), device=DEV) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
        g = (0.8 + 0.4 * torch.rand(len(x), 1, 1, 1, device=DEV)); b = 0.1 * (torch.rand(len(x), 1, 1, 1, device=DEV) - 0.5)
        x = (x * g + b).clamp(0, 1)
    return (x.repeat(1, 3, 1, 1) - MEAN) / STD


def train_cnn(arch, train_idx, seed, epochs, lr):
    import timm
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
    scaler = torch.cuda.amp.GradScaler(enabled=DEV == "cuda"); m.train()
    for ep in range(epochs):
        sel = pos + [neg_all[t] for t in rng.choice(len(neg_all), n_neg, replace=False)]
        order = rng.permutation(len(sel))
        for b0 in range(0, len(order), CFG["BATCH"]):
            idx = [sel[t] for t in order[b0: b0 + CFG["BATCH"]]]
            xb = np.stack([FRAMES[i][j] for i, j in idx]); yb = torch.tensor([int(LABELS[i][j]) for i, j in idx], device=DEV)
            yb = torch.where(yb == 1, torch.full_like(yb, 2), torch.where(yb == 2, torch.ones_like(yb), yb))
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                loss = F.cross_entropy(m(to_input(xb, train=True)), yb, weight=w)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        print(f"    {arch} epoch {ep + 1}/{epochs} loss {loss.item():.3f}", flush=True)
    m.eval(); return m


def infer_cnn(m, idx):
    out = []
    with torch.no_grad(), torch.autocast(DEV, enabled=DEV == "cuda"):
        for i in idx:
            fr = FRAMES[i]
            out.append(np.concatenate([torch.softmax(m(to_input(np.asarray(fr[b: b + 128]))).float(), 1).cpu().numpy()
                                       for b in range(0, len(fr), 128)]))
    return out


def get_probs(tag, split, tr, rest):
    pf = os.path.join(PROB_DIR, f"{tag}_split{split}.npz")
    pin = glob.glob(f"/kaggle/input/**/{tag}_split{split}.npz", recursive=True)
    if not os.path.exists(pf) and pin: shutil.copy(pin[0], pf)
    if os.path.exists(pf):
        z = np.load(pf, allow_pickle=True); assert np.array_equal(z["rest"], rest); return list(z["probs"])
    if tag == "sononet64_ft":
        print(f"  fine-tuning SonoNet-64 (split {split})", flush=True)
        m = sononet_finetune(tr, seed=split); probs = sn_infer(m, rest, 3)
    elif tag in E2E_ARCHS:
        arch, ep, lr = E2E_ARCHS[tag]; print(f"  training {arch} for {ep} epochs (split {split})", flush=True)
        m = train_cnn(arch, tr, seed=split, epochs=ep, lr=lr); probs = infer_cnn(m, rest)
    else:
        return None
    del m; torch.cuda.empty_cache()
    np.savez(pf, probs=np.array(probs + [None], dtype=object)[:-1], rest=rest); return probs


ZS_P, ZS_ARG = sononet_zero_shot()
SCORERS = {"E2E-ConvNeXt-T": "convnext_tiny", "ResNet-50 (A3-style, 10 ep)": "resnet50_ep10",
           "SonoNet-64 fine-tuned": "sononet64_ft", "SonoNet-64 zero-shot": None}
rows, ptab, curve = [], [], []; n = len(CASES); t0 = time.time()
for split in range(CFG["TRAIN_SPLITS"]):
    rng = np.random.default_rng(1000 + split); perm = rng.permutation(n); tr, rest = perm[: n // 2], perm[n // 2:]
    print(f"split {split}", flush=True)
    net = get_unet(tr, split)
    for sname, tag in SCORERS.items():
        if tag is None:
            probs = [np.stack([1 - ZS_P[i], np.zeros_like(ZS_P[i]), ZS_P[i]], 1) for i in rest]
        else:
            probs = get_probs(tag, split, tr, rest)
            if probs is None: print("  missing probabilities for", sname); continue
        pat = []
        for P, i in zip(probs, rest):
            s = np.clip(P[:, 2] + P[:, 1], 0, 1); j = int(np.argmax(s))
            if tag is None:
                c = np.flatnonzero(ZS_ARG[i] == ABD); ja = int(c[np.argmax(s[c])]) if len(c) else None
            else:
                ja = a3_frame(P)
            js = [j] + ([ja] if ja is not None and ja != j else [])
            pm = dict(zip(js, segment(net, i, js)))
            top = outcome(i, j, pred_ac(i, pm[j]), pm[j].any())
            gt = outcome(i, j, AC[i][j], True)
            a3 = outcome(i, ja, pred_ac(i, pm[ja]), pm[ja].any()) if ja is not None else (0, 0, 0)
            pat.append(dict(i=i, smax=float(s[j]), top20=top20(s), top_pred=top, top_gt=gt, a3=a3))
            ptab.append(dict(split=split, scorer=sname, case=CASES[i], smax=float(s[j]), top20=top20(s),
                             served_pred=top[0], unsafe_pred=top[1], correct_pred=top[2],
                             served_gt=gt[0], unsafe_gt=gt[1], correct_gt=gt[2],
                             served_rule=a3[0], unsafe_rule=a3[1], correct_rule=a3[2]))
        sm = np.array([q["smax"] for q in pat]); o = np.array([q["top_pred"] for q in pat])
        for t in GRID[:-1:5]:
            acc = sm >= t
            curve.append(dict(scorer=sname, split=split, t=t, served=(o[:, 0] * acc).mean(),
                              unsafe=(o[:, 1] * acc).mean(), correct=(o[:, 2] * acc).mean()))
        for rs in range(CFG["EVAL_RESPLITS"]):
            r2 = np.random.default_rng(10_000 * split + rs); p2 = r2.permutation(len(pat)); t3 = len(pat) // 3
            fit = [pat[k] for k in p2[:t3]]; cal = [pat[k] for k in p2[t3:2 * t3]]; test = [pat[k] for k in p2[2 * t3:]]
            tert = np.searchsorted(np.quantile([q["top20"] for q in fit], [1 / 3, 2 / 3]), [q["top20"] for q in test], side="right")
            def record(o, method, endpoint):
                r = dict(scorer=sname, endpoint=endpoint, method=method, split=split, resplit=rs,
                         served=o[:, 0].mean(), unsafe=o[:, 1].mean(), correct=o[:, 2].mean(),
                         sel_risk=o[:, 1].sum() / max(o[:, 0].sum(), 1), viol=float(o[:, 1].mean() > CFG["DELTA"]))
                for b, nm in enumerate(["low", "mid", "high"]): r[f"unsafe_{nm}"] = o[tert == b, 1].mean() if (tert == b).any() else np.nan
                r["unsafe_worst"] = np.nanmax([r["unsafe_low"], r["unsafe_mid"], r["unsafe_high"]]); rows.append(r)
            for key, lab in [("top_pred", "predicted mask"), ("top_gt", "expert mask")]:
                for mth, T in thresholds(fit, cal, test, key, CFG["DELTA"], CFG["ALPHA"]).items():
                    record(np.array([q[key] if q["smax"] >= t else (0, 0, 0) for q, t in zip(test, T)]), mth, lab)
            record(np.array([q["a3"] for q in test]), "SonoNet rule (argmax Abdominal)" if tag is None else "A3 rule", "predicted mask")
        print(f"  {sname}: done, {(time.time() - t0) / 60:.1f} min", flush=True)
    del net; torch.cuda.empty_cache()

R = pd.DataFrame(rows); R.to_csv(os.path.join(CFG["OUT"], "baselines_raw.csv"), index=False)
pd.DataFrame(ptab).to_csv(os.path.join(CFG["OUT"], "patient_table.csv"), index=False)
C = pd.DataFrame(curve).groupby(["scorer", "t"])[["served", "unsafe", "correct"]].mean().reset_index()
C.to_csv(os.path.join(CFG["OUT"], "workload_curve.csv"), index=False)
met = ["served", "unsafe", "correct", "sel_risk", "viol", "unsafe_low", "unsafe_mid", "unsafe_high", "unsafe_worst"]
ps = R.groupby(["scorer", "endpoint", "method", "split"])[met].mean(); g = ps.groupby(["scorer", "endpoint", "method"])
mean, sd, ns = g.mean(), g.std(), g.size(); half = sd.mul(2.776 / np.sqrt(ns), axis=0)
mean["unsafe_worst"] = mean[["unsafe_low", "unsafe_mid", "unsafe_high"]].max(axis=1); half["unsafe_worst"] = np.nan
S = pd.concat({"mean": mean, "lo": mean - half, "hi": mean + half}, axis=1); S.to_csv(os.path.join(CFG["OUT"], "baselines_summary.csv"))
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
print("\n=== Baselines, predicted-mask endpoint (delta = alpha = 0.10; viol = share of resplits with test unsafe rate > delta) ===")
print(mean.xs("predicted mask", level="endpoint").round(3).to_string())
print("--- 95% intervals: unsafe, correct, worst-tertile unsafe ---")
print(S.xs("predicted mask", level="endpoint").loc[:, [(a, b) for a in ("mean", "lo", "hi") for b in ("unsafe", "correct", "unsafe_worst")]].round(3).to_string())
print("\n=== Same, expert-mask endpoint ===")
print(mean.xs("expert mask", level="endpoint")[["served", "unsafe", "correct", "unsafe_worst"]].round(3).to_string())
crc_eq = R[R.method.isin(["CRC", "ML-PASS (ours)"])].pivot_table(index=["scorer", "endpoint", "split", "resplit"], columns="method", values="unsafe")
print(f"\nCRC and ML-PASS give the same decisions in {np.mean(np.isclose(crc_eq['CRC'], crc_eq['ML-PASS (ours)'])) * 100:.1f}% of resplits "
      "(expected: ML-PASS is CRC with the measurement loss).")

import matplotlib; import matplotlib.pyplot as plt
INK, MUTED, GRIDC = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SER = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
sc = "E2E-ConvNeXt-T"; M = mean.xs("predicted mask", level="endpoint").loc[sc]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.2))
cv = C[C.scorer == sc].sort_values("served")
a1.plot(cv.served, cv.unsafe, color=SER[0], lw=2, label="score threshold sweep")
a1.axhline(CFG["DELTA"], color=MUTED, lw=1, ls="--"); a1.text(0.01, CFG["DELTA"] + 0.006, "δ = 0.10", color=MUTED, fontsize=7)
pts = [("Top-1 always", "Top-1", 1), ("Softmax>0.9", "Softmax>0.9", 1), ("A3 rule", "A3 rule", 1),
       ("ML-PASS (ours)", "ML-PASS", 0), ("ML-PASS-G3 (ours)", "ML-PASS-G3", 0), ("LTT (HB, PAC)", "LTT", 0)]
for k, lab, bad in pts:
    if k not in M.index: continue
    a1.scatter(M.loc[k, "served"], M.loc[k, "unsafe"], s=36, color=SER[1] if bad else SER[0], edgecolor="white", lw=1.5, zorder=3)
    a1.annotate(lab, (M.loc[k, "served"], M.loc[k, "unsafe"]), xytext=(4, 3), textcoords="offset points", fontsize=7, color=INK)
a1.set_xlabel("patients measured automatically", fontsize=8); a1.set_ylabel("patients with an unsafe measurement", fontsize=8)
a1.set_title("a) Workload against safety", fontsize=8.5, loc="left", color=INK)
w = np.linspace(1, 20, 96)
lines = [("Top-1 always", "Top-1 always"), ("Softmax>0.9", "Softmax>0.9"), ("A3 rule", "A3 rule"),
         ("ML-PASS (ours)", "ML-PASS"), ("ML-PASS-G3 (ours)", "ML-PASS-G3")]
for c, (k, lab) in enumerate(lines):
    if k in M.index: a2.plot(w, M.loc[k, "correct"] - w * M.loc[k, "unsafe"], color=SER[c], lw=2, label=lab)
a2.axhline(0, color=MUTED, lw=1); a2.text(19.8, 0.01, "refer everyone", color=MUTED, fontsize=7, ha="right")
a2.set_xlabel("harm of one unsafe measurement (in referrals saved)", fontsize=8); a2.set_ylabel("net benefit per patient", fontsize=8)
a2.set_title("b) Net benefit", fontsize=8.5, loc="left", color=INK); a2.legend(fontsize=6.5, frameon=False)
for ax in (a1, a2):
    ax.grid(color=GRIDC, lw=0.6); ax.tick_params(labelsize=7, colors=INK)
    for sp in ax.spines.values(): sp.set_color(GRIDC)
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(os.path.join(CFG["OUT"], f"figure4_utility.{ext}"), dpi=300, bbox_inches="tight")
print("\nAll outputs in", CFG["OUT"])
