import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch", "timm", "SimpleITK", "remotezip"], check=False)

import os, glob, math, time, shutil, tempfile, struct, zlib, io, warnings
import numpy as np, pandas as pd, cv2, requests
import torch, torch.nn as nn, torch.nn.functional as F
warnings.filterwarnings("ignore")

CFG = dict(
    OUT="/kaggle/working/pass_out", TMP="/tmp/pass_tmp",
    ACOUSLIC_URL="https://zenodo.org/records/12697994/files/acouslic-ai-train-set.zip?download=1",
    FRAME_STRIDE=2, N_SWEEPS=6, IMG=224, DELTA=0.1, TRAIN_SPLITS=5, EVAL_RESPLITS=40,
    SEG_EPOCHS=12, SEG_BATCH=32, MIN_MASK_PX=50, SEED=0,
    DELTAS=[0.05, 0.10, 0.20], NCALS=[10, 20, 30, 50, 75, 100],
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
pf_any = glob.glob("/kaggle/input/**/e2e_probs/convnext_tiny_split0.npz", recursive=True) + \
    glob.glob(os.path.join(CFG["OUT"], "e2e_probs/convnext_tiny_split0.npz"))
if not pf_any:
    raise SystemExit("No saved scorer probabilities found. Attach the output of 03_train_scorers_resnet50.py (it contains pass_out/e2e_probs/).")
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


SCORERS = {"E2E-ConvNeXt-T": "convnext_tiny", "ResNet-50 (A3-style, 10 ep)": "resnet50_ep10"}
rows, seg_q, examples = [], [], None; n = len(CASES); t0 = time.time()
for split in range(CFG["TRAIN_SPLITS"]):
    rng = np.random.default_rng(1000 + split); perm = rng.permutation(n); tr, rest = perm[: n // 2], perm[n // 2:]
    print(f"split {split}: training segmentation", flush=True)
    net = train_seg(tr, seed=split)
    if split == 0:
        t1 = time.time(); _ = segment(net, int(rest[0]), list(range(min(128, len(FRAMES[int(rest[0])])))))
        print(f"segmentation inference: {(time.time() - t1) / min(128, len(FRAMES[int(rest[0])])) * 1000:.1f} ms per frame", flush=True)
    for i in rest:
        js = list(MASKS[CASES[i]])
        if not js: continue
        pm = segment(net, i, js)
        for j, m in zip(js, pm):
            g = MASKS[CASES[i]][j] > 0; inter = (g & (m > 0)).sum()
            dc = 2 * inter / max(g.sum() + (m > 0).sum(), 1)
            acp = pred_ac(i, m); ref = REF[i][j]
            seg_q.append(dict(split=split, label=int(LABELS[i][j]), dice=dc,
                              rel_err=abs(acp - ref) / ref if np.isfinite(acp) and np.isfinite(ref) else np.nan))
    for sname, tag in SCORERS.items():
        pf = glob.glob(f"/kaggle/input/**/e2e_probs/{tag}_split{split}.npz", recursive=True) + \
             glob.glob(os.path.join(CFG["OUT"], f"e2e_probs/{tag}_split{split}.npz"))
        if not pf: print("  missing probabilities for", sname, "split", split); continue
        z = np.load(pf[0], allow_pickle=True); probs = list(z["probs"]); assert np.array_equal(z["rest"], rest)
        pat = []
        for P, i in zip(probs, rest):
            s = np.clip(P[:, 2] + P[:, 1], 0, 1); err = (LABELS[i] == 0).astype(int)
            j = int(np.argmax(s)); ja = a3_frame(P)
            js = [j] + ([ja] if ja is not None and ja != j else [])
            pm = dict(zip(js, segment(net, i, js)))
            top = outcome(i, j, pred_ac(i, pm[j]), pm[j].any())
            gt = outcome(i, j, AC[i][j], True)
            a3 = outcome(i, ja, pred_ac(i, pm[ja]), pm[ja].any()) if ja is not None else (0, 0, 0)
            pat.append(dict(i=i, s=s, err=err, smax=float(s[j]), top_pred=top, top_gt=gt, a3=a3, top20=top20(s),
                            tau_f=env_tau(fa_curve(s, err), 0), j=j, mask=pm[j]))
        for rs in range(CFG["EVAL_RESPLITS"]):
            r2 = np.random.default_rng(10_000 * split + rs); p2 = r2.permutation(len(pat)); t3 = len(pat) // 3
            fit = [pat[k] for k in p2[:t3]]; cal = [pat[k] for k in p2[t3:2 * t3]]; test = [pat[k] for k in p2[2 * t3:]]
            above = lambda q: GRID[min(np.searchsorted(GRID, q["smax"], side="right"), len(GRID) - 1)]
            tau_m = lambda q, key: GRID[0] if q[key][1] == 0 else above(q)
            thr = {}
            for key, lab in [("top_pred", "predicted mask"), ("top_gt", "expert mask")]:
                pool = fit + cal
                tm = np.array([tau_m(q, key) for q in pool]); tm_cal = np.array([tau_m(q, key) for q in cal])
                ed = np.quantile([q["top20"] for q in fit], [1 / 3, 2 / 3])
                gc = np.searchsorted(ed, [q["top20"] for q in cal], side="right"); gt_ = np.searchsorted(ed, [q["top20"] for q in test], side="right")
                tg = {g: (pass_thr(tm_cal[gc == g], CFG["DELTA"]) if (gc == g).any() else np.inf) for g in range(3)}
                thr[(lab, "ML-PASS")] = [pass_thr(tm, CFG["DELTA"])] * len(test)
                thr[(lab, "ML-PASS-G3")] = [tg[g] for g in gt_]
                thr[(lab, "PASS k=0")] = [pass_thr(np.array([q["tau_f"] for q in pool]), CFG["DELTA"])] * len(test)
                thr[(lab, "Softmax>0.9")] = [0.9] * len(test)
                thr[(lab, "Top-1 always")] = [-1.0] * len(test)
                thr[(lab, "Oracle")] = [tau_m(q, key) for q in test]
            tert = np.searchsorted(np.quantile([q["top20"] for q in fit], [1 / 3, 2 / 3]), [q["top20"] for q in test], side="right")
            for (lab, mth), T in thr.items():
                key = "top_pred" if lab == "predicted mask" else "top_gt"
                o = np.array([q[key] if q["smax"] >= t else (0, 0, 0) for q, t in zip(test, T)])
                r = dict(scorer=sname, endpoint=lab, method=mth, experiment="main", split=split, resplit=rs,
                         served=o[:, 0].mean(), unsafe=o[:, 1].mean(), correct=o[:, 2].mean())
                for b, nm in enumerate(["low", "mid", "high"]): r[f"unsafe_{nm}"] = o[tert == b, 1].mean() if (tert == b).any() else np.nan
                rows.append(r)
            o = np.array([q["a3"] for q in test])
            r = dict(scorer=sname, endpoint="predicted mask", method="A3 rule", experiment="main", split=split, resplit=rs,
                     served=o[:, 0].mean(), unsafe=o[:, 1].mean(), correct=o[:, 2].mean())
            for b, nm in enumerate(["low", "mid", "high"]): r[f"unsafe_{nm}"] = o[tert == b, 1].mean() if (tert == b).any() else np.nan
            rows.append(r)
            pool = fit + cal
            def rec(T, method, exp):
                o = np.array([q["top_pred"] if q["smax"] >= t else (0, 0, 0) for q, t in zip(test, T)])
                rr = dict(scorer=sname, endpoint="predicted mask", method=method, experiment=exp, split=split, resplit=rs,
                          served=o[:, 0].mean(), unsafe=o[:, 1].mean(), correct=o[:, 2].mean())
                for b, nm in enumerate(["low", "mid", "high"]): rr[f"unsafe_{nm}"] = o[tert == b, 1].mean() if (tert == b).any() else np.nan
                rows.append(rr)
            tm_pool = np.array([tau_m(q, "top_pred") for q in pool]); tm_cal = np.array([tau_m(q, "top_pred") for q in cal])
            for dlt in CFG["DELTAS"]:
                rec([pass_thr(tm_pool, dlt)] * len(test), f"ML-PASS, delta={dlt}", "delta")
                G = max([g for g in (3, 2, 1) if len(cal) / g >= 1.5 / dlt] or [1])
                if G > 1:
                    ed = np.quantile([q["top20"] for q in fit], np.linspace(0, 1, G + 1)[1:-1])
                    gc = np.searchsorted(ed, [q["top20"] for q in cal], side="right"); gt_ = np.searchsorted(ed, [q["top20"] for q in test], side="right")
                    tg = {g_: (pass_thr(tm_cal[gc == g_], dlt) if (gc == g_).any() else np.inf) for g_ in range(G)}
                    rec([tg[g_] for g_ in gt_], f"ML-PASS-G (rule: G={G}), delta={dlt}", "delta")
            for ncal in CFG["NCALS"]:
                if ncal > len(pool): continue
                sub = r2.choice(len(pool), ncal, replace=False)
                rec([pass_thr(tm_pool[sub], CFG["DELTA"])] * len(test), f"ML-PASS, n_cal={ncal}", "n_cal")
        if split == 0 and sname == "E2E-ConvNeXt-T":
            pool = pat[: 2 * (len(pat) // 3)]
            examples = dict(pat=pat, t_ml=pass_thr(np.array([GRID[0] if q["top_pred"][1] == 0 else
                                                             GRID[min(np.searchsorted(GRID, q["smax"], side="right"), len(GRID) - 1)]
                                                             for q in pool]), CFG["DELTA"]))
    del net; torch.cuda.empty_cache()
    print(f"split {split} done, {(time.time() - t0) / 60:.1f} min", flush=True)

R = pd.DataFrame(rows); R.to_csv(os.path.join(CFG["OUT"], "seg_raw.csv"), index=False)
Q = pd.DataFrame(seg_q); Q.to_csv(os.path.join(CFG["OUT"], "seg_quality.csv"), index=False)
met = ["served", "unsafe", "correct", "unsafe_low", "unsafe_mid", "unsafe_high"]
ps = R.groupby(["experiment", "scorer", "endpoint", "method", "split"])[met].mean(); g = ps.groupby(["experiment", "scorer", "endpoint", "method"])
mean, sd, ns = g.mean(), g.std(), g.size(); half = sd.mul(2.776 / np.sqrt(ns), axis=0)
S = pd.concat({"mean": mean, "lo": mean - half, "hi": mean + half}, axis=1); S.to_csv(os.path.join(CFG["OUT"], "seg_summary.csv"))
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print("\n=== Segmentation quality on held-out annotated frames ===")
print(Q.groupby("label")[["dice", "rel_err"]].median().rename(index={1: "optimal", 2: "suboptimal"}).round(3).to_string())
print(f"share of optimal frames with predicted AC within 10% of the reference: {(Q[Q.label == 1].rel_err <= 0.10).mean():.3f}")
for exp, title in [("main", "Measurement endpoint with PREDICTED masks vs expert masks (lenient score, delta = 0.10)"),
                   ("delta", "Predicted-mask ML-PASS at other risk levels (group count by the Section 4 rule)"),
                   ("n_cal", "Predicted-mask ML-PASS vs number of labelled calibration scans (delta = 0.10)")]:
    print(f"\n=== {title} ===")
    print(mean.xs(exp, level="experiment").round(3).to_string())
    print("--- 95% intervals: unsafe and correct ---")
    print(S.xs(exp, level="experiment").loc[:, [(a, b) for a in ("mean", "lo", "hi") for b in ("unsafe", "correct")]].round(3).to_string())

import matplotlib; import matplotlib.pyplot as plt
BLUE, ORANGE, INK = "#257de0", "#f47230", "#1f1f1f"
pat, t_ml = examples["pat"], examples["t_ml"]
test = pat[2 * (len(pat) // 3):]
acc_ok = [q for q in test if q["smax"] >= t_ml and q["top_pred"][2] == 1]
referred = [q for q in test if q["smax"] < t_ml and q["top_pred"][1] == 1]
lookalike = sorted([(q["s"][k], q, k) for q in test for k in np.flatnonzero(LABELS[q["i"]] == 0) if q["s"][k] > 0.9],
                   key=lambda x: -x[0])
pick = lambda L, m: L[:: max(1, len(L) // m)][:m]
fig, axes = plt.subplots(3, 3, figsize=(7.2, 7.6))
rows_def = [("Measured by ML-PASS: correct circumference", BLUE, [(q, q["j"]) for q in pick(acc_ok, 3)]),
            ("Referred by ML-PASS; Top-1 always would be unsafe", ORANGE, [(q, q["j"]) for q in pick(referred, 3)]),
            ("Look-alikes: no abdomen, yet score > 0.9", ORANGE, [(q, k) for _, q, k in pick(lookalike, 3)])]
for r, (title, col, items) in enumerate(rows_def):
    for c in range(3):
        ax = axes[r, c]; ax.axis("off")
        if c >= len(items):
            if c == 0: ax.text(0, 0.5, "no example in this split", fontsize=7, color=INK, transform=ax.transAxes)
            continue
        q, k = items[c]; i = q["i"]; ax.imshow(FRAMES[i][k], cmap="gray", vmin=0, vmax=255)
        if k == q["j"] and q["mask"].any():
            cs, _ = cv2.findContours(q["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for cc in cs: ax.plot(cc[:, 0, 0], cc[:, 0, 1], color=col, lw=1.2)
        acp = pred_ac(i, q["mask"]) if k == q["j"] else np.nan; ref = REF[i][k]
        lab = {0: "no abdomen", 1: "optimal", 2: "suboptimal"}[int(LABELS[i][k])]
        txt = f"score {q['s'][k]:.2f} (t̂ = {t_ml:.2f})\nexpert label: {lab}"
        if np.isfinite(acp) and np.isfinite(ref): txt += f"\nAC {acp:.0f} mm vs reference {ref:.0f} mm"
        ax.set_title(txt, fontsize=6.3, color=INK, loc="left")
    axes[r, 0].text(-0.02, 1.32, title, transform=axes[r, 0].transAxes, fontsize=8, weight="bold", color=INK)
fig.tight_layout(h_pad=2.6)
for ext in ("png", "pdf"): fig.savefig(os.path.join(CFG["OUT"], f"figure3_examples.{ext}"), dpi=300, bbox_inches="tight")
print("\nAll outputs in", CFG["OUT"])
