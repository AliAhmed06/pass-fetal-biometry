import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm", "SimpleITK", "remotezip"], check=False)

import os, glob, math, json, time, shutil, tempfile, warnings
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
warnings.filterwarnings("ignore")

CFG = dict(
    OUT="/kaggle/working/pass_out", TMP="/tmp/pass_tmp",
    FPDB_URL="https://zenodo.org/records/3904280/files/FETAL_PLANES_ZENODO.zip?download=1",
    ACOUSLIC_URL="https://zenodo.org/records/12697994/files/acouslic-ai-train-set.zip?download=1",
    PBF_RECORD="14193949",
    FINETUNE_EPOCHS=4, IMG=224, BATCH=64,
    USE_ACOUSLIC=True, N_ACOUSLIC=300, FRAME_STRIDE=2,
    USE_PBF=True,
    DELTA=0.1, K_LIST=[0, 1, 2, 5],
    TRAIN_SPLITS=5, EVAL_RESPLITS=40, HEAD_STEPS=600, HEAD_SCANS_PER_BATCH=16,
    SEED=0,
)
os.makedirs(CFG["OUT"], exist_ok=True); os.makedirs(CFG["TMP"], exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(CFG["SEED"]); np.random.seed(CFG["SEED"])
print("device:", DEV)


def find_input(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else None


def sh(cmd):
    print("$", cmd); subprocess.run(cmd, shell=True, check=True)


import timm
from PIL import Image

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def prep(batch_uint8):
    x = torch.from_numpy(np.ascontiguousarray(batch_uint8)).float().div(255.).unsqueeze(1).to(DEV)
    x = F.interpolate(x, size=(CFG["IMG"], CFG["IMG"]), mode="bilinear", align_corners=False)
    return (x.repeat(1, 3, 1, 1) - MEAN.to(DEV)) / STD.to(DEV)


def load_png(p):
    return np.array(Image.open(p).convert("L").resize((CFG["IMG"], CFG["IMG"])), dtype=np.uint8)


fpdb_dir = os.path.join(CFG["TMP"], "fpdb")
ft_path = os.path.join(CFG["OUT"], "convnext_tiny_fpdb.pt")
if find_input("convnext_tiny_fpdb.pt") and not os.path.exists(ft_path):
    shutil.copy(find_input("convnext_tiny_fpdb.pt"), ft_path); print("using cached fine-tuned backbone")
    if find_input("curated_fpdb.json"): shutil.copy(find_input("curated_fpdb.json"), CFG["OUT"])
if not os.path.exists(ft_path):
    if not glob.glob(f"{fpdb_dir}/**/*.csv", recursive=True):
        os.makedirs(fpdb_dir, exist_ok=True)
        sh(f"wget -q -O {fpdb_dir}/fpdb.zip '{CFG['FPDB_URL']}' && unzip -q -o {fpdb_dir}/fpdb.zip -d {fpdb_dir} && rm {fpdb_dir}/fpdb.zip")
    csv = [c for c in glob.glob(f"{fpdb_dir}/**/*.csv", recursive=True) if "FETAL" in os.path.basename(c).upper()][0]
    df = pd.read_csv(csv, sep=None, engine="python"); df.columns = [c.strip() for c in df.columns]
    img_root = os.path.dirname(glob.glob(f"{fpdb_dir}/**/Images/*.png", recursive=True)[0])
    df["path"] = img_root + "/" + df["Image_name"].astype(str).str.strip() + ".png"
    classes = ["Fetal brain", "Fetal abdomen", "Fetal thorax", "Fetal femur", "Maternal cervix", "Other"]
    df["Plane"] = df["Plane"].astype(str).str.strip()
    df = df[df["Plane"].isin(classes)].copy(); df["y"] = df["Plane"].map({c: i for i, c in enumerate(classes)})
    print("FETAL_PLANES_DB:", len(df), "images;", df["Plane"].value_counts().to_dict())
    tr_all = df[df["Train"].astype(int) == 1]; te = df[df["Train"].astype(int) == 0]
    pats = tr_all["Patient_num"].unique(); rng = np.random.default_rng(0)
    val_p = set(rng.choice(pats, int(0.15 * len(pats)), replace=False))
    tr = tr_all[~tr_all.Patient_num.isin(val_p)]; va = tr_all[tr_all.Patient_num.isin(val_p)]
    Xtr = np.stack([load_png(p) for p in tr.path]); Xva = np.stack([load_png(p) for p in va.path])
    Xte = np.stack([load_png(p) for p in te.path])
    model = timm.create_model("convnext_tiny", pretrained=True, num_classes=6).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    cnt = np.bincount(tr.y, minlength=6); w = torch.tensor(len(tr) / (6 * cnt), dtype=torch.float, device=DEV)
    scaler = torch.cuda.amp.GradScaler(enabled=DEV == "cuda")

    def evaluate_acc(X, y):
        model.eval(); pr = []
        with torch.no_grad(), torch.autocast(DEV, enabled=DEV == "cuda"):
            for i in range(0, len(X), 128):
                pr.append(model(prep(X[i:i + 128])).argmax(1).cpu())
        return float((torch.cat(pr).numpy() == np.asarray(y)).mean())

    best = -1
    for ep in range(CFG["FINETUNE_EPOCHS"]):
        model.train(); perm = np.random.permutation(len(Xtr))
        for i in range(0, len(perm), 32):
            idx = perm[i:i + 32]
            xb = prep(Xtr[idx]); yb = torch.tensor(tr.y.values[idx], device=DEV)
            if np.random.rand() < 0.5: xb = xb.flip(3)
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                loss = F.cross_entropy(model(xb), yb, weight=w)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        acc = evaluate_acc(Xva, va.y.values); print(f"fine-tune epoch {ep}: val acc {acc:.4f}")
        if acc > best: best = acc; torch.save(model.state_dict(), ft_path)
    model.load_state_dict(torch.load(ft_path))
    curated = dict(val_acc=best, curated_test_acc=evaluate_acc(Xte, te.y.values))
    json.dump(curated, open(os.path.join(CFG["OUT"], "curated_fpdb.json"), "w")); print("curated:", curated)
    del Xtr, Xva, Xte

BACKBONES = {}
for name in ["imagenet", "fpdb_ft"]:
    m = timm.create_model("convnext_tiny", pretrained=True, num_classes=6)
    if name == "fpdb_ft": m.load_state_dict(torch.load(ft_path, map_location="cpu"))
    m.reset_classifier(0); BACKBONES[name] = m.to(DEV).eval()


def features(frames_uint8):
    out = {}
    with torch.no_grad(), torch.autocast(DEV, enabled=DEV == "cuda"):
        for name, m in BACKBONES.items():
            fs = [m(prep(frames_uint8[i:i + CFG["BATCH"]])).float().cpu() for i in range(0, len(frames_uint8), CFG["BATCH"])]
            out[name] = torch.cat(fs).numpy().astype(np.float16)
    return out


def pack(lst):
    if len({a.shape for a in lst}) == 1:
        return np.stack(lst)
    out = np.empty(len(lst), dtype=object)
    for i, a in enumerate(lst): out[i] = a
    return out

import requests, struct, zlib
SESSION = requests.Session()


def fetch_range(url, start, end, tries=30):
    buf = bytearray(); pos = start; fails = 0
    while pos <= end:
        try:
            r = SESSION.get(url, headers={"Range": f"bytes={pos}-{end}"}, stream=True, timeout=(30, 120))
            if r.status_code != 206:
                raise IOError(f"HTTP {r.status_code} (expected 206 Partial Content)")
            for chunk in r.iter_content(1 << 20):
                buf += chunk; pos += len(chunk)
            fails = 0
        except Exception as ex:
            fails += 1
            if fails > tries:
                raise
            wait = min(60, 2 ** min(fails, 6))
            print(f"    connection dropped at byte {pos - start:,} of {end - start + 1:,} ({type(ex).__name__}); "
                  f"retry {fails}/{tries} in {wait}s", flush=True)
            time.sleep(wait)
    return bytes(buf[: end - start + 1])


def read_zip_member(url, info):
    hdr = fetch_range(url, info.header_offset, info.header_offset + 29)
    sig, _, _, _, _, _, _, _, _, n_name, n_extra = struct.unpack("<IHHHHHIIIHH", hdr)
    if sig != 0x04034B50:
        raise IOError(f"bad local header for {info.filename}")
    start = info.header_offset + 30 + n_name + n_extra
    comp = fetch_range(url, start, start + info.compress_size - 1)
    if info.compress_type == 0:
        raw = comp
    elif info.compress_type == 8:
        raw = zlib.decompress(comp, -15)
    else:
        raise IOError(f"unsupported compression {info.compress_type} for {info.filename}")
    if zlib.crc32(raw) & 0xFFFFFFFF != info.CRC:
        raise IOError(f"CRC mismatch for {info.filename}")
    return raw


def zip_index(url, tries=10):
    from remotezip import RemoteZip
    for i in range(tries):
        try:
            with RemoteZip(url) as rz:
                return rz.infolist()
        except Exception as ex:
            print(f"index read failed ({type(ex).__name__}), retry {i + 1}/{tries}"); time.sleep(10 * (i + 1))
    raise IOError("could not read the zip index")


def acouslic_cache():
    path = os.path.join(CFG["OUT"], "acouslic_features.npz")
    if find_input("acouslic_features.npz"):
        src = find_input("acouslic_features.npz")
        print("using cached ACOUSLIC features from", src)
        if not os.path.exists(path):
            shutil.copy(src, path)
        return dict(np.load(path, allow_pickle=True))
    if os.path.exists(path):
        return dict(np.load(path, allow_pickle=True))
    import SimpleITK as sitk
    case_dir = os.path.join(CFG["OUT"], "acouslic_cases"); os.makedirs(case_dir, exist_ok=True)
    url = CFG["ACOUSLIC_URL"]
    infos = [i for i in zip_index(url) if i.filename.lower().endswith(".mha")]
    imgs = sorted((i for i in infos if "mask" not in i.filename.lower()), key=lambda i: i.filename)
    msks = {os.path.basename(i.filename): i for i in infos if "mask" in i.filename.lower()}
    print(f"ACOUSLIC: {len(imgs)} images, {len(msks)} masks; per-case cache in {case_dir}")
    t0 = time.time()
    for ci, im in enumerate(imgs[:CFG["N_ACOUSLIC"]]):
        cid = os.path.basename(im.filename).replace(".mha")
        out_f = os.path.join(case_dir, cid + ".npz")
        if os.path.exists(out_f):
            continue
        mk = msks.get(os.path.basename(im.filename))
        if mk is None:
            print("no mask for", im.filename); continue
        d = tempfile.mkdtemp(dir=CFG["TMP"])
        try:
            ip, mp = os.path.join(d, "img.mha"), os.path.join(d, "msk.mha")
            open(ip, "wb").write(read_zip_member(url, im)); open(mp, "wb").write(read_zip_member(url, mk))
            vol = sitk.GetArrayFromImage(sitk.ReadImage(ip)); msk = sitk.GetArrayFromImage(sitk.ReadImage(mp))
        except Exception as ex:
            print(f"  case {ci} ({cid}) skipped after repeated failures: {ex!r}"); continue
        finally:
            shutil.rmtree(d, ignore_errors=True)
        vol = vol[::CFG["FRAME_STRIDE"]]; msk = msk[::CFG["FRAME_STRIDE"]]
        if vol.dtype != np.uint8:
            vol = (255 * (vol - vol.min()) / max(vol.max() - vol.min(), 1)).astype(np.uint8)
        flat = msk.reshape(len(msk), -1)
        lab = np.where((flat == 1).any(1), 1, np.where((flat == 2).any(1), 2, 0)).astype(np.int8)
        f = features(vol)
        th = np.stack([np.array(Image.fromarray(v).resize((64, 64))) for v in vol])
        np.savez(out_f, labels=lab, thumbs=th, **{f"f_{b}": f[b] for b in BACKBONES})
        print(f"  case {ci + 1}/{min(len(imgs), CFG['N_ACOUSLIC'])}: {len(vol)} frames, optimal {int((lab == 1).sum())}, "
              f"suboptimal {int((lab == 2).sum())}, {(time.time() - t0) / 60:.1f} min", flush=True)
    files = sorted(glob.glob(os.path.join(case_dir, "*.npz")))
    if len(files) < min(len(imgs), CFG["N_ACOUSLIC"]):
        print(f">>> only {len(files)} cases cached; re-run the cell to fetch the rest (finished cases are kept).")
    data = dict(case_ids=np.array([os.path.basename(f)[:-4] for f in files]))
    parts = [np.load(f) for f in files]
    data["labels"] = pack([p["labels"] for p in parts])
    data["thumbs"] = pack([p["thumbs"] for p in parts])
    for b in BACKBONES:
        data[f"f_{b}"] = pack([p[f"f_{b}"] for p in parts])
    if len(files) >= min(len(imgs), CFG["N_ACOUSLIC"]):
        np.savez(path, **data)
    return data


PBF_PLANE = {0: 0, 1: 1, 2: 2, 4: 3}


def pbf_cache():
    path = os.path.join(CFG["OUT"], "pbf_features_v3.npz")
    if find_input("pbf_features_v3.npz") and not os.path.exists(path):
        shutil.copy(find_input("pbf_features_v3.npz"), path); print("using cached PBF-US1 features")
    if os.path.exists(path):
        return dict(np.load(path, allow_pickle=True))
    root = os.path.join(CFG["TMP"], "pbf"); os.makedirs(root, exist_ok=True)
    meta = json.loads(subprocess.check_output(["curl", "-sL", f"https://zenodo.org/api/records/{CFG['PBF_RECORD']}"]))
    for f in meta["files"]:
        dst = os.path.join(root, f["key"])
        if not os.path.exists(dst): sh(f"wget -q -O '{dst}' '{f['links']['self']}'")
        if dst.endswith(".zip"): sh(f"unzip -q -o '{dst}' -d '{root}'")
    files = [p for p in glob.glob(f"{root}/**/*", recursive=True) if os.path.isfile(p)]
    print("PBF-US1 layout (first 40 files):"); [print("  ", p.replace(root)) for p in sorted(files)[:40]]
    tables = [p for p in files if p.lower().endswith((".csv", ".xlsx", ".json"))]
    print("PBF-US1 label tables:", tables)
    rows = None
    for t in tables:
        try:
            d = pd.read_excel(t) if t.endswith(".xlsx") else (pd.read_json(t) if t.endswith(".json") else pd.read_csv(t, sep=None, engine="python"))
        except Exception:
            continue
        cols = {c.lower(): c for c in d.columns}
        img_c = next((cols[c] for c in cols if any(k in c for k in ["image", "frame", "file", "path", "name"])), None)
        lab_c = next((cols[c] for c in cols if any(k in c for k in ["label", "class", "plane"])), None)
        vid_c = next((cols[c] for c in cols if any(k in c for k in ["video", "sweep", "seq"])), None)
        if img_c and lab_c:
            print(f"using {t}: image={img_c}, label={lab_c}, video={vid_c}")
            rows = d.rename(columns={img_c: "img", lab_c: "label"}); rows["video"] = d[vid_c] if vid_c else None
            break
    if rows is None:
        imgs = [p for p in files if p.lower().endswith((".png", ".jpg", ".jpeg"))]
        parent = [os.path.basename(os.path.dirname(p)) for p in imgs]
        if imgs and all(x.isdigit() for x in parent):
            rows = pd.DataFrame(dict(img=imgs, label=[int(x) for x in parent]))
            rows["video"] = [os.path.basename(p).rsplit("_", 1)[0] for p in imgs]
            print("using class-folder layout")
    if rows is None:
        print(">>> PBF-US1 layout not recognised: skipping. Adapt pbf_cache() using the tree printed above.")
        return None
    byname = {os.path.basename(p): p for p in files}
    rows["path"] = [r if os.path.exists(str(r)) else byname.get(os.path.basename(str(r))) for r in rows.img]
    rows = rows.dropna(subset=["path"])

    def clip_and_index(p):
        stem = os.path.splitext(os.path.basename(p))[0]; parts = stem.split("_")
        folder = os.path.basename(os.path.dirname(p))
        if len(parts) >= 3 and parts[1].isdigit():
            return folder, (parts[-1], int(parts[1]))
        return folder, (stem, 0)
    ci = [clip_and_index(p) for p in rows.path]
    if rows["video"].isna().all():
        rows["video"] = [c for c, _ in ci]
    rows["fidx"] = [i for _, i in ci]
    print("PBF-US1 raw class values:", rows.label.value_counts().to_dict())
    for t in tables:
        if t.endswith("metadata.csv"):
            print("metadata.csv preview:\n", pd.read_csv(t, sep=None, engine="python").head(3).to_string())
    n_clips = rows["video"].nunique()
    print(f"PBF-US1 studies found: {n_clips} (dataset description: 90 videos)")
    if not 60 <= n_clips <= 120:
        print(">>> clip count far from 90: check clip_and_index() against the file names above.")
    lab = rows.label
    if lab.dtype == object:
        names = {"bip": 0, "abd": 1, "hea": 2, "spi": 3, "fem": 4}
        lab = lab.map(lambda s: next((v for k, v in names.items() if k in str(s).lower()), 5))
    rows["label"] = lab.astype(int)
    feats = {b: [] for b in BACKBONES}; labels, vids, thumbs = [], [], []
    for v, g in rows.groupby("video"):
        g = g.sort_values("fidx")
        fr = np.stack([load_png(p) for p in g.path]); f = features(fr)
        for b in BACKBONES: feats[b].append(f[b])
        labels.append(g.label.values.astype(np.int8)); vids.append(str(v))
        thumbs.append(np.stack([np.array(Image.fromarray(x).resize((64, 64))) for x in fr]))
    print(f"PBF-US1: {len(vids)} videos, {sum(len(l) for l in labels)} frames")
    data = dict(case_ids=np.array(vids), labels=pack(labels), thumbs=pack(thumbs))
    for b in BACKBONES: data[f"f_{b}"] = pack(feats[b])
    np.savez(path, **data); return data


GRID = np.concatenate([np.linspace(0, 1, 1001), [np.inf]])


def fa_curve(score, err):
    e = np.sort(score[err == 1]); return len(e) - np.searchsorted(e, GRID, side="left")


def fdp_curve(score, err):
    o = np.argsort(score); s = score[o]; e = err[o]
    idx = np.searchsorted(s, GRID, side="left"); acc = len(s) - idx
    ce = np.concatenate([np.cumsum(e[::-1])[::-1], [0]])[idx]
    return np.where(acc > 0, ce / np.maximum(acc, 1), 0.0)


def env_tau(curve, lam):
    bad = np.where(curve > lam)[0]
    return GRID[0] if len(bad) == 0 else GRID[bad[-1] + 1]


def pass_thr(taus, delta, rng=None):
    taus = np.sort(taus); n = len(taus); m = math.floor(delta * (n + 1) + 1e-12); r = n + 1 - m
    if rng is not None and rng.random() < delta * (n + 1) - m: r -= 1
    if r > n: return np.inf
    return GRID[0] if r <= 0 else taus[r - 1]


def pooled_fa_thr(streams, k):
    tot = sum(fa_curve(s, e) for s, e in streams) / len(streams)
    ok = np.where(tot <= k)[0]; return GRID[ok[0]]


from sklearn.ensemble import GradientBoostingRegressor


def descriptor(score):
    s = np.sort(score)[::-1]
    top = np.pad(s[:10], (0, max(0, 10 - len(s))))
    qs = np.quantile(score, [0.5, 0.75, 0.9, 0.95, 0.99])
    return np.concatenate([top, qs, [score.mean(), score.std(), (score > 0.5).mean(), (score > 0.9).mean(),
                                     np.log(len(score) + 1)]])


def top20(score):
    return float(np.sort(score)[::-1][:20].mean())


class ConstantQuantile:
    def __init__(self, c): self.c = c
    def predict(self, D): return np.full(len(D), self.c)


def fit_q(D, tau, delta, folds=5, seed=0):
    tau = np.minimum(np.asarray(tau, float), 1.001); a = 1 - delta
    make = lambda: GradientBoostingRegressor(loss="quantile", alpha=a, n_estimators=100, max_depth=2,
                                             learning_rate=0.05, subsample=0.8, min_samples_leaf=5, random_state=seed)
    pin = lambda y, q: float(np.mean(np.maximum(a * (y - q), (a - 1) * (y - q))))
    idx = np.random.default_rng(seed).permutation(len(tau)); lm = lc = 0.0
    for p in np.array_split(idx, folds):
        tr = np.setdiff1d(idx, p)
        lm += pin(tau[p], make().fit(D[tr], tau[tr]).predict(D[p])); lc += pin(tau[p], np.quantile(tau[tr], a))
    return (make().fit(D, tau), 1) if lm < lc else (ConstantQuantile(np.quantile(tau, a)), 0)


def apass_thresholds(q, D_cal, tau_cal, D_test, delta):
    r_s = np.sort(np.minimum(tau_cal, 1.001) - q.predict(D_cal)); n = len(r_s)
    r = math.ceil((1 - delta) * (n + 1))
    if r > n: return np.full(len(D_test), np.inf)
    t = q.predict(D_test) + r_s[r - 1]
    return GRID[np.minimum(np.searchsorted(GRID, t, side="left"), len(GRID) - 1)]


class Head(nn.Module):
    def __init__(self, d, out):
        super().__init__(); self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, out))

    def forward(self, x): return self.net(x)


def with_ctx(f, ctx):
    return np.concatenate([f, f - f.mean(0, keepdims=True)], 1) if ctx else f


def train_head(F_list, Y_list, multiclass, mode, k, delta, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    ctx = mode.endswith("ctx")
    Xs = [torch.tensor(with_ctx(f.astype(np.float32), ctx)) for f in F_list]
    Ys = [torch.tensor(y.astype(np.int64)) for y in Y_list]
    d = Xs[0].shape[1]; out = 5 if multiclass else 1
    h = Head(d, out).to(DEV); opt = torch.optim.AdamW(h.parameters(), lr=1e-3, weight_decay=1e-2)
    pos = sum(int((y < 4).sum() if multiclass else (y == 1).sum()) for y in Ys); tot = sum(len(y) for y in Ys)
    pos_w = max(1.0, (tot - pos) / max(pos, 1)) ** 0.5
    for step in range(CFG["HEAD_STEPS"]):
        idx = rng.choice(len(Xs), min(CFG["HEAD_SCANS_PER_BATCH"], len(Xs)), replace=False)
        loss, taus, bests = 0.0, [], []
        for i in idx:
            x, y = Xs[i].to(DEV), Ys[i].to(DEV); z = h(x)
            if multiclass:
                wts = torch.tensor([pos_w] * 4 + [1.0], device=DEV)
                loss = loss + F.cross_entropy(z, y, weight=wts)
                plane = torch.logsumexp(z[:, :4], 1) - z[:, 4]; is_pos = y < 4
            else:
                loss = loss + F.binary_cross_entropy_with_logits(z[:, 0], (y == 1).float(), pos_weight=torch.tensor(pos_w, device=DEV))
                plane = z[:, 0]; is_pos = y == 1
            if mode == "GA" and is_pos.any() and (~is_pos).sum() > k:
                taus.append(torch.topk(plane[~is_pos], k + 1).values[-1])
                bests.append(0.5 * torch.logsumexp(plane[is_pos] / 0.5, 0))
        loss = loss / len(idx)
        if taus:
            T = torch.stack(taus); B = torch.stack(bests)
            q = torch.sort(T).values[min(len(T) - 1, math.ceil((1 - delta) * len(T)) - 1)]
            loss = loss + 0.5 * (F.softplus(q - B).mean() + 0.5 * F.softplus(T - B).mean())
        opt.zero_grad(); loss.backward(); opt.step()
    return h, ctx


def score_streams(h, ctx, F_list, Y_list, multiclass, lenient=False):
    out = []
    h.eval()
    with torch.no_grad():
        for f, y in zip(F_list, Y_list):
            z = h(torch.tensor(with_ctx(f.astype(np.float32), ctx), device=DEV)).float()
            if multiclass:
                p = torch.softmax(z, 1).cpu().numpy(); pred = p[:, :4].argmax(1); s = p[:, :4].max(1)
                err = (pred != y).astype(int)
            else:
                s = torch.sigmoid(z[:, 0]).cpu().numpy()
                err = (y == 0).astype(int) if lenient else (y != 1).astype(int)
            out.append((s, err))
    h.train(); return out


def evaluate_split(cal, test, k, delta, rng, fit=None):
    pool = (fit or []) + cal
    taus_pool = np.array([env_tau(fa_curve(s, e), k) for s, e in pool]); nT = len(test)
    thr = {"Softmax>0.9": np.full(nT, 0.9), "Pooled-rate": np.full(nT, pooled_fa_thr(pool, k)),
           "PASS": np.full(nT, pass_thr(taus_pool, delta)), "PASS-R": np.full(nT, pass_thr(taus_pool, delta, rng))}
    extra = {}
    if fit:
        q, kept = fit_q(np.stack([descriptor(s) for s, _ in fit]),
                        np.array([env_tau(fa_curve(s, e), k) for s, e in fit]), delta)
        taus_cal = np.array([env_tau(fa_curve(s, e), k) for s, e in cal])
        thr["A-PASS"] = apass_thresholds(q, np.stack([descriptor(s) for s, _ in cal]), taus_cal,
                                         np.stack([descriptor(s) for s, _ in test]), delta)
        extra["A-PASS"] = dict(model_kept=kept)
        for ng, nm in [(3, "PASS-G3"), (2, "PASS-G2")]:
            e = np.quantile([top20(s) for s, _ in fit], np.linspace(0, 1, ng + 1)[1:-1])
            gc = np.searchsorted(e, [top20(s) for s, _ in cal], side="right")
            gt = np.searchsorted(e, [top20(s) for s, _ in test], side="right")
            th = {gg: (pass_thr(taus_cal[gc == gg], delta) if (gc == gg).any() else np.inf) for gg in np.unique(gt)}
            thr[nm] = np.array([th[gg] for gg in gt])
    thr["Oracle"] = np.array([env_tau(fa_curve(s, e), k) for s, e in test])
    tert = None
    if fit:
        edges = np.quantile([top20(s) for s, _ in fit], [1 / 3, 2 / 3])
        tert = np.searchsorted(edges, [top20(s) for s, _ in test], side="right")
    res = {}
    for mth, T in thr.items():
        fa = np.array([int(((s >= t) & (e == 1)).sum()) for (s, e), t in zip(test, T)])
        hit = np.array([bool(((s >= t) & (e == 0)).any()) for (s, e), t in zip(test, T)])
        acc = np.array([int((s >= t).sum()) for (s, _), t in zip(test, T)])
        m = dict(violation=float((fa > k).mean()), yield_=float(hit.mean()), accepted=float(acc.mean()))
        if tert is not None:
            for b, nm in enumerate(["low", "mid", "high"]):
                sel = tert == b
                m[f"viol_{nm}"] = float((fa[sel] > k).mean()) if sel.any() else np.nan
                m[f"yield_{nm}"] = float(hit[sel].mean()) if sel.any() else np.nan
        m.update(extra.get(mth, {}))
        res[mth] = m
    return res


def run_dataset(name, data, multiclass, variants):
    rows = []
    n = len(data["case_ids"])
    Y_all = [np.asarray(y) for y in data["labels"]]
    if multiclass:
        Y_all = [np.vectorize(lambda v: PBF_PLANE.get(int(v), 4))(y).astype(np.int64) for y in Y_all]
    for split in range(CFG["TRAIN_SPLITS"]):
        rng = np.random.default_rng(1000 + split); perm = rng.permutation(n)
        n_tr = n // 2; tr, rest = perm[:n_tr], perm[n_tr:]
        for bb in BACKBONES:
            F_all = [np.asarray(f) for f in data[f"f_{bb}"]]
            F_tr, Y_tr = [F_all[i] for i in tr], [Y_all[i] for i in tr]
            for mode in ["CE", "GA", "CE+ctx"]:
                cached = None
                for k in CFG["K_LIST"]:
                    if mode == "GA" or cached is None:
                        cached = train_head(F_tr, Y_tr, multiclass, mode, k, CFG["DELTA"], seed=split)
                    h, ctx = cached
                    for var in variants:
                        S = score_streams(h, ctx, [F_all[i] for i in rest], [Y_all[i] for i in rest], multiclass,
                                          lenient=(var == "lenient"))
                        for rs in range(CFG["EVAL_RESPLITS"]):
                            r2 = np.random.default_rng(10_000 * split + rs); p2 = r2.permutation(len(S))
                            if mode == "CE":
                                t3 = len(S) // 3
                                fit_s, cal_s, test_s = ([S[i] for i in p2[:t3]], [S[i] for i in p2[t3:2 * t3]],
                                                        [S[i] for i in p2[2 * t3:]])
                            else:
                                h2 = len(S) // 2
                                fit_s, cal_s, test_s = None, [S[i] for i in p2[:h2]], [S[i] for i in p2[h2:]]
                            res = evaluate_split(cal_s, test_s, k, CFG["DELTA"], r2, fit=fit_s)
                            for mth, m in res.items():
                                rows.append(dict(dataset=name, variant=var, backbone=bb, training=mode, k=k,
                                                 split=split, resplit=rs, method=mth, **m))
            print(f"{name}: split {split} backbone {bb} done", flush=True)
    return pd.DataFrame(rows)


all_rows = []
if CFG["USE_ACOUSLIC"]:
    A = acouslic_cache()
    print("ACOUSLIC cases:", len(A["case_ids"]))
    all_rows.append(run_dataset("ACOUSLIC-AI", A, multiclass=False, variants=["strict", "lenient"]))
if CFG["USE_PBF"]:
    try:
        Pb = pbf_cache()
        if Pb is not None:
            all_rows.append(run_dataset("PBF-US1", Pb, multiclass=True, variants=["all planes"]))
    except Exception as ex:
        print("PBF-US1 skipped:", repr(ex))

res = pd.concat(all_rows, ignore_index=True)
res.to_csv(os.path.join(CFG["OUT"], "real_raw.csv"), index=False)
summ = (res.groupby(["dataset", "variant", "backbone", "training", "k", "method"])
           .agg(violation=("violation", "mean"), violation_sd=("violation", "std"),
                yield_=("yield_", "mean"), accepted=("accepted", "mean"), n=("violation", "size")).reset_index())
summ.to_csv(os.path.join(CFG["OUT"], "real_summary.csv"), index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 400)
print("\n=== Violation (target <= 0.10) and yield; CE training, fine-tuned backbone ===")
print(summ[(summ.training == "CE") & (summ.backbone == "fpdb_ft")]
      .pivot_table(index=["dataset", "variant", "k"], columns="method", values=["violation", "yield_"]).round(3).to_string())
tcols = [c for c in res.columns if c.startswith(("viol_", "yield_l", "yield_m", "yield_h"))]
tert = (res[(res.training == "CE") & (res.backbone == "fpdb_ft") & res.method.isin(["PASS", "A-PASS", "PASS-G3", "PASS-G2"])]
        .groupby(["dataset", "variant", "k", "method"])[tcols].mean().round(3))
tert.to_csv(os.path.join(CFG["OUT"], "real_tertiles.csv"))
print("\n=== Violation and yield by label-free scan tertile (low/mid/high top-20 score) ===")
print(tert.to_string())
if "model_kept" in res:
    print("\n=== A-PASS: share of evaluations that kept the quantile model (else it reduces to PASS) ===")
    print(res[res.method == "A-PASS"].groupby(["dataset", "variant", "backbone", "k"]).model_kept.mean().round(2).to_string())
print("\n=== PASS yield by backbone and training ===")
print(summ[summ.method == "PASS"].pivot_table(index=["dataset", "variant", "k"], columns=["backbone", "training"],
                                              values="yield_").round(3).to_string())

import matplotlib.pyplot as plt
COL = {"PASS-G3": "#008300", "PASS-G2": "#e87ba4", "A-PASS": "#6250d6", "PASS": "#2a78d6", "PASS-R": "#eb6834", "Pooled-rate": "#1baf7a", "Softmax>0.9": "#eda100", "Oracle": "#52514e"}
for (ds, var), d in summ[(summ.training == "CE") & (summ.backbone == "fpdb_ft")].groupby(["dataset", "variant"]):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    for mth, dm in d.groupby("method"):
        dm = dm.sort_values("k")
        if mth != "Oracle": ax[0].plot(dm.k, dm.violation, "-o", color=COL[mth], label=mth, lw=2)
        ax[1].plot(dm.k, dm.yield_, "-o", color=COL[mth], label=mth, lw=2)
    ax[0].axhline(CFG["DELTA"], color="k", ls="--", lw=1)
    ax[0].set_ylabel("share of test patients\nwith > k false acceptances"); ax[1].set_ylabel("yield: patients with\n>=1 correct accepted frame")
    for a in ax: a.set_xlabel("k (allowed false acceptances per scan)"); a.grid(axis="y", color="#e4e3df")
    ax[1].legend(frameon=False, fontsize=8); fig.suptitle(f"{ds} ({var})"); fig.tight_layout()
    fig.savefig(os.path.join(CFG["OUT"], f"fig_{ds}_{var}.png".replace(" ", "_")), dpi=200); plt.show()
print("\nAll outputs in", CFG["OUT"])
