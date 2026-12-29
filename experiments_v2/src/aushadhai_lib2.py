"""
AushadhAI (large-data version) - shared code for the GNN / ViT / Diffusion experiments.

All notebooks (nb7 ... nb14) import this one file, so every model is trained,
split, scored and saved in exactly the same way.  That is what makes the
comparison table fair.

Everything that matters is saved to Google Drive the moment it happens:
  * every 2 epochs  -> last.pt   (so a crash loses at most 2 epochs)
  * every new best  -> best.pt
  * every epoch     -> history.csv
  * every 5 epochs and at the end of each run -> the results table (CSV)
Re-running a notebook resumes where it stopped and skips finished runs.
"""
import os, io, json, time, math, glob, random, zlib, pickle, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Descriptors, Crippen, Lipinski, AllChem, DataStructs
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.stats import pearsonr, spearmanr, ks_2samp
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# 1. SETTINGS  (notebooks can change these through  A.CFG[...] = ...)
# --------------------------------------------------------------------------
CFG = dict(
    BASE="/content/drive/MyDrive/PMDM",   # your Drive folder
    WORK=None,                            # default: BASE/aai_large  (all new results go here)
    PMDM_CSV=None, CD_CSV=None,           # leave None = use WORK/large_data/*.csv
    MAX_PER_DATASET=None,                 # e.g. 2000 = quick run on a random subset of each dataset
    SEEDS=[0, 1, 2],                      # 3 repeats -> mean +- std in the final table
    EPOCHS=60, PATIENCE=10, BATCH=64, AMP=True,
    LR=1e-3, VIT_LR=3e-4, WD=1e-4,
    TEST_FRAC=0.20, VAL_FRAC=0.15,
    IMG=112, N_AUG=3,                     # picture size (multiple of 16), pictures per molecule (1 plain + rotated)
    VIT_BACKBONE="pretrained",            # "pretrained" (ImageNet ViT-tiny) or "scratch"
    DIFF_T=100, DIFF_STEPS=25, DIFF_SAMPLES=8, DIFF_REPEAT=8, DIFF_LAMBDA=0.5,
    CKPT_EVERY=2, LOG_EVERY=5,
)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EXPERIMENTS = {  # id: (train data, test data)
    1: ("CrossDocked", "CrossDocked"),
    2: ("Our PMDM data", "Our PMDM data"),
    3: ("Our PMDM data", "CrossDocked"),
    4: ("CrossDocked", "Our PMDM data"),
    5: ("Combined", "Combined"),
}
CD, PM = "CrossDocked", "Our PMDM data"
METRICS_TEXT = "MAE, RMSE, R2, Pearson r, Spearman rho (target = QED)"

KINDS = {
    "gnn": dict(name="GNN", comb="GNN only", enc="GNN", diff="No", nb="nb8",
        desc="Reads the molecule as a graph (atoms = dots, bonds = lines) and predicts QED. "
             "This is the model you already built; we re-run it here so it is scored exactly like the others."),
    "vit": dict(name="ViT", comb="ViT only", enc="ViT", diff="No", nb="nb9",
        desc="Draws the molecule as a small picture and lets a Vision Transformer 'look' at it "
             "(it cuts the picture into patches and learns which patches matter) to predict QED."),
    "vit_diff": dict(name="ViT + Diffusion", comb="ViT encoder + diffusion head", enc="ViT", diff="Yes", nb="nb10",
        desc="Same picture-reading ViT, but the final answer comes from a diffusion step: "
             "start from random noise and clean it up, guided by the molecule, until it becomes a QED value."),
    "gnn_diff": dict(name="GNN + Diffusion", comb="GNN encoder + diffusion head", enc="GNN", diff="Yes", nb="nb11",
        desc="Same graph-reading GNN, but the final answer comes from the diffusion step (noise cleaned into a QED value)."),
    "gnn_vit": dict(name="GNN + ViT", comb="GNN and ViT fused (embeddings joined)", enc="GNN+ViT", diff="No", nb="nb12",
        desc="Uses both views of the molecule: the graph (GNN) and the picture (ViT). "
             "Their summaries are joined together before predicting QED."),
    "gnn_vit_diff": dict(name="GNN + ViT + Diffusion", comb="GNN and ViT fused + diffusion head", enc="GNN+ViT", diff="Yes", nb="nb13",
        desc="Both views (graph + picture) joined together, then the diffusion step produces the QED value. The biggest combination."),
}

# "Diffusion alone" = PMDM itself. We do not re-run it: its results come from the PMDM paper
# (Huang et al., Nature Communications 2024, Table 1: 10,000 molecules, 100 per CrossDocked test pocket).
PMDM_PAPER = pd.DataFrame([
    ["PMDM (diffusion alone)", "-7.572 +- 2.50", "0.628", "0.594 +- 0.12", "0.611 +- 0.16", "4.975 +- 0.16", "0.301 +- 1.01", "0.709 +- 0.10", "906 +- 110"],
    ["CrossDocked test set (reference)", "-7.024", "-", "0.466", "0.725", "1.413", "0.929", "-", "-"],
], columns=["Model", "Vina score (kcal/mol, lower better)", "High affinity", "QED", "SA", "Lipinski", "LogP", "Diversity", "Seconds per 100 molecules"])

COLS = ["experiment", "exp_id", "train_dataset", "test_dataset", "model_name", "combination",
        "encoder", "diffusion", "seed", "n_train", "n_val", "n_test", "metrics_evaluated",
        "mae", "rmse", "r2", "pearson", "spearman", "grade", "best_epoch", "epochs_done",
        "best_val_mae", "params", "train_minutes", "vit_backbone", "status", "updated",
        "r2_CD_part", "r2_PMDM_part", "notes", "model_key", "checkpoint_dir"]


# --------------------------------------------------------------------------
# 2. PATH + SAFE-SAVE HELPERS
# --------------------------------------------------------------------------
def work_dir():
    return CFG["WORK"] or os.path.join(CFG["BASE"], "aai_large")


def P(*parts):
    """Path inside the work folder; the folder is created automatically."""
    p = os.path.join(work_dir(), *parts)
    d = p if os.path.splitext(p)[1] == "" else os.path.dirname(p)
    os.makedirs(d, exist_ok=True)
    return p


def _atomic_write_bytes(path, writer):
    """Write to a temp file then rename, so a crash never leaves a half-written file."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        writer(f)
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass
    os.replace(tmp, path)


def safe_save_csv(df, path):
    _atomic_write_bytes(path, lambda f: f.write(df.to_csv(index=False).encode()))


def safe_save_torch(obj, path):
    _atomic_write_bytes(path, lambda f: torch.save(obj, f))


def safe_save_text(text, path):
    _atomic_write_bytes(path, lambda f: f.write(text.encode()))


def _show(obj):
    try:
        from IPython.display import display
        display(obj)
    except Exception:
        print(obj)


# --------------------------------------------------------------------------
# 3. DATA
# --------------------------------------------------------------------------
def _find_col(df, keys, contains=None):
    low = {c.lower().strip(): c for c in df.columns}
    for k in keys:
        if k in low:
            return low[k]
    if contains:
        for lc, c in low.items():
            if contains in lc:
                return c
    return None


def canon(smi):
    try:
        m = Chem.MolFromSmiles(str(smi))
        return Chem.MolToSmiles(m) if m is not None else None
    except Exception:
        return None


def read_dataset(csv_path, source_name):
    """Read a CSV -> clean table [smiles, qed, source] + small stats dict."""
    raw = pd.read_csv(csv_path)
    if "valid" in raw.columns:                      # same rule as your nb5: keep only valid molecules
        v = raw["valid"].astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
        raw = raw[v.fillna(False)].reset_index(drop=True)
    scol = _find_col(raw, ["smiles", "smile", "canonical_smiles", "ligand_smiles"], contains="smiles")
    if scol is None:
        raise ValueError(f"No SMILES column in {csv_path}. Columns found: {list(raw.columns)}")
    qcol = _find_col(raw, ["qed"], contains="qed")
    df = pd.DataFrame({"smiles": raw[scol].astype(str)})
    df["smiles"] = df["smiles"].map(canon)
    n_raw = len(df)
    ok = df["smiles"].notna()
    if qcol is not None:
        df["qed"] = pd.to_numeric(raw[qcol], errors="coerce")
    else:
        df["qed"] = np.nan
    df = df[ok].copy()
    need = df["qed"].isna() | (df["qed"] < 0) | (df["qed"] > 1)
    if need.any():
        df.loc[need, "qed"] = df.loc[need, "smiles"].map(lambda s: QED.qed(Chem.MolFromSmiles(s)))
    n_valid = len(df)
    df = df.drop_duplicates("smiles").reset_index(drop=True)
    df["source"] = source_name
    stats = dict(file=os.path.basename(csv_path), n_rows=n_raw, n_valid=n_valid, n_unique=len(df))
    return df, stats


def locate_csvs():
    """Look inside your PMDM Drive folder for the two dataset files."""
    base = CFG["BASE"]
    skip = {"checkpoints", "runs", "wheels", "repo", "vit_gnn_experiments", "aai_large", "demo_outputs",
            "my_model", "my_model_v2", "__pycache__", ".ipynb_checkpoints"}
    found = []
    for root, dirs, files in os.walk(base):
        depth = root[len(base):].count(os.sep)
        dirs[:] = [d for d in dirs if d not in skip] if depth < 3 else []
        for fn in files:
            if fn.lower().endswith(".csv"):
                path = os.path.join(root, fn)
                try:
                    head = pd.read_csv(path, nrows=3)
                    has_smiles = _find_col(head, ["smiles"], contains="smiles") is not None
                    n = sum(1 for _ in open(path, "rb")) - 1
                except Exception:
                    continue
                found.append(dict(path=path, rows=n, has_smiles=has_smiles))
    return pd.DataFrame(found)


def resolve_csvs():
    """Large-data version: the two CSVs made by L01 (CrossDocked) and L02 (PMDM) in WORK/large_data."""
    ld = os.path.join(work_dir(), "large_data")
    pm_def, cd_def = os.path.join(ld, "pmdm_large.csv"), os.path.join(ld, "crossdocked_large.csv")
    pm = CFG["PMDM_CSV"] or (pm_def if os.path.exists(pm_def) else None)
    cd = CFG["CD_CSV"] or (cd_def if os.path.exists(cd_def) else None)
    if pm and cd:
        return pm, cd
    print("CSV files with a SMILES column that I could see inside", CFG["BASE"])
    cands = locate_csvs()
    _show(cands if len(cands) else "none found - is Drive mounted and BASE correct?")
    raise RuntimeError(
        f"Missing: {'PMDM csv ' if not pm else ''}{'CrossDocked csv' if not cd else ''}\n"
        f"Expected PMDM file       : {pm_def}   (made by notebook L02)\n"
        f"Expected CrossDocked file: {cd_def}   (made by notebook L01)\n"
        "Run L01 and L02 first, or point to your own files:\n"
        "  A.CFG['PMDM_CSV'] = '...'\n  A.CFG['CD_CSV'] = '...'")


DATA = {}


def load_data(verbose=True):
    pm_path, cd_path = resolve_csvs()
    cd, s1 = read_dataset(cd_path, CD)
    pm, s2 = read_dataset(pm_path, PM)
    mx = CFG.get("MAX_PER_DATASET")
    if mx:
        cd = cd.sample(min(mx, len(cd)), random_state=0).reset_index(drop=True)
        pm = pm.sample(min(mx, len(pm)), random_state=0).reset_index(drop=True)
        print(f"(quick mode: using at most {mx} molecules per dataset)")
    DATA.clear()
    DATA[CD], DATA[PM] = cd, pm
    DATA["_stats"] = {CD: s1, PM: s2}
    if verbose:
        print(f"CrossDocked file : {cd_path}\n   {s1}")
        print(f"PMDM file        : {pm_path}\n   {s2}")
    uni = pd.concat([cd, pm], ignore_index=True)
    safe_save_csv(uni, P("results", "unified_dataset.csv"))
    return DATA


def make_split(exp, seed):
    cd, pm = DATA[CD], DATA[PM]
    te_frac, va_frac = CFG["TEST_FRAC"], CFG["VAL_FRAC"]
    if exp in (1, 2):
        df = cd if exp == 1 else pm
        trv, te = train_test_split(df, test_size=te_frac, random_state=seed)
        tr, va = train_test_split(trv, test_size=va_frac, random_state=seed)
    elif exp in (3, 4):
        src, tgt = (pm, cd) if exp == 3 else (cd, pm)
        tr, va = train_test_split(src, test_size=va_frac, random_state=seed)
        te = tgt[~tgt.smiles.isin(set(src.smiles))]          # no molecule appears in both train and test
    else:
        comb = pd.concat([cd, pm], ignore_index=True).drop_duplicates("smiles")
        trv, te = train_test_split(comb, test_size=te_frac, random_state=seed, stratify=comb.source)
        tr, va = train_test_split(trv, test_size=va_frac, random_state=seed, stratify=trv.source)
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


# --------------------------------------------------------------------------
# 4. MOLECULE -> GRAPH  and  MOLECULE -> PICTURE
# --------------------------------------------------------------------------
_SYM = ["C", "N", "O", "F", "S", "Cl", "Br", "P", "I"]
_HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3,
        Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2]


def _onehot(v, choices, other=True):
    out = [1.0 if v == c else 0.0 for c in choices]
    if other:
        out.append(0.0 if any(out) else 1.0)
    return out


def atom_features(a):
    return (_onehot(a.GetSymbol(), _SYM) + _onehot(a.GetHybridization(), _HYB)
            + _onehot(min(a.GetDegree(), 5), list(range(6)), other=False)
            + [float(a.GetFormalCharge()), float(a.GetIsAromatic()), float(a.IsInRing())]
            + _onehot(min(a.GetTotalNumHs(), 4), list(range(5)), other=False)
            + [a.GetMass() / 100.0])


FDIM = len(atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))


def to_graph(smi):
    m = Chem.MolFromSmiles(smi)
    x = torch.tensor([atom_features(a) for a in m.GetAtoms()], dtype=torch.float32)
    src, dst = [], []
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        src += [i, j]; dst += [j, i]
    ei = torch.tensor([src, dst], dtype=torch.long) if src else torch.zeros((2, 0), dtype=torch.long)
    return x, ei


def render_mol(mol, size, rot=0.0):
    d = rdMolDraw2D.MolDraw2DCairo(size, size)
    o = d.drawOptions()
    o.rotate = float(rot)
    o.bondLineWidth = 2
    o.clearBackground = True
    d.DrawMolecule(mol)
    d.FinishDrawing()
    return np.array(Image.open(io.BytesIO(d.GetDrawingText())).convert("L"), dtype=np.uint8)


def make_pictures(smi, size, k):
    """k pictures per molecule: #0 = plain drawing; others = rotated / re-ordered (training augmentation)."""
    rng = np.random.RandomState(zlib.crc32(smi.encode()) % (2 ** 31))
    m0 = Chem.MolFromSmiles(smi)
    imgs = [render_mol(m0, size, 0.0)]
    for _ in range(k - 1):
        try:
            m = Chem.MolFromSmiles(Chem.MolToSmiles(m0, doRandom=True))
        except Exception:
            m = m0
        imgs.append(render_mol(m, size, rng.uniform(0, 360)))
    return np.stack(imgs)


def _render_job(args):
    smi, size, k = args
    try:
        return smi, make_pictures(smi, size, k)
    except Exception:
        return smi, None


class FeatureStore:
    """Graphs are cheap (made on the fly). Pictures are drawn once, in parallel, and cached in Drive in shards."""
    def __init__(self):
        self.graphs, self.imgs = {}, {}
        self._loaded = False

    def _shards(self):
        return sorted(glob.glob(P("cache") + f"/pics_{CFG['IMG']}_{CFG['N_AUG']}_*.pkl"))

    def ensure(self, smiles, need_img):
        for s in smiles:
            if s not in self.graphs:
                self.graphs[s] = to_graph(s)
        if not need_img:
            return
        if not self._loaded:
            self._loaded = True
            for f in self._shards():
                try:
                    self.imgs.update(pickle.load(open(f, "rb")))
                except Exception:
                    pass
        miss = [s for s in dict.fromkeys(smiles) if s not in self.imgs]
        if not miss:
            return
        print(f"drawing {len(miss)} molecule pictures (one-time; saved to Drive in pieces, so it can resume) ...")
        import multiprocessing as mp
        size, k, chunk = CFG["IMG"], CFG["N_AUG"], 1000
        try:
            pool = mp.get_context("fork").Pool(max(1, os.cpu_count() or 1))
        except Exception:
            pool = None
        try:
            for i in range(0, len(miss), chunk):
                jobs = [(s, size, k) for s in miss[i:i + chunk]]
                res = pool.map(_render_job, jobs) if pool else [_render_job(j) for j in jobs]
                new = {s: a for s, a in res if a is not None}
                self.imgs.update(new)
                _atomic_write_bytes(P("cache", f"pics_{size}_{k}_{time.time_ns()}.pkl"), lambda f: pickle.dump(new, f))
                print(f"   pictures {min(i + chunk, len(miss))}/{len(miss)}")
        finally:
            if pool:
                pool.close()


FEATS = FeatureStore()


def collate(smis, ys, need_graph, need_img, train):
    b = {"y": torch.tensor(np.asarray(ys, dtype=np.float32)).to(DEV)}
    if need_graph:
        xs, src, dst, bidx, off = [], [], [], [], 0
        for i, s in enumerate(smis):
            x, ei = FEATS.graphs[s]
            xs.append(x); src.append(ei[0] + off); dst.append(ei[1] + off)
            bidx.append(torch.full((x.shape[0],), i, dtype=torch.long)); off += x.shape[0]
        loops = torch.arange(off)
        src = torch.cat(src + [loops]); dst = torch.cat(dst + [loops])
        deg = torch.bincount(dst, minlength=off).float()
        w = deg[src].rsqrt() * deg[dst].rsqrt()
        b.update(x=torch.cat(xs).to(DEV), src=src.to(DEV), dst=dst.to(DEV), w=w.to(DEV),
                 batch=torch.cat(bidx).to(DEV), n_graphs=len(smis))
    if need_img:
        k = CFG["N_AUG"]
        arr = np.stack([FEATS.imgs[s][np.random.randint(k) if train else 0] for s in smis])
        b["img"] = torch.from_numpy(arr).to(DEV)
    return b


# --------------------------------------------------------------------------
# 5. MODELS
# --------------------------------------------------------------------------
class GCNLayer(nn.Module):
    """Graph convolution: every atom averages its neighbours' messages (same idea as PyG GCNConv)."""
    def __init__(self, din, dout, p=0.2):
        super().__init__()
        self.lin, self.bn, self.drop = nn.Linear(din, dout), nn.BatchNorm1d(dout), nn.Dropout(p)

    def forward(self, x, src, dst, w):
        h = self.lin(x)
        out = torch.zeros_like(h).index_add_(0, dst, h[src] * w.unsqueeze(1))
        return self.drop(F.relu(self.bn(out)))


class GNNEnc(nn.Module):
    out_dim = 128
    def __init__(self, fdim, h=128, layers=4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(fdim, h), nn.ReLU())
        self.layers = nn.ModuleList([GCNLayer(h, h) for _ in range(layers)])

    def forward(self, b):
        x = self.inp(b["x"])
        for l in self.layers:
            x = l(x, b["src"], b["dst"], b["w"])
        n = b["n_graphs"]
        pooled = torch.zeros(n, x.shape[1], device=x.device).index_add_(0, b["batch"], x)
        cnt = torch.bincount(b["batch"], minlength=n).clamp(min=1).unsqueeze(1).float()
        return pooled / cnt


class ViTScratch(nn.Module):
    def __init__(self, img, dim=128, depth=4, heads=4, patch=16):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, patch, patch)
        n = (img // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, n + 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, 0.1, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.num_features = dim

    def forward(self, x):
        t = self.patch(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos
        return self.norm(self.enc(t))[:, 0]


_VIT_USED = {"name": None}


def make_vit_backbone(pretrained_weights):
    """Returns (backbone, label). Falls back to a from-scratch ViT if the pretrained one can't be loaded."""
    img = CFG["IMG"]
    if CFG["VIT_BACKBONE"] == "pretrained":
        try:
            import timm
            m = timm.create_model("vit_tiny_patch16_224.augreg_in21k_ft_in1k",
                                  pretrained=pretrained_weights, num_classes=0, img_size=img)
            return m, "ViT-tiny (ImageNet pretrained)" if pretrained_weights else "ViT-tiny (pretrained)"
        except Exception as e:
            print("pretrained ViT not available -> using ViT trained from scratch. Reason:", str(e)[:120])
    return ViTScratch(img), "ViT (from scratch)"


class ViTEnc(nn.Module):
    out_dim = 128
    def __init__(self, pretrained_weights=True, force_scratch=False):
        super().__init__()
        if force_scratch:
            self.backbone, self.label = ViTScratch(CFG["IMG"]), "ViT (from scratch)"
        else:
            self.backbone, self.label = make_vit_backbone(pretrained_weights)
        self.proj = nn.Sequential(nn.Linear(self.backbone.num_features, 128), nn.ReLU())

    def forward(self, b):
        x = b["img"].float().div(255.0).unsqueeze(1).repeat(1, 3, 1, 1)
        x = (x - 0.5) / 0.5
        with _autocast(x.is_cuda and CFG.get("AMP", True)):
            f = self.backbone(x)
        return self.proj(f.float())


def _autocast(enabled):
    return torch.autocast("cuda", dtype=torch.float16, enabled=bool(enabled))


def _make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=bool(enabled))
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=bool(enabled))


class RegHead(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, z):
        return torch.sigmoid(self.net(z)).squeeze(1)


class DiffHead(nn.Module):
    """
    Diffusion head (conditional DDPM on the QED number).
      training : add noise to the true QED, teach a small net to predict that noise, given the molecule embedding.
      predicting: start from pure noise, remove noise step by step (DDIM), several times, and average.
    """
    def __init__(self, zdim=128):
        super().__init__()
        T = CFG["DIFF_T"]
        betas = torch.linspace(1e-3, 0.1, T)
        self.register_buffer("ab", torch.cumprod(1 - betas, 0))
        self.net = nn.Sequential(nn.Linear(1 + 32 + zdim, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                                 nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1))
        self.register_buffer("freqs", torch.exp(-math.log(1000.0) * torch.arange(16) / 16))

    def temb(self, t):
        a = t.float().unsqueeze(1) * self.freqs.unsqueeze(0)
        return torch.cat([a.sin(), a.cos()], 1)

    def eps(self, y, t, z):
        return self.net(torch.cat([y, self.temb(t), z], 1))

    def loss(self, z, qed):
        r = CFG["DIFF_REPEAT"]
        z, y0 = z.repeat(r, 1), (2 * qed - 1).repeat(r).unsqueeze(1)
        t = torch.randint(0, CFG["DIFF_T"], (len(z),), device=z.device)
        e = torch.randn_like(y0)
        ab = self.ab[t].unsqueeze(1)
        yt = ab.sqrt() * y0 + (1 - ab).sqrt() * e
        return F.mse_loss(self.eps(yt, t, z), e)

    @torch.no_grad()
    def sample(self, z, gen=None):
        S, steps, T = CFG["DIFF_SAMPLES"], CFG["DIFF_STEPS"], CFG["DIFF_T"]
        B = len(z)
        zr = z.repeat(S, 1)
        y = torch.randn(len(zr), 1, device=z.device, generator=gen)
        ts = torch.linspace(T - 1, 0, steps).long().tolist()
        y0h = y
        for i, t in enumerate(ts):
            tt = torch.full((len(zr),), t, device=z.device, dtype=torch.long)
            e = self.eps(y, tt, zr)
            ab = self.ab[t]
            y0h = ((y - (1 - ab).sqrt() * e) / ab.sqrt()).clamp(-1, 1)
            if i + 1 < len(ts):
                abp = self.ab[ts[i + 1]]
                y = abp.sqrt() * y0h + (1 - abp).sqrt() * e
        q = ((y0h + 1) / 2).clamp(0, 1).view(S, B)
        return q.mean(0), q.std(0)


class MolModel(nn.Module):
    def __init__(self, kind, fdim=FDIM, pretrained_weights=True, force_scratch=False):
        super().__init__()
        self.kind = kind
        self.use_gnn, self.use_vit, self.use_diff = "gnn" in kind, "vit" in kind, kind.endswith("diff")
        self.gnn = GNNEnc(fdim) if self.use_gnn else None
        self.vit = ViTEnc(pretrained_weights, force_scratch) if self.use_vit else None
        self.fuse = (nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2))
                     if self.use_gnn and self.use_vit else None)
        self.reg = RegHead(128)                 # plain head (also used as a helper signal for diffusion models)
        self.diff = DiffHead(128) if self.use_diff else None
        self.vit_label = self.vit.label if self.vit else "-"

    @property
    def need_graph(self): return self.use_gnn
    @property
    def need_img(self): return self.use_vit

    def embed(self, b):
        zs = []
        if self.use_gnn: zs.append(self.gnn(b))
        if self.use_vit: zs.append(self.vit(b))
        return self.fuse(torch.cat(zs, 1)) if self.fuse is not None else zs[0]

    def loss(self, b):
        z = self.embed(b)
        if self.use_diff:
            return self.diff.loss(z, b["y"]) + CFG["DIFF_LAMBDA"] * F.mse_loss(self.reg(z), b["y"])
        return F.mse_loss(self.reg(z), b["y"])

    @torch.no_grad()
    def predict(self, b, gen=None):
        z = self.embed(b)
        if self.use_diff:
            return self.diff.sample(z, gen)
        p = self.reg(z)
        return p, torch.zeros_like(p)


# --------------------------------------------------------------------------
# 6. METRICS + RESULTS TABLE (autosaved)
# --------------------------------------------------------------------------
def grade(r2):
    return "Excellent" if r2 >= 0.8 else "Good" if r2 >= 0.5 else "Fair" if r2 >= 0.3 else "Poor"


def calc_metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    out = dict(mae=float(mean_absolute_error(y, p)), rmse=float(math.sqrt(mean_squared_error(y, p))),
               r2=float(r2_score(y, p)))
    try:
        out["pearson"] = float(pearsonr(y, p)[0]); out["spearman"] = float(spearmanr(y, p)[0])
    except Exception:
        out["pearson"] = out["spearman"] = float("nan")
    return out


class ResultsStore:
    """One CSV per model (single writer) + a master CSV/HTML rebuilt from all of them after every save."""
    def __init__(self, kind):
        self.kind = kind
        self.path = P("results", "by_model", f"{kind}_results.csv")
        self.df = pd.read_csv(self.path) if os.path.exists(self.path) else pd.DataFrame(columns=COLS)

    def key(self, exp, seed): return f"{self.kind}|exp{exp}|seed{seed}"

    def is_done(self, exp, seed):
        r = self.df[self.df.model_key == self.key(exp, seed)]
        return len(r) > 0 and r.iloc[0]["status"] == "done"

    def upsert(self, row):
        row = {c: row.get(c, np.nan) for c in COLS}
        row["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        k = row["model_key"]
        self.df = self.df[self.df.model_key != k]
        self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True)
        self.df = self.df.sort_values(["exp_id", "seed"]).reset_index(drop=True)
        safe_save_csv(self.df, self.path)
        rebuild_master()

    def view(self):
        cols = ["experiment", "train_dataset", "test_dataset", "model_name", "combination", "seed", "n_train",
                "n_test", "metrics_evaluated", "mae", "rmse", "r2", "pearson", "spearman", "grade", "status"]
        return self.df[cols].round(4)


def load_all_results():
    files = glob.glob(P("results", "by_model") + "/*_results.csv")
    dfs = [pd.read_csv(f) for f in files]
    dfs = [d for d in dfs if len(d)]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=COLS)


def rebuild_master():
    df = load_all_results()
    if len(df) == 0:
        return df
    order = {k: i for i, k in enumerate(KINDS)}
    df["_o"] = df.model_name.map({v["name"]: order[k] for k, v in KINDS.items()})
    df = df.sort_values(["_o", "exp_id", "seed"]).drop(columns="_o").reset_index(drop=True)
    safe_save_csv(df[COLS], P("results", "master_results.csv"))
    try:
        show = df[[c for c in COLS if c not in ("model_key", "checkpoint_dir")]].round(4)
        safe_save_text("<meta charset='utf-8'><style>body{font-family:sans-serif}table{border-collapse:collapse;font-size:13px}"
                       "td,th{border:1px solid #ccc;padding:4px 8px}th{background:#f0f0f0}</style>"
                       "<h2>AushadhAI - master results (auto-saved)</h2>" + show.to_html(index=False),
                       P("results", "master_results.html"))
    except Exception:
        pass
    return df


# --------------------------------------------------------------------------
# 7. TRAINING ONE RUN (with checkpoint + resume)
# --------------------------------------------------------------------------
def _predict_df(model, df, bs=128):
    model.eval()
    gen = torch.Generator(device=DEV).manual_seed(1234)
    ys, ps, ss = [], [], []
    for i in range(0, len(df), bs):
        ch = df.iloc[i:i + bs]
        b = collate(ch.smiles.tolist(), ch.qed.values, model.need_graph, model.need_img, False)
        p, s = model.predict(b, gen)
        ys.append(ch.qed.values); ps.append(p.cpu().numpy()); ss.append(s.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(ss)


def _make_opt(model):
    vit_p = [p for n, p in model.named_parameters() if n.startswith("vit.backbone")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("vit.backbone")]
    groups = [{"params": rest, "lr": CFG["LR"]}]
    if vit_p:
        groups.append({"params": vit_p, "lr": CFG["VIT_LR"]})
    opt = torch.optim.AdamW(groups, weight_decay=CFG["WD"])
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    return opt, sch


def train_one(kind, exp, seed, store):
    info = KINDS[kind]
    if store.is_done(exp, seed):
        print(f"[skip] {info['name']} | Exp {exp} | seed {seed} already finished")
        return
    tr_n, te_n = EXPERIMENTS[exp]
    ck = P("checkpoints", kind, f"exp{exp}_seed{seed}")
    tr, va, te = make_split(exp, seed)
    FEATS.ensure(pd.concat([tr, va, te]).smiles.tolist(), need_img=("vit" in kind))

    meta_path = os.path.join(ck, "meta.json")
    resume = os.path.exists(os.path.join(ck, "last.pt")) and os.path.exists(meta_path)
    force_scratch = False
    if resume:
        meta = json.load(open(meta_path))
        force_scratch = meta.get("force_scratch", False)
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model = MolModel(kind, pretrained_weights=not resume, force_scratch=force_scratch).to(DEV)
    if model.use_vit and not force_scratch and "scratch" in model.vit_label:
        force_scratch = True
    opt, sch = _make_opt(model)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    state = dict(epoch=0, best_val=1e9, best_epoch=0, bad=0, elapsed=0.0, finished=False)
    if resume:
        ckpt = torch.load(os.path.join(ck, "last.pt"), map_location=DEV)
        model.load_state_dict(ckpt["model"]); opt.load_state_dict(ckpt["opt"]); sch.load_state_dict(ckpt["sch"])
        state = ckpt["state"]
        print(f"[resume] {info['name']} | Exp {exp} | seed {seed} from epoch {state['epoch']}")
    else:
        safe_save_text(json.dumps(dict(force_scratch=force_scratch, kind=kind)), meta_path)

    base_row = dict(experiment=f"Exp {exp}: {tr_n} -> {te_n}", exp_id=exp, train_dataset=tr_n, test_dataset=te_n,
                    model_name=info["name"], combination=info["comb"], encoder=info["enc"], diffusion=info["diff"],
                    seed=seed, n_train=len(tr), n_val=len(va), n_test=len(te), metrics_evaluated=METRICS_TEXT,
                    params=params, vit_backbone=model.vit_label, model_key=store.key(exp, seed), checkpoint_dir=ck)
    store.upsert({**base_row, "status": "running", "epochs_done": state["epoch"]})

    hist_path = os.path.join(ck, "history.csv")
    hist = pd.read_csv(hist_path) if (resume and os.path.exists(hist_path)) else pd.DataFrame(
        columns=["epoch", "train_loss", "val_mae", "val_r2", "lr"])
    bs, t0 = CFG["BATCH"], time.time()
    need_g, need_i = model.need_graph, model.need_img
    scaler = _make_scaler(DEV.type == "cuda" and need_i and CFG.get("AMP", True))

    while state["epoch"] < CFG["EPOCHS"] and not state["finished"]:
        ep = state["epoch"] + 1
        torch.manual_seed(seed * 1000 + ep); np.random.seed(seed * 1000 + ep)
        model.train()
        perm, losses = np.random.permutation(len(tr)), []
        for i in range(0, len(perm), bs):
            ch = tr.iloc[perm[i:i + bs]]
            if len(ch) < 2:
                continue
            b = collate(ch.smiles.tolist(), ch.qed.values, need_g, need_i, True)
            opt.zero_grad()
            loss = model.loss(b)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        yv, pv, _ = _predict_df(model, va)
        vm = calc_metrics(yv, pv)
        sch.step(vm["mae"])
        state["epoch"] = ep
        state["elapsed"] += time.time() - t0; t0 = time.time()
        improved = vm["mae"] < state["best_val"] - 1e-6
        if improved:
            state.update(best_val=vm["mae"], best_epoch=ep, bad=0)
            safe_save_torch({"model": model.state_dict(), "kind": kind, "vit_label": model.vit_label,
                             "epoch": ep, "val_mae": vm["mae"]}, os.path.join(ck, "best.pt"))
        else:
            state["bad"] += 1
        hist.loc[len(hist)] = [ep, float(np.mean(losses)), vm["mae"], vm["r2"], opt.param_groups[0]["lr"]]
        safe_save_csv(hist, hist_path)
        stop = state["bad"] >= CFG["PATIENCE"] or ep >= CFG["EPOCHS"]
        if stop:
            state["finished"] = True
        if ep % CFG["CKPT_EVERY"] == 0 or stop:
            safe_save_torch({"model": model.state_dict(), "opt": opt.state_dict(),
                             "sch": sch.state_dict(), "state": state}, os.path.join(ck, "last.pt"))
        if ep % CFG["LOG_EVERY"] == 0 or stop:
            print(f"  {info['name']} | Exp {exp} | seed {seed} | epoch {ep}/{CFG['EPOCHS']} | "
                  f"loss {np.mean(losses):.4f} | val MAE {vm['mae']:.4f} | val R2 {vm['r2']:.3f} | best epoch {state['best_epoch']}")
            store.upsert({**base_row, "status": "running", "epochs_done": ep, "best_epoch": state["best_epoch"],
                          "best_val_mae": state["best_val"], "train_minutes": state["elapsed"] / 60})

    # ---- final test with the best checkpoint
    best = torch.load(os.path.join(ck, "best.pt"), map_location=DEV)
    model.load_state_dict(best["model"])
    yt, pt, st = _predict_df(model, te)
    m = calc_metrics(yt, pt)
    extra = {}
    if exp == 5:
        src = te.source.values
        for nm, col in ((CD, "r2_CD_part"), (PM, "r2_PMDM_part")):
            mask = src == nm
            if mask.sum() > 2:
                extra[col] = float(r2_score(yt[mask], pt[mask]))
    pdir = P("results", "preds", kind)
    safe_save_csv(pd.DataFrame({"smiles": te.smiles, "source": te.source, "qed_true": yt, "qed_pred": pt,
                                "pred_std": st}), os.path.join(pdir, f"exp{exp}_seed{seed}.csv"))
    store.upsert({**base_row, **m, **extra, "grade": grade(m["r2"]), "status": "done",
                  "epochs_done": state["epoch"], "best_epoch": state["best_epoch"], "best_val_mae": state["best_val"],
                  "train_minutes": state["elapsed"] / 60})
    print(f"[done] {info['name']} | Exp {exp} ({tr_n} -> {te_n}) | seed {seed} | "
          f"MAE {m['mae']:.4f} | R2 {m['r2']:.4f} | {grade(m['r2'])}")


def run_model(kind, exps=(1, 2, 3, 4, 5), seeds=None):
    """Run every experiment for one model. Safe to re-run: finished runs are skipped, unfinished ones resume."""
    seeds = seeds or CFG["SEEDS"]
    if not DATA:
        load_data()
    store = ResultsStore(kind)
    failed = []
    for seed in seeds:
        for exp in exps:
            try:
                train_one(kind, exp, seed, store)
            except KeyboardInterrupt:
                print("Stopped by you. Everything so far is saved - run this cell again to continue.")
                raise
            except Exception as e:
                import traceback; traceback.print_exc()
                tr_n, te_n = EXPERIMENTS[exp]
                store.upsert(dict(experiment=f"Exp {exp}: {tr_n} -> {te_n}", exp_id=exp, train_dataset=tr_n,
                                  test_dataset=te_n, model_name=KINDS[kind]["name"], combination=KINDS[kind]["comb"],
                                  encoder=KINDS[kind]["enc"], diffusion=KINDS[kind]["diff"], seed=seed,
                                  metrics_evaluated=METRICS_TEXT, status="failed", notes=str(e)[:200],
                                  model_key=store.key(exp, seed)))
                failed.append((exp, seed))
        _show(store.view())
    if failed:
        print("Some runs failed (see red text above):", failed)
    return store


# --------------------------------------------------------------------------
# 8. TABLES, PLOTS, DOCS
# --------------------------------------------------------------------------
def summary_table(df=None):
    """mean +- std over seeds, one row per model x experiment."""
    df = load_all_results() if df is None else df
    d = df[df.status == "done"].copy()
    if len(d) == 0:
        return pd.DataFrame()
    g = d.groupby(["exp_id", "experiment", "train_dataset", "test_dataset", "model_name", "combination"], sort=False)
    out = g.agg(n_seeds=("seed", "nunique"), n_train=("n_train", "mean"), n_test=("n_test", "mean"),
                mae_mean=("mae", "mean"), mae_std=("mae", "std"), rmse_mean=("rmse", "mean"),
                r2_mean=("r2", "mean"), r2_std=("r2", "std"), pearson_mean=("pearson", "mean"),
                spearman_mean=("spearman", "mean")).reset_index()
    out["metrics_evaluated"] = METRICS_TEXT
    out["grade"] = out.r2_mean.map(grade)
    order = {v["name"]: i for i, v in enumerate(KINDS.values())}
    out["_o"] = out.model_name.map(order)
    return out.sort_values(["exp_id", "_o"]).drop(columns="_o").reset_index(drop=True)


def plot_pred_vs_true(kind, seed=0):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 5, figsize=(20, 4))
    for exp, ax in zip(range(1, 6), axs):
        f = P("results", "preds", kind, f"exp{exp}_seed{seed}.csv")
        if not os.path.exists(f):
            ax.set_title(f"Exp {exp}: not run yet"); continue
        d = pd.read_csv(f)
        ax.scatter(d.qed_true, d.qed_pred, s=8, alpha=.6)
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        r2 = r2_score(d.qed_true, d.qed_pred)
        ax.set_title(f"Exp {exp}: {EXPERIMENTS[exp][0]} ->\n{EXPERIMENTS[exp][1]}   R2={r2:.2f}", fontsize=9)
        ax.set_xlabel("true QED"); ax.set_ylabel("predicted QED"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.suptitle(f"{KINDS[kind]['name']}: predicted vs true QED (closer to the dashed line = better)")
    fig.tight_layout()
    out = P("results", "plots", f"{kind}_pred_vs_true.png")
    fig.savefig(out, dpi=130)
    try:
        from IPython.display import Image as IPImage
        _show(IPImage(out))
    except Exception:
        pass
    return out


def _md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and math.isnan(v)) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def write_doc(kind):
    """Plain-language documentation of this model's results, saved to Drive/docs."""
    info = KINDS[kind]
    s = ResultsStore(kind).df
    d = s[s.status == "done"]
    lines = [f"# {info['name']} - what we did and what we found", "",
             f"**Model in simple words:** {info['desc']}", "",
             f"**Combination:** {info['comb']}  |  **Diffusion used:** {info['diff']}", "",
             "**Task:** predict a molecule's QED (drug-likeness, 0 to 1) from its structure.", "",
             "**The 5 experiments:** (1) train+test CrossDocked, (2) train+test our PMDM data, "
             "(3) train PMDM, test CrossDocked, (4) train CrossDocked, test PMDM, (5) train+test on both mixed.", "",
             f"**Metrics:** {METRICS_TEXT}. MAE/RMSE = average error (lower is better). "
             "R2 = how much of the ups and downs of QED the model explains (1.0 = perfect, 0 = no better than guessing the average).", ""]
    if len(d):
        t = d.groupby(["exp_id", "experiment"]).agg(runs=("seed", "nunique"), mae=("mae", "mean"), r2=("r2", "mean"),
                                                    r2_std=("r2", "std")).reset_index().round(4)
        t["grade"] = t.r2.map(grade)
        lines += ["## Results (average over seeds)", "", _md_table(t.drop(columns="exp_id")), ""]
        best, worst = t.loc[t.r2.idxmax()], t.loc[t.r2.idxmin()]
        lines += ["## In plain words", "",
                  f"- Best case: **{best.experiment}** (R2 {best.r2:.2f}).",
                  f"- Hardest case: **{worst.experiment}** (R2 {worst.r2:.2f}).",
                  "- Experiments 1, 2 and 5 test on the same kind of data the model trained on. "
                  "Experiments 3 and 4 test on a different dataset, so they show how well the model carries over to new data.", ""]
    lines += ["## Where everything is saved", "",
              f"- Results table: `{P('results', 'by_model', kind + '_results.csv')}`",
              f"- Checkpoints: `{P('checkpoints', kind)}`  (last.pt = resume point, best.pt = best model)",
              f"- Predictions: `{P('results', 'preds', kind)}`"]
    safe_save_text("\n".join(lines), P("docs", f"{kind}_summary.md"))
    print("\n".join(lines))
    return P("docs", f"{kind}_summary.md")


# ---- dataset quality (the "diffusion data" row of the comparison) ----
def _fp(m):
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)


def dataset_quality():
    rows = []
    for nm in (CD, PM):
        df, st = DATA[nm], DATA["_stats"][nm]
        mols = [Chem.MolFromSmiles(s) for s in df.smiles]
        mw = np.array([Descriptors.MolWt(m) for m in mols]); lp = np.array([Crippen.MolLogP(m) for m in mols])
        hbd = np.array([Lipinski.NumHDonors(m) for m in mols]); hba = np.array([Lipinski.NumHAcceptors(m) for m in mols])
        lip = ((mw <= 500) & (lp <= 5) & (hbd <= 5) & (hba <= 10)).mean() * 100
        sub = mols if len(mols) <= 600 else [mols[i] for i in np.random.RandomState(0).choice(len(mols), 600, replace=False)]
        fps = [_fp(m) for m in sub]
        sims = [np.mean(DataStructs.BulkTanimotoSimilarity(f, fps[i + 1:])) for i, f in enumerate(fps[:-1]) if i + 1 < len(fps)]
        other = DATA[PM if nm == CD else CD]
        rows.append({"Dataset": nm, "Molecules (unique)": len(df),
                     "Valid %": round(100 * st["n_valid"] / max(st["n_rows"], 1), 1),
                     "Unique %": round(100 * st["n_unique"] / max(st["n_valid"], 1), 1),
                     "Lipinski-compliant %": round(lip, 1),
                     "Diversity (1 - mean Tanimoto)": round(1 - float(np.mean(sims)), 3),
                     "Avg QED": round(df.qed.mean(), 3), "QED std": round(df.qed.std(), 3),
                     "Avg MW": round(mw.mean(), 1), "Avg LogP": round(lp.mean(), 2),
                     "Not found in other dataset %": round(100 * (~df.smiles.isin(set(other.smiles))).mean(), 1)})
    q = pd.DataFrame(rows)
    ks_q = ks_2samp(DATA[CD].qed, DATA[PM].qed)
    sim = pd.DataFrame([{"Test": "KS test on QED (CrossDocked vs PMDM)", "statistic": round(ks_q.statistic, 3),
                         "p_value": float(f"{ks_q.pvalue:.3g}"),
                         "Meaning": "p < 0.05 = the two QED distributions are statistically different"}])
    safe_save_csv(q, P("results", "dataset_quality.csv"))
    safe_save_csv(sim, P("results", "dataset_similarity.csv"))
    return q, sim


# --------------------------------------------------------------------------
# 9. FINAL COMPARISON HELPERS (used by nb14) + SMOKE TEST (used by nb7)
# --------------------------------------------------------------------------
MODEL_ORDER = [v["name"] for v in KINDS.values()]
_PALETTE = ["#4C4C4C", "#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00"]  # colour-blind safe


def pivot_tables():
    s = summary_table()
    if len(s) == 0:
        return None, None
    s["r2_txt"] = s.apply(lambda r: f"{r.r2_mean:.3f}" + (f" +- {r.r2_std:.3f}" if r.n_seeds > 1 else ""), axis=1)
    s["mae_txt"] = s.apply(lambda r: f"{r.mae_mean:.4f}" + (f" +- {r.mae_std:.4f}" if r.n_seeds > 1 else ""), axis=1)
    lab = {e: f"Exp {e}: {EXPERIMENTS[e][0]} -> {EXPERIMENTS[e][1]}" for e in EXPERIMENTS}
    r2 = s.pivot(index="model_name", columns="exp_id", values="r2_txt").reindex(MODEL_ORDER).dropna(how="all")
    mae = s.pivot(index="model_name", columns="exp_id", values="mae_txt").reindex(MODEL_ORDER).dropna(how="all")
    r2.columns = [lab[c] for c in r2.columns]; mae.columns = [lab[c] for c in mae.columns]
    return r2, mae


def plot_summary():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = summary_table()
    if len(s) == 0:
        return None
    models = [m for m in MODEL_ORDER if m in set(s.model_name)]
    fig, ax = plt.subplots(figsize=(13, 5))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        d = s[s.model_name == m].set_index("exp_id").reindex(range(1, 6))
        ax.bar(np.arange(5) + i * w, d.r2_mean.fillna(0), w, yerr=d.r2_std.fillna(0), label=m,
               color=_PALETTE[MODEL_ORDER.index(m)], capsize=2)
    ax.set_xticks(np.arange(5) + 0.4 - w / 2)
    ax.set_xticklabels([f"Exp {e}\n{EXPERIMENTS[e][0]} ->\n{EXPERIMENTS[e][1]}" for e in range(1, 6)], fontsize=9)
    ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("R2 on test data (higher is better)")
    ax.set_title("All models on the 5 experiments (bars = average of seeds, whiskers = spread)")
    ax.legend(ncol=3, fontsize=9, frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    out = P("results", "plots", "all_models_r2.png"); fig.savefig(out, dpi=140)
    try:
        from IPython.display import Image as IPImage; _show(IPImage(out))
    except Exception:
        pass
    return out


def final_story():
    """Short plain-language reading of the final table, with honest caveats."""
    s = summary_table()
    if len(s) == 0:
        return "No finished runs yet."
    L = ["# AushadhAI - final results in plain words", ""]
    for e in range(1, 6):
        d = s[s.exp_id == e]
        if len(d):
            b = d.loc[d.r2_mean.idxmax()]
            L.append(f"- **Exp {e} ({EXPERIMENTS[e][0]} -> {EXPERIMENTS[e][1]}):** best was **{b.model_name}** "
                     f"(R2 {b.r2_mean:.3f}, MAE {b.mae_mean:.4f}).")
    L += ["", "## Did adding diffusion help?", ""]
    for enc, a, b in (("GNN", "GNN", "GNN + Diffusion"), ("ViT", "ViT", "ViT + Diffusion"),
                      ("GNN+ViT", "GNN + ViT", "GNN + ViT + Diffusion")):
        x, y = s[s.model_name == a].set_index("exp_id"), s[s.model_name == b].set_index("exp_id")
        common = x.index.intersection(y.index)
        if len(common):
            dlt = (y.loc[common].r2_mean - x.loc[common].r2_mean)
            noise = float(pd.concat([x.loc[common].r2_std, y.loc[common].r2_std]).mean())
            verdict = "helped" if dlt.mean() > 0 else "did not help"
            note = " (difference is smaller than the run-to-run spread, so treat it as no clear difference)" \
                if (not np.isnan(noise) and abs(dlt.mean()) < noise) else ""
            L.append(f"- {enc}: diffusion {verdict} on average (change in R2 = {dlt.mean():+.3f}){note}.")
    L += ["", "## ViT vs GNN", ""]
    for m in MODEL_ORDER:
        d = s[s.model_name == m]
        if len(d):
            L.append(f"- {m}: average R2 over the 5 experiments = {d.r2_mean.mean():.3f}")
    L += ["", "## Things to say honestly", "",
          "- Our data is small (a few hundred molecules), so numbers can move between seeds; always quote mean +- std.",
          "- QED is a formula of the molecule's structure, so these models show they learn chemistry, not binding strength.",
          "- 'Diffusion' in the combined models means a diffusion head that turns noise into a QED value. PMDM itself (diffusion alone) generates molecules and does not predict QED, so its results are quoted from the PMDM paper.",
          "- Experiments 3 and 4 (train on one dataset, test on the other) are the real test of whether PMDM data behaves like CrossDocked data."]
    txt = "\n".join(L)
    safe_save_text(txt, P("docs", "final_summary.md"))
    return txt


def export_excel():
    from openpyxl import Workbook  # noqa: F401  (just checks it exists)
    path = P("results", "AushadhAI_results.xlsx")
    master = load_all_results()
    piv_r2, piv_mae = pivot_tables()
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        master[[c for c in COLS if c not in ("model_key", "checkpoint_dir")]].round(4).to_excel(xw, "All runs", index=False)
        summary_table().round(4).to_excel(xw, "Summary mean+-std", index=False)
        if piv_r2 is not None:
            piv_r2.to_excel(xw, "R2 by experiment"); piv_mae.to_excel(xw, "MAE by experiment")
        for nm in ("dataset_quality", "dataset_similarity"):
            f = P("results", nm + ".csv")
            if os.path.exists(f):
                pd.read_csv(f).to_excel(xw, nm[:31], index=False)
    return path


def progress():
    d = load_all_results()
    if len(d) == 0:
        return "nothing run yet"
    return d.groupby(["model_name", "status"]).size().unstack(fill_value=0)


def smoke_test():
    """~3 min check on your REAL data: tiny runs on a small random subset, in a throw-away folder.
    Nothing is added to your real results."""
    keep = {k: CFG[k] for k in ("WORK", "EPOCHS", "SEEDS", "PATIENCE", "MAX_PER_DATASET", "PMDM_CSV", "CD_CSV")}
    pm_path, cd_path = resolve_csvs()          # find the real files BEFORE switching to the throw-away folder
    CFG.update(WORK="/content/smoke_test", EPOCHS=2, SEEDS=[0], PATIENCE=5, MAX_PER_DATASET=300,
               PMDM_CSV=pm_path, CD_CSV=cd_path)
    try:
        DATA.clear()
        load_data(verbose=False)
        for kind in ("gnn", "vit_diff", "gnn_vit_diff"):
            run_model(kind, exps=(1, 3, 5))
        print("SMOKE TEST PASSED - the real runs should work.")
    finally:
        CFG.update(keep)
        DATA.clear()
