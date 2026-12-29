"""
aushadhai_data.py - building the LARGE datasets.

  Part A  CrossDocked  : download (Zenodo) -> random sample spread over protein families -> crossdocked_large.csv
  Part B  PMDM data    : your exact nb3 generation call, many pockets, many molecules, autosaved after EVERY job

Everything here is resumable: run the notebook again and it continues from the last saved job.
"""
import os, io, json, glob, time, random, shutil, subprocess, tarfile, zipfile, urllib.request
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
ZENODO_RECORD = "10630921"          # PMDM's own data record (named in the PMDM README)


# ------------------------------------------------------------------ small helpers
def _atomic_write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass
    os.replace(tmp, path)


def _save_csv(df, path):
    _atomic_write(path, df.to_csv(index=False))


def mol_metrics(mol):
    """Same properties as your nb3 metrics script."""
    mw, logp = Descriptors.MolWt(mol), Descriptors.MolLogP(mol)
    hbd, hba = Descriptors.NumHDonors(mol), Descriptors.NumHAcceptors(mol)
    try:
        tpsa = rdMolDescriptors.CalcTPSA(mol)
    except Exception:
        tpsa = 0.0
    return dict(smiles=Chem.MolToSmiles(mol), qed=round(QED.qed(mol), 4), mw=round(mw, 2), logp=round(logp, 3),
                hbd=hbd, hba=hba, tpsa=round(tpsa, 2), lipinski=sum([mw <= 500, logp <= 5, hbd <= 5, hba <= 10]),
                num_atoms=mol.GetNumAtoms(), num_rings=rdMolDescriptors.CalcNumRings(mol),
                num_aromatic_rings=rdMolDescriptors.CalcNumAromaticRings(mol))


# ================================================================== PART A : CrossDocked
def zenodo_files(record=ZENODO_RECORD):
    """List the files of the PMDM Zenodo record (name, size, download link)."""
    with urllib.request.urlopen(f"https://zenodo.org/api/records/{record}", timeout=60) as r:
        meta = json.load(r)
    out = []
    for f in meta.get("files", []):
        links = f.get("links", {})
        out.append(dict(name=f.get("key") or f.get("filename"), size_mb=round(f.get("size", 0) / 1e6, 1),
                        url=links.get("self") or links.get("download")))
    return out


def download(url, dest, log=print):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp, done, t0 = dest + ".part", 0, time.time()
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b); done += len(b)
            if done // (1 << 20) % 200 == 0:
                log(f"   downloaded {done / 1e6:.0f} MB ({done / 1e6 / max(time.time() - t0, 1):.1f} MB/s)")
    os.replace(tmp, dest)
    return dest


def extract(path, dest, log=print):
    os.makedirs(dest, exist_ok=True)
    log(f"extracting {os.path.basename(path)} -> {dest} (a few minutes) ...")
    if path.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(path) as t:
            t.extractall(dest)
    elif path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            z.extractall(dest)
    else:
        raise ValueError("unknown archive type: " + path)
    return dest


def find_crossdocked_root(*search_dirs):
    """Folder that holds the CrossDocked pocket/ligand files (named crossdocked_pocket10 in PMDM)."""
    for d in search_dirs:
        if not d or not os.path.isdir(d):
            continue
        hits = glob.glob(os.path.join(d, "**", "crossdocked_pocket10"), recursive=True)
        if hits:
            return hits[0]
        if len(glob.glob(os.path.join(d, "**", "*.sdf"), recursive=True)[:50]) >= 50:
            return d
    return None


def find_split_file(root):
    for d in (root, os.path.dirname(root), os.path.dirname(os.path.dirname(root))):
        hits = glob.glob(os.path.join(d, "**", "split_by_name.pt"), recursive=True)
        if hits:
            return hits[0]
    return None


def load_split(split_file):
    """-> {'train': [(pocket_rel, ligand_rel), ...], 'test': [...]}  (PMDM / Pocket2Mol format)."""
    import torch, pickle
    d = None
    try:
        d = torch.load(split_file, map_location="cpu", weights_only=False)
    except Exception:
        try:                                   # older non-zip format
            with open(split_file, "rb") as fh:
                d = pickle.load(fh)
        except Exception as e:
            print(f"WARNING: split file {split_file} ({os.path.getsize(split_file)/1e6:.1f} MB) is unreadable "
                  f"({type(e).__name__}). Continuing WITHOUT train/test labels.")
            return {"train": [], "test": []}
    out = {}
    for k in ("train", "test"):
        out[k] = [(str(e[0]), str(e[1])) for e in d.get(k, [])]
    return out


def _family(path, root):
    rel = os.path.relpath(path, root)
    return rel.split(os.sep)[0]


def sample_crossdocked(root, out_csv, n_target=10000, per_family_cap=20, seed=0, save_every=500, log=print):
    """
    Random sample of ligands spread over many protein families (round-robin), unique molecules only.
    Autosaves every `save_every` accepted molecules; run again to resume.
    """
    files = sorted(glob.glob(os.path.join(root, "**", "*.sdf"), recursive=True))
    log(f"found {len(files)} ligand files in {len(set(_family(f, root) for f in files))} families")
    split_map = {}
    sf = find_split_file(root)
    if sf:
        sp = load_split(sf)
        for k in ("train", "test"):
            for _, lig in sp[k]:
                split_map[os.path.normpath(lig)] = k
        log(f"split file found: {sf}  (train {len(sp['train'])}, test {len(sp['test'])})")
    rng = random.Random(seed)
    fam = {}
    for f in files:
        fam.setdefault(_family(f, root), []).append(f)
    for v in fam.values():
        rng.shuffle(v)
    names = list(fam)
    rng.shuffle(names)
    order = []
    for r in range(per_family_cap):
        for n in names:
            if r < len(fam[n]):
                order.append(fam[n][r])
    rows, seen_files, seen_smiles = [], set(), set()
    if os.path.exists(out_csv):
        old = pd.read_csv(out_csv)
        rows = old.to_dict("records")
        seen_files = set(old["file"]); seen_smiles = set(old["smiles"])
        log(f"resuming: {len(rows)} molecules already saved")
    since_save = 0
    for f in order:
        if len(rows) >= n_target:
            break
        rel = os.path.relpath(f, root)
        if rel in seen_files:
            continue
        seen_files.add(rel)
        try:
            mol = next(iter(Chem.SDMolSupplier(f, sanitize=False)), None)
            if mol is None:
                continue
            Chem.SanitizeMol(mol)
            m = mol_metrics(mol)
        except Exception:
            continue
        if m["smiles"] in seen_smiles or m["num_atoms"] < 5:
            continue
        seen_smiles.add(m["smiles"])
        rows.append(dict(source="crossdocked", **m, family=_family(f, root),
                         split=split_map.get(os.path.normpath(rel), "unknown"), file=rel))
        since_save += 1
        if since_save >= save_every:
            _save_csv(pd.DataFrame(rows), out_csv); since_save = 0
            log(f"   saved {len(rows)}/{n_target} molecules")
    df = pd.DataFrame(rows)
    _save_csv(df, out_csv)
    log(f"DONE: {len(df)} unique CrossDocked molecules from {df.family.nunique()} protein families -> {out_csv}")
    return df


def export_test_pockets(root, out_dir, n=100, seed=0, log=print):
    """Copy the official PMDM test pockets (100 in the paper) so L02 can generate for them."""
    os.makedirs(out_dir, exist_ok=True)
    sf = find_split_file(root)
    chosen, official = [], False
    if sf:
        test = load_split(sf)["test"]
        chosen = [os.path.join(root, p) for p, _ in test][:n]
        official = bool(chosen)
    if not chosen:
        pdbs = sorted(glob.glob(os.path.join(root, "**", "*pocket10.pdb"), recursive=True))
        fam = {}
        for p in pdbs:
            fam.setdefault(_family(p, root), []).append(p)
        rng = random.Random(seed)
        chosen = [rng.choice(v) for v in fam.values()]
        rng.shuffle(chosen)
        chosen = chosen[:n]
        log("no split file found -> using one random pocket per protein family (NOT the official test set)")
    k = 0
    for i, p in enumerate(chosen):
        if not os.path.exists(p):
            continue
        stem = os.path.splitext(os.path.basename(p))[0].replace("_pocket10", "")[:40]
        shutil.copy(p, os.path.join(out_dir, f"{i:03d}_{stem}.pdb")); k += 1
    log(f"copied {k} pockets ({'official PMDM test set' if official else 'family representatives'}) -> {out_dir}")
    return k


# ================================================================== PART B : PMDM generation
FIELDS = ["pocket_key", "protein_name", "disease_area", "origin", "num_atom_budget", "sdf_name", "valid", "smiles",
          "qed", "mw", "logp", "hbd", "hba", "tpsa", "lipinski", "num_atoms", "num_rings", "num_aromatic_rings"]
KNOWN_BAD = {"2CMF_HCV_NS3"}      # from your nb3

EXTRACT_SCRIPT = r'''
import sys, pathlib, shutil
import numpy as np
from Bio.PDB import PDBParser, PDBIO, Select

pdb_in  = sys.argv[1]
pdb_out = sys.argv[2]
lig_name= sys.argv[3]
SKIP    = {"HOH","WAT","SO4","PO4","GOL","EDO","MPD","ACE","NH2","MG","ZN","CA","NA","CL"}

try:
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("x", pdb_in)[0]

    # Collect ligand atoms - try specific name first, then any HETATM
    lig = []
    for c in struct:
        for r in c:
            het = r.get_id()[0]
            rname = r.get_resname().strip()
            if het.startswith("H_") and rname not in SKIP:
                if rname == lig_name or lig_name == "ANY":
                    lig.extend(list(r.get_atoms()))

    # Fallback: any HETATM
    if not lig:
        for c in struct:
            for r in c:
                if r.get_id()[0].startswith("H_") and r.get_resname().strip() not in SKIP:
                    lig.extend(list(r.get_atoms()))

    # If still no ligand, copy full PDB
    if not lig:
        shutil.copy(pdb_in, pdb_out)
        print("full_pdb:no_ligand")
        sys.exit(0)

    # Find residues within 10A of ligand
    lig_coords = np.array([a.get_vector().get_array() for a in lig[:300]])  # cap for speed

    class Sel(Select):
        def accept_residue(self, r):
            if r.get_id()[0] != " ": return False
            for a in r:
                ac = a.get_vector().get_array()
                if np.linalg.norm(lig_coords - ac, axis=1).min() < 10.0:
                    return True
            return False

    sel = Sel()
    # Count accepted residues first (fast check)
    n_res = sum(1 for c in struct for r in c if sel.accept_residue(r))

    if n_res < 5:  # too small, use full pdb
        shutil.copy(pdb_in, pdb_out)
        print(f"full_pdb:small_pocket:{n_res}")
        sys.exit(0)

    io = PDBIO()
    io.set_structure(struct)
    io.save(pdb_out, sel)
    print(f"ok:{n_res}")

except Exception as e:
    # On any error, fall back to full PDB
    import shutil
    shutil.copy(pdb_in, pdb_out)
    print(f"full_pdb:error:{e}")
'''


def collect_pockets(your_dir=None, test_dir=None, old_csv=None, extra_dir=None, max_pockets=None, log=print):
    """List pockets to generate for. Pockets that already worked in nb3 come first."""
    good, disease = set(), {}
    if old_csv and os.path.exists(old_csv):
        o = pd.read_csv(old_csv)
        good = set(o.pdb_id.astype(str)); disease = dict(zip(o.pdb_id.astype(str), o.disease_area))
    pockets = []
    if your_dir and os.path.isdir(your_dir):
        for f in sorted(glob.glob(os.path.join(your_dir, "*_pocket.pdb"))):
            stem = os.path.basename(f)[:-len("_pocket.pdb")]
            pdb_id, _, name = stem.partition("_")
            key = stem
            if key in KNOWN_BAD:
                continue
            pockets.append(dict(key=key, path=f, name=name or pdb_id, disease=disease.get(pdb_id, "Unknown"),
                                origin="your_target", prio=0 if pdb_id in good else 1))
    if extra_dir and os.path.isdir(extra_dir):
        for f in sorted(glob.glob(os.path.join(extra_dir, "*_pocket.pdb"))):
            stem = os.path.basename(f)[:-len("_pocket.pdb")]
            pockets.append(dict(key=stem, path=f, name=stem.partition("_")[2] or stem, disease="Unknown",
                                origin="extra_target", prio=1))
    if test_dir and os.path.isdir(test_dir):
        for f in sorted(glob.glob(os.path.join(test_dir, "*.pdb"))):
            stem = os.path.splitext(os.path.basename(f))[0]
            pockets.append(dict(key="CD_" + stem, path=f, name=stem, disease="CrossDocked_test",
                                origin="crossdocked_test", prio=0))
    pockets.sort(key=lambda p: p["prio"])
    if max_pockets:
        pockets = pockets[:max_pockets]
    log(f"{len(pockets)} pockets: " + ", ".join(f"{o}={sum(p['origin'] == o for p in pockets)}"
                                                  for o in sorted({p['origin'] for p in pockets})))
    return pockets


def add_pockets_from_pdb_ids(ids, out_dir, python, ligand="ANY", log=print):
    """Optional: more proteins. Downloads from RCSB and cuts the pocket with YOUR nb3 extraction script."""
    os.makedirs(out_dir, exist_ok=True)
    script = "/tmp/extract_pocket.py"
    open(script, "w").write(EXTRACT_SCRIPT)
    ok = 0
    for pid in ids:
        pid = pid.strip().upper()
        full, pocket = os.path.join(out_dir, f"{pid}_full.pdb"), os.path.join(out_dir, f"{pid}_X{pid}_pocket.pdb")
        if os.path.exists(pocket):
            ok += 1; continue
        try:
            if not os.path.exists(full):
                urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pid}.pdb", full)
            r = subprocess.run([python, script, full, pocket, ligand], capture_output=True, text=True, timeout=30)
            if not os.path.exists(pocket):
                shutil.copy(full, pocket)
            ok += 1; log(f"  {pid}: {r.stdout.strip() or 'done'}")
        except Exception as e:
            log(f"  {pid}: failed ({str(e)[:80]})")
    return ok


def run_pmdm_job(python, repo, ckpt, pocket_pdb, run_dir, num_atom, n, batch_size, timeout, sampling="generalized"):
    """One call of YOUR nb3 command. Returns (list of sdf files, status, seconds)."""
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir, ignore_errors=True)
    os.makedirs(run_dir)
    local = os.path.join(run_dir, "pock.pdb")           # file name starts with 'pock' -> sdf files are pock_<k>.sdf
    shutil.copy(pocket_pdb, local)
    t0, status = time.time(), "ok"
    try:
        r = subprocess.run([python, os.path.join(repo, "sample_for_pdb.py"), "--ckpt", str(ckpt), "--pdb_path", local,
                            "--num_atom", str(num_atom), "--num_samples", str(n), "--save_sdf", "True",
                            "--sampling_type", sampling, "--batch_size", str(min(batch_size, n))],
                           capture_output=True, text=True, cwd=str(repo), timeout=timeout)
        if r.returncode != 0:
            status = "error:" + (r.stderr or r.stdout or "")[-700:].replace("\n", " | ")
    except subprocess.TimeoutExpired:
        status = "timeout"
    sdfs = sorted(glob.glob(os.path.join(run_dir, "generate_ref", "*.sdf")))
    if not sdfs and status == "ok":
        status = "empty"
    return sdfs, status, time.time() - t0


def benchmark(python, repo, ckpt, pocket_pdb, tmp_root, num_atom=16, sizes=(2, 10), batch_size=10, timeout=1800, log=print):
    """Measures your real speed: overhead per call + seconds per molecule."""
    t = {}
    for n in sizes:
        sdfs, status, sec = run_pmdm_job(python, repo, ckpt, pocket_pdb, os.path.join(tmp_root, f"bench_{n}"),
                                         num_atom, n, batch_size, timeout)
        log(f"   benchmark n={n}: {len(sdfs)} molecules, {sec:.0f}s, status={status}")
        t[n] = (len(sdfs), sec)
    (n1, s1), (n2, s2) = t[sizes[0]], t[sizes[1]]
    per_mol = max((s2 - s1) / max(n2 - n1, 1), 0.01)
    overhead = max(s1 - n1 * per_mol, 0.0)
    return dict(per_molecule_sec=per_mol, overhead_sec=overhead)


def plan(total_molecules, n_pockets, atom_choices, n_per_job, per_molecule_sec, overhead_sec, yield_rate=0.9):
    jobs = n_pockets * len(atom_choices)
    mols = jobs * n_per_job * yield_rate
    sec = jobs * overhead_sec + jobs * n_per_job * per_molecule_sec
    return dict(jobs=jobs, expected_molecules=int(mols), hours=round(sec / 3600, 1),
                sessions_of_3h=round(sec / 3600 / 3, 1))


def run_generation(python, repo, ckpt, pockets, out_dir, tmp_root="/content/gen_tmp", atom_choices=(16, 22),
                   n_per_job=10, batch_size=10, timeout=1800, target_valid=3000, session_hours=3.5, workers=1,
                   log=print):
    """Resumable generation. State + CSV are saved after every chunk of jobs."""
    if not os.path.exists(python):
        raise RuntimeError(f"PMDM python not found: {python}. Run the environment cell (Step 1/2) first and wait for it to finish.")
    csv_path, state_path = os.path.join(out_dir, "pmdm_large.csv"), os.path.join(out_dir, "gen_state.json")
    sdf_root = os.path.join(out_dir, "sdf")
    os.makedirs(out_dir, exist_ok=True)
    state = json.load(open(state_path)) if os.path.exists(state_path) else dict(jobs={}, fails={}, bad=[])
    rows = pd.read_csv(csv_path).to_dict("records") if os.path.exists(csv_path) else []
    valid_total = sum(1 for r in rows if str(r.get("valid")) == "True")
    jobs = [(p, a) for a in atom_choices for p in pockets]
    jobkey = lambda p, a: f"{p['key']}|{a}"
    pending = [(p, a) for p, a in jobs if jobkey(p, a) not in state["jobs"] and p["key"] not in state["bad"]]
    log(f"jobs: {len(jobs)} total, {len(jobs) - len(pending)} already done/skipped, {len(pending)} to do | "
        f"valid molecules so far: {valid_total} / target {target_valid}")
    t_start, secs = time.time(), []

    def work(job):
        p, a = job
        sdfs, status, sec = run_pmdm_job(python, repo, ckpt, p["path"],
                                         os.path.join(tmp_root, f"{p['key']}_{a}"), a, n_per_job, batch_size, timeout)
        out = []
        for s in sdfs:
            m = {"valid": False}
            try:
                mol = Chem.MolFromMolFile(s, sanitize=False)
                Chem.SanitizeMol(mol)
                m = dict(valid=True, **mol_metrics(mol))
            except Exception:
                pass
            dst = os.path.join(sdf_root, p["key"], f"a{a}")
            os.makedirs(dst, exist_ok=True)
            shutil.copy2(s, os.path.join(dst, os.path.basename(s)))
            out.append(dict(pocket_key=p["key"], protein_name=p["name"], disease_area=p["disease"], origin=p["origin"],
                            num_atom_budget=a, sdf_name=os.path.basename(s), **m))
        shutil.rmtree(os.path.join(tmp_root, f"{p['key']}_{a}"), ignore_errors=True)
        return job, out, status, sec

    i, quick, held = 0, 0, []          # quick = failures in a row that died within 30 s (broken setup, not a bad pocket)
    while i < len(pending):
        if valid_total >= target_valid:
            log(f"target reached ({valid_total} valid molecules)"); break
        if time.time() - t_start > session_hours * 3600:
            log(f"time budget of {session_hours} h reached - everything is saved. Run this cell again to continue."); break
        chunk = pending[i:i + workers]; i += workers
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(work, chunk))
        else:
            results = [work(chunk[0])]
        stop = False
        for (p, a), out, status, sec in results:
            if status.startswith("error") and sec < 30 and not out:
                quick += 1; held.append(((p, a), status, sec))
                log(f"   quick failure {quick}/3 ({p['key']} atoms={a}, {sec:.0f}s)")
                if quick >= 3:
                    log("\nSTOPPED: PMDM keeps crashing immediately, so something in the setup is wrong (not the pockets).")
                    log("Nothing was marked as failed. The error text of the last job is:\n   " + status[6:])
                    log("Send this text to Claude, fix the cause, then run this cell again.")
                    stop = True; break
                continue
            if held:                     # a job worked, so the earlier quick failures were just bad pockets
                for (hp, ha), hs, hsec in held:
                    state["jobs"][jobkey(hp, ha)] = dict(n=0, valid=0, sec=round(hsec), status=hs[:300])
                    state["fails"][hp["key"]] = state["fails"].get(hp["key"], 0) + 1
                    if state["fails"][hp["key"]] >= 2 and hp["key"] not in state["bad"]:
                        state["bad"].append(hp["key"])
                held, quick = [], 0
            rows.extend(out); secs.append(sec)
            nv = sum(1 for r in out if r["valid"])
            valid_total += nv
            state["jobs"][jobkey(p, a)] = dict(n=len(out), valid=nv, sec=round(sec), status=status[:300])
            if status != "ok":
                state["fails"][p["key"]] = state["fails"].get(p["key"], 0) + 1
                if state["fails"][p["key"]] >= 2 and p["key"] not in state["bad"]:
                    state["bad"].append(p["key"]); log(f"   pocket {p['key']} failed twice -> skipped from now on")
            log(f"[{len(state['jobs'])}/{len(jobs)}] {p['key']} atoms={a}: {nv}/{len(out)} valid in {sec:.0f}s ({status[:30]}) "
                f"| total valid {valid_total}")
        _save_csv(pd.DataFrame(rows, columns=FIELDS), csv_path)
        _atomic_write(state_path, json.dumps(state))
        if stop:
            break
        left = len(pending) - i
        if secs and left > 0:
            log(f"      saved. about {left * np.mean(secs) / workers / 3600:.1f} h of jobs left at this speed")
    _save_csv(pd.DataFrame(rows, columns=FIELDS), csv_path)
    _atomic_write(state_path, json.dumps(state))
    log(f"SAVED {valid_total} valid molecules from {len({r['pocket_key'] for r in rows})} pockets -> {csv_path}")
    return csv_path



def reset_failed(out_dir, log=print):
    """Forget jobs that FAILED (error / timeout / empty with 0 molecules) so they are tried again.
    Keeps every successful job and every saved molecule."""
    sp = os.path.join(out_dir, "gen_state.json")
    if not os.path.exists(sp):
        log("no gen_state.json yet - nothing to reset"); return
    st = json.load(open(sp))
    shutil.copy(sp, sp + ".backup")
    bad_jobs = [k for k, v in st["jobs"].items() if v.get("valid", 0) == 0 and v.get("status", "ok") != "ok"]
    for k in bad_jobs:
        del st["jobs"][k]
    st["fails"], st["bad"] = {}, []
    _atomic_write(sp, json.dumps(st))
    log(f"reset {len(bad_jobs)} failed jobs; kept {len(st['jobs'])} good jobs (backup: gen_state.json.backup)")


def diagnose(python, repo, ckpt, pocket_pdb, num_atom=16, tmp_root="/content/diag"):
    """Runs ONE tiny job and prints the FULL error text, so a broken setup is easy to see."""
    print("python exists:", os.path.exists(python), "|", python)
    print("repo   exists:", os.path.exists(os.path.join(repo, "sample_for_pdb.py")))
    print("ckpt   exists:", os.path.exists(str(ckpt)))
    print("pocket exists:", os.path.exists(pocket_pdb))
    try:
        print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv"],
                             capture_output=True, text=True).stdout)
    except FileNotFoundError:
        print("no GPU found (Runtime -> Change runtime type -> T4 GPU)")
    run_dir = os.path.join(tmp_root, "d")
    shutil.rmtree(run_dir, ignore_errors=True); os.makedirs(run_dir)
    local = os.path.join(run_dir, "pock.pdb"); shutil.copy(pocket_pdb, local)
    r = subprocess.run([python, os.path.join(repo, "sample_for_pdb.py"), "--ckpt", str(ckpt), "--pdb_path", local,
                        "--num_atom", str(num_atom), "--num_samples", "1", "--save_sdf", "True",
                        "--sampling_type", "generalized", "--batch_size", "1"],
                       capture_output=True, text=True, cwd=str(repo), timeout=900)
    print("return code:", r.returncode)
    print("---- STDERR (last 3000 chars) ----\n" + (r.stderr or "")[-3000:])
    print("---- STDOUT (last 800 chars) ----\n" + (r.stdout or "")[-800:])
    print("molecules made:", len(glob.glob(os.path.join(run_dir, "generate_ref", "*.sdf"))))
