# HYDRA mk5 — Kaggle / Colab training cell

**One cell. Copy everything in the block below into a single Kaggle (or Colab,
or any cloud/local Jupyter) cell and run it.** It is environment- and
hardware-aware: it detects the platform, detects the GPU, picks the largest
model tier the box can train, always also trains Tier-S (so a model always
exists for modest local hardware), and exports ONNX.

## Before you run

1. **Push the repo** to `github.com/bongc4947/MT5_bot_mk5` (so the cell can clone it).
2. **Private repo?** Add a secret named `GH_PAT` (a GitHub PAT):
   - Kaggle: Add-ons → Secrets → Add → `GH_PAT`
   - Colab: left sidebar → Secrets → +Secret → `GH_PAT` (notebook access ON)
3. **Data (optional):** attach a Kaggle Dataset of `*.parquet` OHLCV bars.
   If none is attached the cell trains on synthetic data so the pipeline
   still runs end-to-end.
4. **GPU on:** Kaggle → Settings → Accelerator → GPU T4 x2 (or P100).

## The cell

```python
# ============================================================================
# HYDRA mk5 — universal cloud training cell  (Kaggle / Colab / cloud / local)
# ============================================================================
# EDIT these — everything else self-adjusts to the platform & hardware.
REPO_URL    = "https://github.com/bongc4947/MT5_bot_mk5.git"
REPO_BRANCH = "master"
TRAIN_TIER  = "auto"      # "auto" = biggest the GPU supports; or "S"/"M"/"L"
AGENT       = "PRISM"
SYMBOLS     = []          # [] = every symbol in the data bundle (or synthetic)
EPOCHS      = 30
GH_PAT_SECRET_NAME = "GH_PAT"
# ----------------------------------------------------------------------------
import os, sys, subprocess, importlib
from pathlib import Path

def _platform():
    if Path("/kaggle/working").exists() or os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    try:
        import google.colab  # noqa
        return "colab"
    except Exception:
        pass
    if Path("/workspace").is_dir():
        return "cloud"
    return "local"

PLATFORM = _platform()
WORK = {"kaggle": Path("/kaggle/working"), "colab": Path("/content"),
        "cloud": Path("/workspace")}.get(PLATFORM, Path.cwd())
REPO_DIR = WORK / "MT5_bot_mk5"
MK5      = REPO_DIR          # the repo root IS the mk5 project
print(f"[mk5] platform={PLATFORM}  work={WORK}")

# --- resolve a GitHub PAT (env / Kaggle Secret / Colab Secret) --------------
def _pat():
    p = os.environ.get("GH_PAT") or os.environ.get("GITHUB_TOKEN")
    if p:
        return p
    if PLATFORM == "kaggle":
        try:
            from kaggle_secrets import UserSecretsClient
            return UserSecretsClient().get_secret(GH_PAT_SECRET_NAME)
        except Exception:
            return None
    if PLATFORM == "colab":
        try:
            from google.colab import userdata
            return userdata.get(GH_PAT_SECRET_NAME)
        except Exception:
            return None
    return None

PAT = _pat()

# --- clone or update the repo ----------------------------------------------
def _auth_url(url, pat):
    if pat and url.startswith("https://github.com/") and "@" not in url:
        return url.replace("https://", f"https://x-access-token:{pat}@", 1)
    return url

if not MK5.exists():
    if REPO_DIR.exists():
        import shutil; shutil.rmtree(REPO_DIR, ignore_errors=True)
    print(f"[mk5] cloning {REPO_URL} @ {REPO_BRANCH}")
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    r = subprocess.run(["git", "clone", "--branch", REPO_BRANCH, "--depth", "1",
                        _auth_url(REPO_URL, PAT), str(REPO_DIR)],
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise SystemExit("git clone failed — check REPO_URL/branch and the "
                         f"GH_PAT secret.\n{r.stderr[-600:]}")
else:
    print(f"[mk5] repo already present at {REPO_DIR} — using it")

# --- install dependencies (torch is preinstalled on Kaggle/Colab) -----------
def _need(mod):
    try:
        importlib.import_module(mod); return False
    except Exception:
        return True

pkgs = []
for mod, pip in [("numpy","numpy"), ("pandas","pandas"), ("scipy","scipy"),
                 ("yaml","pyyaml"), ("pyarrow","pyarrow"),
                 ("onnx","onnx"), ("onnxruntime","onnxruntime")]:
    if _need(mod):
        pkgs.append(pip)
if _need("torch"):
    pkgs.append("torch")          # only on a bare environment
if pkgs:
    print(f"[mk5] pip install {pkgs}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)

# --- run training -----------------------------------------------------------
sys.path.insert(0, str(MK5 / "python"))
from cloud.notebook_entry import run

manifest = run(
    repo_dir=str(MK5),
    out_dir=str(WORK / "onnx_out"),
    agent=AGENT,
    symbols=SYMBOLS or None,
    train_tier=TRAIN_TIER,
    epochs=EPOCHS,
)
print("\n[mk5] done. ONNX bundle in:", manifest["out_dir"])
```

## What it does, step by step

| Step | Behaviour |
|---|---|
| platform detect | Kaggle / Colab / generic cloud / local — picks working dirs |
| repo | clones `MT5_bot_mk5` (PAT-authed if private); reuses it if already present |
| deps | installs only what's missing; torch is left alone on Kaggle/Colab |
| hardware detect | `detect_environment()` → GPU class, VRAM, AMP |
| tier pick | `TRAIN_TIER="auto"` → Tier-L on a T4, Tier-M on 8 GB, Tier-S on CPU |
| local floor | always *also* trains Tier-S so modest local hardware has a model |
| data | uses attached parquet bundle; synthetic fallback if none |
| train | multi-task PatchTST, purged time-split, AMP on CUDA |
| export | single-output ONNX (`p_up`) + `meta.json`, opset 17 |
| manifest | `onnx_out/run_manifest.json` + on-screen download hint |

## After it finishes

Download `onnx_out/` (Kaggle: Output tab; Colab: `files.download`). Drop the
`HYDRA5_*_dir_{S,M,L}.onnx` files into the live models dir. The EA's
`select_inference_tier()` automatically loads the largest tier your local
box can run — Tier-L inference fits the 2 GB MX250 fine.
