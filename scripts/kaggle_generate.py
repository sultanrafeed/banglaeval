"""Kaggle / Colab GPU worker.

Paste this into a Kaggle notebook cell when you want to generate responses from
open-weight models you cannot reach through an API. Everything else in this
project runs fine on your laptop CPU.

Kaggle setup:
  1. Notebook -> Settings -> Accelerator: GPU T4 x2 (30 hrs/week free).
  2. Notebook -> Settings -> Internet: ON (needed to pull weights from the Hub).
  3. Add your HF token via Add-ons -> Secrets as HF_TOKEN.
  4. Save Version -> "Save & Run All (Commit)" so the run survives your browser
     closing. Interactive sessions die when the tab closes; committed runs do not.

Outputs land in /kaggle/working/, which you download as a notebook output, or
push straight to the Hub with the last cell.
"""

import os
import subprocess
import sys

# --------------------------------------------------------------------------
# 1. install
# --------------------------------------------------------------------------
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q",
     "transformers>=4.44", "accelerate", "bitsandbytes", "pyyaml"],
    check=True,
)

REPO = "https://github.com/sultanrafeed/banglaeval.git"
if not os.path.exists("/kaggle/working/banglaeval"):
    subprocess.run(["git", "clone", "-q", REPO, "/kaggle/working/banglaeval"], check=True)
sys.path.insert(0, "/kaggle/working/banglaeval/src")

os.chdir("/kaggle/working/banglaeval")

# --------------------------------------------------------------------------
# 2. authenticate to the Hub (gated models: Llama, Gemma)
# --------------------------------------------------------------------------
try:
    from kaggle_secrets import UserSecretsClient

    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    print("no Kaggle secret found; only ungated models will load")

# --------------------------------------------------------------------------
# 3. generate
# --------------------------------------------------------------------------
from banglaeval.generate import run_generation  # noqa: E402

# One model per session. A 7-9B model in 4-bit fits comfortably on a single T4;
# do not try to queue four models into one 9-hour window.
MODELS = [
    {
        "model_id": "titulm-llama-3.2-3b",
        "backend": "local_hf",
        "hf_name": "hishab/titulm-llama-3.2-3b-v2.0",
        "load_in_4bit": True,
        "max_new_tokens": 512,
    },
]

OUT = "/kaggle/working/responses_local.jsonl"

for spec in MODELS:
    print(f"==> {spec['model_id']}")
    run_generation(
        items_path="data/banglaeval_v0.jsonl",
        model_spec=spec,
        out_path=OUT,          # append-only + resumable: rerun after a crash
    )

print(f"\ndone -> {OUT}")

# --------------------------------------------------------------------------
# 4. (optional) push results to the Hub so you never lose a run
# --------------------------------------------------------------------------
# from huggingface_hub import HfApi
# HfApi().upload_file(
#     path_or_fileobj=OUT,
#     path_in_repo=f"responses/{MODELS[0]['model_id']}.jsonl",
#     repo_id="sultanrafeed/banglaeval",
#     repo_type="dataset",
#     token=os.environ["HF_TOKEN"],
# )
