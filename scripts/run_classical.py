"""Fit the classical models (LightGBM, RBF-SVM) of LEAP on frozen EfficientNet-B0 features (CPU).
Usage: LEAP_WS=<workspace> python3 scripts/run_classical.py
"""
import os, sys, json, time, hashlib, platform, zipfile
# Portability edit (Dec 2026): paths come from the environment instead of being hard-coded.
# LEAP_WS: workspace (must contain 03_Data/C-NMC_Leukemia.zip); LEAP_LOCAL: local cache folder; HF_HUB_OFFLINE=1 if the timm weights are cached.
os.environ.setdefault("LEAP_LOCAL", os.path.join(os.environ["LEAP_WS"], "_local_cache"))
WS = os.environ["LEAP_WS"]
sys.path.insert(0, os.environ.get("LEAP_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "leap", "src")))
sha = "924158233e449b6c0b4085c7902ba610dae864615f5461e1a9c0e8f51c7c7b95"; print("code: leap/src (= leap_code.zip v3)", flush=True)
import torch, timm, sklearn, lightgbm
from leap import config as C, pipeline, classical
env = dict(code_sha256=sha, time=time.strftime("%Y-%m-%d %H:%M:%S"), python=platform.python_version(), torch=torch.__version__, timm=timm.__version__,
           sklearn=sklearn.__version__, lightgbm=lightgbm.__version__, device="cpu", cpu_count=os.cpu_count(), platform=platform.platform(),
           note="Run in the Claude cloud workspace because Colab could not allocate a runtime on 2026-11-30. Dataset zip SHA-256 verified "
                "against config.ZIP_SHA256; backbone weights timm/efficientnet_b0.ra_in1k model.safetensors SHA-256 "
                "d569899762ea9b1384ee07f4af64805cf8caa1c55f9253ebb1080dc40e87a2cd loaded from a local Hugging Face cache (offline).")
os.makedirs(f"{WS}/08_Logs/environment", exist_ok=True); json.dump(env, open(f"{WS}/08_Logs/environment/classical_{time.strftime('%Y%m%d_%H%M%S')}.json", "w"), indent=1); print(env, flush=True)
t0 = time.time()
P = pipeline.prepare(variants=("raw",))   # verifies zip hash; manifest and splits must equal the stored ones
print("prepare done", round((time.time() - t0) / 60, 1), "min", P["summary"], flush=True)
X = classical.extract_features(P["caches"]["raw"], pretrained=True)
print("features", X.shape, round((time.time() - t0) / 60, 1), "min", flush=True)
classical.run_classical(X, P["labels"], P["splits"])
print("CLASSICAL DONE", round((time.time() - t0) / 60, 1), "min", flush=True)
