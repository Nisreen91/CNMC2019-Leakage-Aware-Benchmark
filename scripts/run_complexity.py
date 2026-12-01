"""Parameters, FLOPs, and (with REPS>0) CPU inference time of the deep models.
Usage: NT=1 REPS=<n> python3 scripts/run_complexity.py <out.json>   (REPS=0: parameters and FLOPs only)
The reported timings used NT=1 on a shared 2-vCPU cloud VM; see results/complexity/.
Portability edit (Dec 2026): import path only.
"""
import os, sys, json, time
sys.path.insert(0, os.environ.get("LEAP_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "leap", "src")))
import torch
torch.set_num_threads(int(os.environ.get("NT", "1")))
from leap import config as C, complexity as X
reps = int(os.environ.get("REPS", "0"))
rows = []
for m in C.DEEP_MODELS:
    if reps:
        r = X.measure(m, pretrained=False, batch=32, reps=reps, device="cpu")
    else:  # params + FLOPs only (same code path, timing skipped)
        mm = X.M.build(m, pretrained=False).eval()
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            mm(torch.randn(1, 3, 224, 224))
        r = dict(model=m, params_M=X.M.n_params(mm) / 1e6, GFLOPs=fc.get_total_flops() / 1e9)
    print(r, flush=True); rows.append(r)
json.dump(rows, open(sys.argv[1], "w"), indent=1)
