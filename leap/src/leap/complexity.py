"""Model complexity: parameters, FLOPs at 224x224 (torch.utils.flop_counter), inference ms/image on the current device."""
import time
import torch
from torch.utils.flop_counter import FlopCounterMode
from . import config as C, models as M


def measure(name, pretrained=False, batch=32, reps=20, device=None):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    m = M.build(name, pretrained=pretrained).eval().to(dev)
    x1 = torch.randn(1, 3, C.IMG_SIZE, C.IMG_SIZE, device=dev)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        m(x1)
    flops = fc.get_total_flops()  # counts a multiply-add as 2 FLOPs
    xb = torch.randn(batch, 3, C.IMG_SIZE, C.IMG_SIZE, device=dev)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        for _ in range(3):
            m(xb)
        if dev.type == "cuda": torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            m(xb)
        if dev.type == "cuda": torch.cuda.synchronize()
    ms = (time.perf_counter() - t) / (reps * batch) * 1000
    return dict(model=name, params_M=M.n_params(m) / 1e6, GFLOPs=flops / 1e9, ms_per_image=ms, batch=batch,
                device=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu")
