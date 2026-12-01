"""Model and optimizer construction (timm)."""
import timm
import torch
from timm.optim import create_optimizer_v2
from . import config as C


def build(name, pretrained=True):
    tid, _ = C.DEEP_MODELS[name]
    return timm.create_model(tid, pretrained=pretrained, num_classes=1)


def optimizer(model, hp):
    kw = dict(opt="adamw", lr=hp["lr"], weight_decay=hp["wd"])
    if hp.get("layer_decay", 1.0) != 1.0:
        kw["layer_decay"] = hp["layer_decay"]
    return create_optimizer_v2(model, **kw)


def scheduler(opt, sched, steps_per_epoch):
    """Constant LR (CNN, ViT reference) or 1-epoch linear warm-up + cosine over max_epochs (transformers)."""
    if not sched["cosine"]:
        return None
    import math
    warm = sched["warmup_epochs"] * steps_per_epoch
    total = sched["max_epochs"] * steps_per_epoch

    def f(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def n_params(model):
    return sum(p.numel() for p in model.parameters())
