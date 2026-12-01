"""LEAP configuration: all fixed design decisions of the approved specification."""
import os

WS = os.environ.get("LEAP_WS", "/content/drive/MyDrive/Scientific_Reports_Revision_2026")
LOCAL = os.environ.get("LEAP_LOCAL", "/content/leap_local")
ZIP_SHA256 = "8f7b7ac42a6d4861a761121e3c78f32c8c93f53d69fabd74c92b3b708161bccd"
ZIP_PATH = os.path.join(WS, "03_Data", "C-NMC_Leukemia.zip")

SEEDS = [42, 123, 2024, 7, 77]
TUNE_SEED = 42
ARMS = ["S", "R"]          # S = subject-disjoint, R = random image-level
N_FOLDS = 3
INNER_VAL_FRAC = 0.2
SPLIT_SEED = 42            # partitions are fixed; only the training seed varies

IMG_SIZE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
BATCH = 32

DEEP_MODELS = {
    # name: (timm id, family)
    "EfficientNet-B0": ("efficientnet_b0.ra_in1k", "cnn"),
    "EfficientNet-B1": ("efficientnet_b1.ft_in1k", "cnn"),
    "ConvNeXt-Tiny": ("convnext_tiny.fb_in1k", "cnn"),
    "ViT-Tiny": ("vit_tiny_patch16_224.augreg_in21k_ft_in1k", "vit"),
    "Swin-Tiny": ("swin_tiny_patch4_window7_224.ms_in1k", "vit"),
}
CLASSICAL_MODELS = ["LightGBM", "RBF-SVM"]
FEATURE_BACKBONE = "efficientnet_b0.ra_in1k"

# Equal tuning budget: 4 settings per architecture.
GRIDS = {
    "cnn": [dict(lr=lr, wd=wd, layer_decay=1.0) for lr in (1e-4, 3e-4) for wd in (1e-4, 5e-2)],
    "vit": [dict(lr=lr, wd=0.05, layer_decay=ld) for lr in (5e-5, 1e-4) for ld in (1.0, 0.75)],
    "LightGBM": [dict(num_leaves=nl, learning_rate=lr) for nl in (15, 31) for lr in (0.03, 0.05)],
    "RBF-SVM": [dict(C=c) for c in (0.5, 1.0, 2.0, 4.0)],
}
SCHEDULE = {
    "cnn": dict(max_epochs=15, patience=4, warmup_epochs=0, cosine=False),
    "vit": dict(max_epochs=20, patience=5, warmup_epochs=1, cosine=True),
}
# Original ViT-Tiny configuration, reference only (R3.2), never selected.
VIT_REF = dict(lr=3e-4, wd=1e-4, layer_decay=1.0, max_epochs=8, patience=3, warmup_epochs=0, cosine=False)

STAIN_MODELS = ["EfficientNet-B0", "ViT-Tiny"]
STAIN_CONDITIONS = ["macenko", "hed_aug"]

ECE_BINS = 15
N_BOOT = 2000

def path(*p):
    return os.path.join(WS, *p)
