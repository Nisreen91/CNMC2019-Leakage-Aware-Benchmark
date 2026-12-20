"""Post-hoc Holm adjustment of the 11 hold-out-effect bootstrap p-values (arithmetic on saved results only).
Usage: python3 scripts/holdout_effect_holm.py results/analysis/holdout_effect_bootstrap.csv <out.csv>
Produces the Holm-adjusted p-values reported for the 11 hold-out-effect tests (Table 3).
"""
import sys
import numpy as np, pandas as pd
h = pd.read_csv(sys.argv[1])
p = h.p_boot.values; m = len(p); order = np.argsort(p); adj = np.empty(m); running = 0.0
for rank, i in enumerate(order):
    running = max(running, (m - rank) * p[i]); adj[i] = min(1.0, running)
h["p_holm_11"] = adj
h.to_csv(sys.argv[2], index=False)
print(h[["A", "diff", "ci_low", "ci_high", "p_boot", "p_holm_11"]].to_string())
