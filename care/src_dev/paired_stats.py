import numpy as np

def paired_bootstrap(corrA, corrB, n_boot=2000, seed=0):
    """corrA/corrB: dict task -> bool array (same examples, same order). Metric = macro accuracy (%) over tasks.
    Resamples examples WITHIN each task with the same indices for both arms. Returns (delta_mean, lo95, hi95)."""
    rng = np.random.default_rng(seed); tasks = sorted(corrA)
    for t in tasks: assert len(corrA[t]) == len(corrB[t])
    d0 = np.mean([100 * (np.mean(corrA[t]) - np.mean(corrB[t])) for t in tasks])
    ds = np.empty(n_boot)
    for b in range(n_boot):
        acc = 0.0
        for t in tasks:
            i = rng.integers(0, len(corrA[t]), len(corrA[t]))
            acc += 100 * (corrA[t][i].mean() - corrB[t][i].mean())
        ds[b] = acc / len(tasks)
    return d0, float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))
