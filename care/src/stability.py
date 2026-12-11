import math
from collections import deque

def _median(xs):
    s = sorted(xs)
    return s[len(s) // 2]

class SpikeGuard:
    """Decides whether to skip the optimizer step. Non-finite grad-norms are ALWAYS skipped.
    With mult > 0 also skips grad-norm > mult x rolling median (skipped values still enter the window,
    so a genuine regime shift raises the median instead of causing endless skipping)."""
    def __init__(self, mult=0.0, warm=100, maxlen=200):
        self.mult, self.warm = mult, warm
        self.q = deque(maxlen=maxlen)
        self.n_skipped = 0

    def should_skip(self, g):
        med = _median(self.q) if len(self.q) >= self.warm else None
        finite = math.isfinite(g)
        self.q.append(g if finite else 1e9)
        skip = (not finite) or (self.mult > 0 and med is not None and g > self.mult * med)
        if skip:
            self.n_skipped += 1
        return skip, med

class LossWatchdog:
    """Trips when the rolling-mean LM loss stays above ratio x its best value (and above `floor`) for `patience`
    consecutive steps. patience=400 tolerates a ~250-step excursion that heals (a 200-step window smears it over
    ~350 steps) but catches sustained damage ~500 steps after onset. One outlier batch cannot trip it."""
    def __init__(self, window=200, ratio=1.6, floor=0.15, patience=400, min_steps=400):
        self.q = deque(maxlen=window)
        self.window, self.ratio, self.floor, self.patience, self.min_steps = window, ratio, floor, patience, min_steps
        self.best, self.bad, self.n, self.last_mean = float("inf"), 0, 0, None

    def update(self, loss):
        self.n += 1
        self.q.append(loss)
        if len(self.q) < self.window or self.n < self.min_steps:
            return False
        m = sum(self.q) / len(self.q)
        self.last_mean = m
        self.best = min(self.best, m)
        self.bad = self.bad + 1 if (m > self.ratio * self.best and m > self.floor) else 0
        return self.bad >= self.patience