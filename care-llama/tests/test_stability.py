import random
from stability import SpikeGuard, LossWatchdog

# ---------- SpikeGuard ----------
base = [0.5, 0.7, 0.9, 0.6, 0.8]
g = SpikeGuard(mult=30.0)
assert not any(g.should_skip(base[i % 5])[0] for i in range(99)), "no skipping before warm-up"
assert g.should_skip(float("nan"))[0], "non-finite must always be skipped"

g = SpikeGuard(mult=30.0)
for i in range(150): assert not g.should_skip(base[i % 5])[0]
assert g.should_skip(50.0)[0], "50 > 30 x ~0.7 must be skipped"
assert not g.should_skip(15.0)[0], "15 < 30 x median must pass"
assert g.should_skip(float("inf"))[0]

g0 = SpikeGuard(mult=0.0)                    # guard off: only non-finite steps are skipped
for i in range(150): g0.should_skip(base[i % 5])
assert not g0.should_skip(1e6)[0] and g0.should_skip(float("nan"))[0]

g = SpikeGuard(mult=30.0)                    # regime shift must not cause endless skipping
for i in range(200): g.should_skip(base[i % 5])
res = [g.should_skip(40.0)[0] for _ in range(300)]
assert not any(res[-20:]) and sum(res) <= 150, (sum(res), res[-20:])
print("SPIKE GUARD TESTS PASSED | regime-shift skips:", sum(res))

# ---------- LossWatchdog ----------
def series(n, mu, sd=0.04, seed=0):
    rng = random.Random(seed)
    return [max(0.0, rng.gauss(mu, sd)) for _ in range(n)]

def first_trip(xs):
    w = LossWatchdog()
    for i, x in enumerate(xs):
        if w.update(x): return i
    return None

assert first_trip(series(3000, 0.10)) is None, "healthy flat run must not trip"
rng = random.Random(1)
decline = [max(0.0, 0.12 - 0.07 * i / 4000 + rng.gauss(0, 0.04)) for i in range(4000)]
assert first_trip(decline) is None, "slowly improving run must not trip"
assert first_trip(series(1500, .10, seed=1) + series(250, .30, seed=2) + series(1500, .10, seed=3)) is None, \
    "a 250-step excursion that heals must not trip"
spike = series(3000, 0.10, seed=4); spike[1000] = 50.0
assert first_trip(spike) is None, "one outlier batch must not trip"
t = first_trip(series(1500, .10, seed=5) + series(3000, .20, seed=6))
assert t is not None and 1500 < t < 2300, t
print("WATCHDOG TESTS PASSED | sustained damage detected at index", t, "(onset 1500)")