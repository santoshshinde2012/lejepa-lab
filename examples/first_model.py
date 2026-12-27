"""Your first LeJEPA model.

Run it with: python examples/first_model.py

Part 1: train a naive JEPA and a LeJEPA on real 8x8 digits, and compare
frozen linear probe accuracy and embedding spread.

Part 2: train a pixel-reconstruction autoencoder and a LeJEPA on a moving shape
with cluttered background, and compare how well a linear probe reads the position.
Nothing is downloaded.
"""

import time

from poc.environment import device
from poc.experiments.common import digit_report, position_r2
from poc.jepa.data import DigitData
from poc.jepa.trainers import DigitJepaTrainer, JepaConfig, WorldConfig, WorldModelTrainer

dev = device()
start = time.perf_counter()
data = DigitData()
print(f"Device: {dev}. Part 1: real 8x8 digits.")
for kind in ("naive", "lejepa"):
    model = DigitJepaTrainer(data, dev, JepaConfig(steps=400)).fit(kind)
    r = digit_report(model.encoder, data)
    print(
        f"  {kind:7s} probe accuracy {r['probe_accuracy']:.4f}, "
        f"mean embedding std {r['std_mean']:.4f}, Epps-Pulley {r['epps_pulley']:.4f}"
    )

level = 1.5
print(f"Part 2: moving shape with clutter level {level}.")
for kind in ("ae", "lejepa"):
    world = WorldModelTrainer(level, dev, WorldConfig()).fit(kind)
    print(f"  {kind:7s} position probe R2 {position_r2(world.encoder, level):.4f}")
print(f"Total time {time.perf_counter() - start:.1f} s. Reruns can differ slightly.")
