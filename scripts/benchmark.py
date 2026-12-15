"""Measure load time, latency, throughput and peak memory on synthetic signals.

    python scripts/benchmark.py path/to/factory_doctor_v1 --records 500 --chunk 500

Run one batch size per process: peak memory is a process-wide maximum.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time

import numpy as np
import pandas as pd

from factory_doctor import FactoryDoctor
from factory_doctor.config import BEARING_MODELS, FS, MACHINE_TYPES, SENSOR_MOUNTS, N


def synthetic_batch(n: int, seed: int = 0) -> tuple[np.ndarray, pd.DataFrame]:
    """Shaft harmonics plus noise, with operating conditions inside the training range."""
    rng = np.random.default_rng(seed)
    meta = pd.DataFrame({
        "id": [f"synthetic-{i}" for i in range(n)],
        "machine_type": rng.choice(MACHINE_TYPES, n), "rpm": rng.uniform(700, 3600, n),
        "load_pct": rng.uniform(20, 100, n), "power_kw": rng.uniform(1.5, 75, n),
        "bearing_model": rng.choice(BEARING_MODELS, n), "sensor_mount": rng.choice(SENSOR_MOUNTS, n),
        "age_years": rng.uniform(0, 30, n), "temperature_c": rng.uniform(25, 75, n),
    })
    t = np.arange(N, dtype="float32") / FS
    signals = np.empty((n, N), dtype="float32")
    for i, shaft_hz in enumerate(meta.rpm / 60):
        amplitude = rng.uniform(.02, .3, 3)
        phase = rng.uniform(0, 2 * np.pi, 3)
        tones = [amplitude[k] * np.sin(2 * np.pi * (k + 1) * shaft_hz * t + phase[k]) for k in range(3)]
        signals[i] = sum(tones) + rng.normal(0, .03, N)
    return signals, meta


def peak_memory_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2 ** 20 if sys.platform == "darwin" else peak / 2 ** 10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle")
    parser.add_argument("--records", type=int, default=500)
    parser.add_argument("--chunk", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=1, help="median over this many timed runs")
    args = parser.parse_args()

    started = time.perf_counter()
    engine = FactoryDoctor.load(args.bundle)
    load_seconds = time.perf_counter() - started
    signals, meta = synthetic_batch(args.records)
    for i in range(min(3, args.records)):  # warm-up
        engine.predict(signals[i], meta.iloc[i].to_dict())

    runs = []
    for _ in range(args.repeats):
        started = time.perf_counter()
        if args.records == 1:
            results = [engine.predict(signals[0], meta.iloc[0].to_dict())]
        else:
            results = engine.predict_batch(signals, meta, batch_size=args.chunk)
        wall = time.perf_counter() - started
        stages = [sum(getattr(r.timings, f"{stage}_seconds") for r in results)
                  for stage in ("feature_extraction", "base_model", "stacking")]
        runs.append([wall, *stages])
    wall, features, base, stacking = np.median(runs, axis=0)
    print(json.dumps({
        "records": args.records, "chunk": args.chunk, "repeats": args.repeats, "load_seconds": round(load_seconds, 3),
        "wall_seconds": round(wall, 4), "feature_seconds": round(features, 4), "base_model_seconds": round(base, 4),
        "stacking_seconds": round(stacking, 5), "ms_per_record": round(1000 * wall / args.records, 2),
        "records_per_second": round(args.records / wall, 1), "peak_memory_mb": round(peak_memory_mb()),
    }))


if __name__ == "__main__":
    main()
