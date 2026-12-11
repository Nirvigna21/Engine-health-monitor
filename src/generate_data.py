"""Simulate run-to-failure sensor data for diesel-engine emission-reduction equipment.

Each engine is sampled hourly until its aftertreatment system fails. Sensors drift
away from healthy behaviour during a degradation phase before the failure.
The data is synthetic (no public dataset for this equipment is used).
"""
import numpy as np
import pandas as pd

SENSORS = ["exhaust_temp", "dpf_pressure_drop", "nox_ppm", "scr_inlet_temp", "urea_flow"]


def simulate_engine(engine_id: int, rng: np.random.Generator) -> pd.DataFrame:
    life = int(rng.integers(600, 1200))             # hours until failure
    onset = int(life * rng.uniform(0.55, 0.8))      # degradation starts here
    t = np.arange(life)
    load = 0.6 + 0.25 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.05, life)  # daily duty cycle

    # progress of degradation: 0 while healthy, rises to 1 at failure
    deg = np.clip((t - onset) / max(life - onset, 1), 0, 1) ** 1.5

    df = pd.DataFrame({
        "engine_id": engine_id,
        "hour": t,
        "exhaust_temp": 380 + 120 * load + 25 * deg + rng.normal(0, 4, life),
        "dpf_pressure_drop": 8 + 6 * load + 22 * deg + rng.normal(0, 0.6, life),
        "nox_ppm": 90 + 40 * load + 70 * deg + rng.normal(0, 5, life),
        "scr_inlet_temp": 340 + 100 * load - 30 * deg + rng.normal(0, 4, life),
        "urea_flow": 2.0 + 1.5 * load - 0.8 * deg + rng.normal(0, 0.08, life),
        "hours_to_failure": life - t,
    })
    return df


def generate(n_engines: int = 30, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.concat([simulate_engine(i, rng) for i in range(n_engines)], ignore_index=True)


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    data = generate()
    data.to_csv("data/engine_sensors.csv", index=False)
    print(f"Saved {len(data):,} rows for {data.engine_id.nunique()} engines to data/engine_sensors.csv")
