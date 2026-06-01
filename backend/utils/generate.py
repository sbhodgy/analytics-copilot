"""
Synthetic data generation for copilot example.
"""

import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# Relative burst frequency per km per year by material.
# Cast Iron is the most failure-prone; HDPE is the most resilient.
MATERIAL_FAILURE_RATES: dict[str, float] = {
    "Cast Iron": 4.0,
    "Ductile Iron": 1.5,
    "PVC": 0.8,
    "HDPE": 0.4,
    "Other": 2.2,
}

# Network-wide annual deterioration: total bursts grow by this factor each year.
ANNUAL_DETERIORATION: float = 1.03  # 3 % more bursts per year

# Pipe age (years) beyond which accelerated deterioration kicks in.
DETERIORATION_ONSET_AGE: int = 30

# Rate of accelerated deterioration past the onset age (per year of extra age).
DETERIORATION_RATE: float = 0.025


def random_date(rng: np.random.Generator, start: datetime, end: datetime) -> datetime:
    """Return a random datetime between *start* and *end* using the provided RNG."""
    delta_seconds = int((end - start).total_seconds())
    offset = int(rng.integers(0, delta_seconds))
    return start + timedelta(seconds=offset)


def generate_synthetic_pipes(materials: dict, length: int) -> pd.DataFrame:
    """Generate synthetic pipe data based on the specified materials and length.

    Args:
        materials: Mapping of material name to proportional weight.
        length: Target total network length in kilometres.

    Returns:
        DataFrame of individual pipe segments.
    """
    rng = np.random.default_rng(seed=42)
    material_names = list(materials.keys())
    material_weights = np.array(list(materials.values()), dtype=float)
    material_weights /= material_weights.sum()

    pipes = []
    synthetic_length = 0
    target_length_m = length * 1_000

    while synthetic_length < target_length_m:
        pipe_length = int(rng.uniform(50, 500))
        pipes.append(
            {
                "pipe_id": str(uuid.uuid4()),
                "length_m": pipe_length,
                "diameter_mm": int(rng.choice([100, 150, 200, 250, 300])),
                "material": material_names[rng.choice(len(material_names), p=material_weights)],
                "install_year": int(rng.integers(1960, 2021)),
            }
        )
        synthetic_length += pipe_length

    return pd.DataFrame(pipes)


def generate_synthetic_bursts(
    pipes: pd.DataFrame,
    years: list,
    min_bursts: int,
    max_bursts: int,
) -> pd.DataFrame:
    """Generate realistic synthetic burst events with material and age-based failure rates.

    Burst probability for each pipe is driven by three factors that combine
    multiplicatively, producing persistent patterns over time:

    * **Material failure rate** — Cast Iron bursts far more than HDPE.
    * **Per-pipe fragility** — a fixed lognormal multiplier assigned once per
      pipe so the same assets remain problematic across all years.
    * **Age deterioration** — failure likelihood accelerates once a pipe
      exceeds ``DETERIORATION_ONSET_AGE`` years old.

    The total number of network bursts also grows by ``ANNUAL_DETERIORATION``
    each year to mimic overall infrastructure aging.

    Args:
        pipes: DataFrame of pipe segments (output of ``generate_synthetic_pipes``).
        years: Ordered list of years to generate data for.
        min_bursts: Minimum burst events in the baseline year.
        max_bursts: Maximum burst events in the baseline year.

    Returns:
        DataFrame of burst events with work_order, pipe_id, start_date, end_date.
    """
    # pylint: disable=too-many-locals
    rng = np.random.default_rng(seed=99)

    # --- Per-pipe fragility (fixed for all years) ----------------------------
    # Lognormal with median = 1.0; sigma = 0.6 gives a realistic spread where
    # ~15 % of pipes account for the majority of failures.
    fragility = rng.lognormal(mean=0.0, sigma=0.6, size=len(pipes))

    # --- Static pipe attributes ----------------------------------------------
    material_rates = pipes["material"].map(MATERIAL_FAILURE_RATES).fillna(1.0).to_numpy(dtype=float)
    install_years = pipes["install_year"].to_numpy(dtype=float)
    length_m = pipes["length_m"].to_numpy(dtype=float)
    # Normalise length so a 200 m pipe has weight = 1.0
    length_factor = length_m / 200.0

    years_sorted = sorted(years)
    base_count = int(rng.integers(min_bursts, max_bursts + 1))

    burst_events: list[dict] = []

    for i, year in enumerate(years_sorted):
        # Total bursts grow with annual deterioration plus small random noise.
        year_count = int(base_count * (ANNUAL_DETERIORATION**i))
        year_count += int(rng.integers(-150, 151))
        year_count = max(min_bursts, year_count)

        # --- Per-pipe weight for this year -----------------------------------
        pipe_ages = np.maximum(0.0, year - install_years)
        age_factor = 1.0 + DETERIORATION_RATE * np.maximum(0.0, pipe_ages - DETERIORATION_ONSET_AGE)
        weights = material_rates * age_factor * length_factor * fragility
        probs = weights / weights.sum()

        # Sample pipe indices (with replacement) proportional to failure weight.
        chosen_indices = rng.choice(len(pipes), size=year_count, replace=True, p=probs)

        year_start = datetime(year, 1, 1)
        year_end = datetime(year, 12, 31)

        for idx in chosen_indices:
            pipe_id = pipes.iat[idx, pipes.columns.get_loc("pipe_id")]
            burst_start = random_date(rng, year_start, year_end)
            burst_end = burst_start + timedelta(hours=int(rng.integers(2, 73)))
            burst_events.append(
                {
                    "work_order": str(uuid.uuid4()),
                    "pipe_id": pipe_id,
                    "start_date": burst_start,
                    "end_date": burst_end,
                }
            )

    return pd.DataFrame(burst_events)
