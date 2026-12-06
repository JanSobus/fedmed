"""Energy use of a run, measured with CodeCarbon, and the CO2 it would emit on different grids.

CodeCarbon samples the whole machine (`tracking_mode="machine"`), so a tracker in the
Server process also covers the Hospitals training in parallel on the same CPU. On
native Windows, CPU power is read from the Windows energy meter (measured); RAM power
comes from CodeCarbon's estimation model. Both are kept apart so the README can say
which part is measured. Other programs running at the same time are counted too.

CO2 is not taken from the tracker: kWh is the measured quantity, and CO2 for any
country is kWh x that country's grid carbon intensity from CodeCarbon's own table.
"""

import logging
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import cast

from codecarbon import OfflineEmissionsTracker
from codecarbon.input import DataSource

from fedmed.results import Energy

COUNTRIES = {"CHE": "Switzerland", "ESP": "Spain", "ITA": "Italy", "BEL": "Belgium"}
"""Grids CO2 is reported for: Switzerland and countries of CAFEIN partner projects."""


@dataclass
class EnergyMeasurement:
    """Filled in when the `measure()` block exits."""

    energy: Energy | None = None


@contextmanager
def measure() -> Generator[EnergyMeasurement]:
    """Measure the energy used by the machine while the block runs."""
    logging.getLogger("codecarbon").setLevel(logging.ERROR)
    tracker = OfflineEmissionsTracker(
        country_iso_code="CHE",  # irrelevant: only energy is kept, CO2 is computed per country later
        output_methods=[],
        tracking_mode="machine",
        measure_power_secs=1,
        log_level="error",
        allow_multiple_runs=True,
    )
    measurement = EnergyMeasurement()
    tracker.start()
    try:
        yield measurement
    finally:
        tracker.stop()
        data = tracker.final_emissions_data
        # CodeCarbon has no public accessor for the hardware it detected and how it read
        # each part's power; `_conf["hardware"]` is where its own log line comes from.
        hardware = cast(list[str], tracker._conf.get("hardware", []))  # pyright: ignore[reportPrivateUsage]
        measurement.energy = Energy(
            cpu_kwh=data.cpu_energy,
            ram_kwh=data.ram_energy,
            duration_s=data.duration,
            cpu_method=next((h for h in hardware if h.startswith("CPU")), "CPU(unknown)"),
            ram_method=next((h for h in hardware if h.startswith("RAM")), "RAM(unknown)"),
        )


def carbon_intensity() -> dict[str, float]:
    """Grid carbon intensity in g CO2-eq per kWh for each country in COUNTRIES (CodeCarbon's table)."""
    mix = cast(dict[str, dict[str, float]], DataSource().get_global_energy_mix_data())  # pyright: ignore[reportUnknownMemberType]
    return {code: float(mix[code]["carbon_intensity"]) for code in COUNTRIES}


def co2_grams(kwh: float) -> dict[str, float]:
    """CO2-eq in grams the given energy would emit on each country's grid."""
    return {code: kwh * g_per_kwh for code, g_per_kwh in carbon_intensity().items()}


def describe_cpu_method(method: str) -> str:
    """How CPU energy was obtained, for a figure legend, from CodeCarbon's hardware string."""
    if method == "CPU(Windows Emi)":
        return "measured, Windows energy meter"
    if "RAPL" in method:
        return "measured, Intel RAPL"
    return f"estimated, {method}"
