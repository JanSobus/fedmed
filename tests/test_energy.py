import pytest

from fedmed import energy


def test_measure_records_cpu_and_ram_energy_with_their_methods() -> None:
    with energy.measure() as measured:
        sum(i * i for i in range(2_000_000))
    assert measured.energy is not None
    assert measured.energy.cpu_kwh >= 0
    assert measured.energy.ram_kwh >= 0
    assert measured.energy.total_kwh == measured.energy.cpu_kwh + measured.energy.ram_kwh
    assert measured.energy.duration_s > 0
    assert measured.energy.cpu_method.startswith("CPU")
    assert measured.energy.ram_method.startswith("RAM")


def test_carbon_intensity_comes_from_one_table_for_every_country() -> None:
    intensity = energy.carbon_intensity()
    assert set(intensity) == {"CHE", "ESP", "ITA", "BEL"}
    assert all(0 < g < 1500 for g in intensity.values())  # g CO2-eq per kWh
    assert intensity["CHE"] < intensity["ITA"]  # hydro and nuclear vs gas-heavy grid


def test_co2_is_energy_times_intensity() -> None:
    intensity = energy.carbon_intensity()
    grams = energy.co2_grams(0.5)
    for code, g_per_kwh in intensity.items():
        assert grams[code] == pytest.approx(0.5 * g_per_kwh)


@pytest.mark.parametrize(
    ("method", "described"),
    [
        ("CPU(Windows Emi)", "measured, Windows energy meter"),
        ("CPU(Intel RAPL)", "measured, Intel RAPL"),
        ("CPU(TDP)", "estimated, CPU(TDP)"),
    ],
)
def test_the_legend_says_whether_cpu_energy_was_measured(method: str, described: str) -> None:
    assert energy.describe_cpu_method(method) == described
