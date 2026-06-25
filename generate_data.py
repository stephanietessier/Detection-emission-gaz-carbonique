from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)


def generate_synthetic_data(n_samples: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    organization_type = rng.choice(
        ["school", "small_business", "clinic", "municipal_office", "warehouse"],
        size=n_samples,
        p=[0.22, 0.30, 0.16, 0.17, 0.15],
    )
    energy_type = rng.choice(
        ["grid", "natural_gas", "mixed", "renewable"],
        size=n_samples,
        p=[0.38, 0.22, 0.30, 0.10],
    )

    building_area_m2 = rng.normal(1800, 750, n_samples).clip(120, 7000)
    employees = rng.normal(55, 28, n_samples).clip(3, 250).astype(int)
    electricity_kwh_year = (building_area_m2 * rng.normal(145, 35, n_samples)).clip(5000, 1_500_000)
    gas_m3_year = (building_area_m2 * rng.normal(18, 9, n_samples)).clip(0, 350_000)
    vehicle_km_year = rng.normal(45_000, 28_000, n_samples).clip(0, 250_000)
    waste_kg_year = (employees * rng.normal(310, 90, n_samples)).clip(300, 120_000)
    renewable_percent = rng.beta(1.8, 4.5, n_samples) * 100

    # Ajustements fictifs selon le type d'énergie
    renewable_percent = np.where(energy_type == "renewable", renewable_percent + 45, renewable_percent)
    renewable_percent = np.where(energy_type == "natural_gas", renewable_percent * 0.45, renewable_percent)
    renewable_percent = renewable_percent.clip(0, 100)

    # Facteurs d'émission approximatifs et fictifs pour exercice pédagogique
    electricity_factor = 0.00018  # tonne CO2 par kWh
    gas_factor = 0.0019           # tonne CO2 par m3
    vehicle_factor = 0.00021      # tonne CO2 par km
    waste_factor = 0.00035        # tonne CO2 par kg

    renewable_reduction = 1 - (renewable_percent / 100 * 0.75)

    co2_tons_year = (
        electricity_kwh_year * electricity_factor * renewable_reduction
        + gas_m3_year * gas_factor
        + vehicle_km_year * vehicle_factor
        + waste_kg_year * waste_factor
    )

    type_bonus = pd.Series(organization_type).map({
        "school": 0.95,
        "small_business": 0.90,
        "clinic": 1.08,
        "municipal_office": 1.00,
        "warehouse": 1.22,
    }).to_numpy()

    noise = rng.normal(0, 8, n_samples)
    co2_tons_year = (co2_tons_year * type_bonus + noise).clip(1, None)

    df = pd.DataFrame({
        "organization_type": organization_type,
        "energy_type": energy_type,
        "building_area_m2": building_area_m2.round(1),
        "employees": employees,
        "electricity_kwh_year": electricity_kwh_year.round(0),
        "gas_m3_year": gas_m3_year.round(0),
        "vehicle_km_year": vehicle_km_year.round(0),
        "waste_kg_year": waste_kg_year.round(0),
        "renewable_percent": renewable_percent.round(1),
        "co2_tons_year": co2_tons_year.round(2),
    })
    return df


if __name__ == "__main__":
    df = generate_synthetic_data()
    output_path = DATA_DIR / "synthetic_co2_data.csv"
    df.to_csv(output_path, index=False)
    print(f"Données générées : {output_path}")
    print(df.head())
