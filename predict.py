from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "co2_model.joblib"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Lance d'abord : python src/train_model.py")

    model = joblib.load(MODEL_PATH)

    example = pd.DataFrame([
        {
            "organization_type": "school",
            "energy_type": "mixed",
            "building_area_m2": 2200,
            "employees": 75,
            "electricity_kwh_year": 330000,
            "gas_m3_year": 42000,
            "vehicle_km_year": 38000,
            "waste_kg_year": 21000,
            "renewable_percent": 28,
        }
    ])

    prediction = model.predict(example)[0]
    print("Exemple d'organisation :")
    print(example.to_string(index=False))
    print(f"\nÉmissions estimées : {prediction:.2f} tonnes CO2/an")


if __name__ == "__main__":
    main()
