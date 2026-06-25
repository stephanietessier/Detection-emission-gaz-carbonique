from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_co2_data.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Lance d'abord : python src/generate_data.py")

    df = pd.read_csv(DATA_PATH)
    target = "co2_tons_year"
    X = df.drop(columns=[target])
    y = df[target]

    categorical_features = ["organization_type", "energy_type"]
    numerical_features = [col for col in X.columns if col not in categorical_features]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=250,
        random_state=42,
        max_depth=12,
        min_samples_leaf=2,
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"MAE : {mae:.2f} tonnes CO2/an")
    print(f"R²  : {r2:.3f}")

    joblib.dump(pipeline, MODEL_DIR / "co2_model.joblib")

    sample = X_test.copy()
    sample["actual_co2_tons_year"] = y_test.values
    sample["predicted_co2_tons_year"] = predictions.round(2)
    sample.head(30).to_csv(OUTPUT_DIR / "predictions_sample.csv", index=False)

    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    importance_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    importance_df = importance_df.sort_values("importance", ascending=False).head(12)

    plt.figure(figsize=(10, 6))
    plt.barh(importance_df["feature"], importance_df["importance"])
    plt.gca().invert_yaxis()
    plt.title("Importance des variables pour estimer les émissions de CO₂")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=160)
    print(f"Modèle sauvegardé : {MODEL_DIR / 'co2_model.joblib'}")
    print(f"Graphique sauvegardé : {OUTPUT_DIR / 'feature_importance.png'}")


if __name__ == "__main__":
    main()
