# Estimation des émissions de CO₂ — Projet Machine Learning AI for Good

Ce projet montre comment créer un modèle de machine learning capable d'estimer les émissions de CO₂ à partir de données imaginées sur des bâtiments, véhicules ou petites organisations.

> ⚠️ Les données sont fictives et servent uniquement à l'apprentissage. Pour un usage réel, il faut utiliser des données vérifiées, auditées et contextualisées.

## Objectif

Prédire les émissions annuelles de CO₂ en tonnes à partir de variables comme :

- consommation électrique annuelle,
- consommation de gaz,
- distance parcourue par des véhicules,
- type d'énergie,
- surface du bâtiment,
- nombre d'employés,
- présence d'énergie renouvelable.

## Structure

```text
co2_emissions_estimation_project/
├── data/
│   └── synthetic_co2_data.csv
├── notebooks/
│   └── co2_emissions_colab_demo.ipynb
├── src/
│   ├── generate_data.py
│   ├── train_model.py
│   └── predict.py
├── models/
│   └── co2_model.joblib
├── outputs/
│   ├── feature_importance.png
│   └── predictions_sample.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation locale

```bash
pip install -r requirements.txt
```

## Générer les données fictives

```bash
python src/generate_data.py
```

## Entraîner le modèle

```bash
python src/train_model.py
```

## Faire une prédiction

```bash
python src/predict.py
```

## Exemple de cas d'usage

Ce projet peut servir à créer :

- un tableau de bord de suivi carbone,
- un outil pédagogique pour comprendre les émissions,
- une preuve de concept pour villes intelligentes,
- un projet GitHub AI for Good.

## Modèle utilisé

Le modèle principal est un `RandomForestRegressor`, simple à utiliser et capable de gérer des relations non linéaires.

## Idées d'amélioration

- Ajouter des facteurs d'émission par pays.
- Ajouter des données météorologiques.
- Créer une interface Streamlit.
- Ajouter une carte interactive.
- Comparer plusieurs modèles : Linear Regression, XGBoost, Gradient Boosting.
- Ajouter SHAP pour expliquer les prédictions.
