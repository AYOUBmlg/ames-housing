"""Build the demo data from the notebook's validated Ames Housing models."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


APP = Path(__file__).resolve().parent
PROJECT = APP.parents[1]
SURFACE_STEPS = list(range(-25, 26, 5))
BEST_PARAMS = {
    "Random Forest": {"modele__max_features": 0.4, "modele__min_samples_leaf": 1},
    "Gradient Boosting": {"modele__learning_rate": 0.08, "modele__max_depth": 3},
}
NOTEBOOK_MAE = {
    "Gradient Boosting": 14308.93,
    "Random Forest": 15588.00,
    "Prix médian": 52386.28,
}


def run_source(source: str, namespace: dict) -> None:
    exec(compile(source, "01_exploration_ames.ipynb", "exec"), namespace)


def build() -> dict:
    if Path.cwd() != PROJECT:
        raise SystemExit("Run this script from the directory containing ames_housing.csv.")

    notebook = json.loads((PROJECT / "01_exploration_ames.ipynb").read_text(encoding="utf-8-sig"))
    cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
    context = {"display": lambda *args: None}
    for cell_id in ("charger", "train-test", "prep-regles", "prep-iqr", "prep-pipeline"):
        run_source(cells[cell_id], context)

    run_source(cells["model-decoupages"], context)
    run_source(cells["model-recherche"].split("scores_par_annee =", 1)[0], context)
    context["recherches"] = {
        name: SimpleNamespace(best_params_=parameters) for name, parameters in BEST_PARAMS.items()
    }
    run_source(cells["model-fit"], context)

    test = context["X_test"]
    actual = context["y_test"]
    models = context["modeles_entraines"]
    predictions = {name: model.predict(test) for name, model in models.items()}
    mae = {name: round(mean_absolute_error(actual, price), 2) for name, price in predictions.items()}
    if len(test) != 341 or mae != NOTEBOOK_MAE:
        raise ValueError(f"Predictions no longer match the notebook benchmark: {len(test)=}, {mae=}")

    scenarios = []
    for change in SURFACE_STEPS:
        modified = test.copy()
        modified["Gr Liv Area"] = np.rint(modified["Gr Liv Area"] * (1 + change / 100)).astype(int)
        estimates = models["Gradient Boosting"].predict(modified)
        scenarios.append((modified["Gr Liv Area"].to_numpy(), estimates))

    center = SURFACE_STEPS.index(0)
    np.testing.assert_allclose(scenarios[center][1], predictions["Gradient Boosting"], atol=1e-8, rtol=0)

    records = []
    for position, (_, row) in enumerate(test.iterrows()):
        records.append({
            "id": f"{position + 1:03d}",
            "district": row["Neighborhood"],
            "area": int(row["Gr Liv Area"]),
            "year": int(row["Year Built"]),
            "quality": int(row["Overall Qual"]),
            "garage": int(row["Garage Cars"]) if pd.notna(row["Garage Cars"]) else None,
            "actual": int(actual.iloc[position]),
            "estimate": round(float(predictions["Gradient Boosting"][position]), 2),
            "variants": [[int(areas[position]), round(float(values[position]), 2)] for areas, values in scenarios],
        })

    largest_error = max(records, key=lambda item: abs(item["estimate"] - item["actual"]))
    price_median = float(models["Prix médian"].constant_.item())
    ordinary_case = min(records, key=lambda item: abs(item["actual"] - price_median))
    print(f"Verified {len(records)} sales, {len(SURFACE_STEPS)} surface settings and test MAE {mae}.")
    return {
        "cases": records,
        "steps": SURFACE_STEPS,
        "mae": mae,
        "ordinary": ordinary_case["id"],
        "largestError": largest_error["id"],
    }


if __name__ == "__main__":
    payload = json.dumps(build(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (APP / "dist" / "data.js").write_text(f"window.AMES_DATA = {payload};\n", encoding="utf-8")
