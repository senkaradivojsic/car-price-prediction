import joblib
import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from data_preprocessing import split_features_and_target



DATA_PATH = "data/cars_cleaned_with_features.csv"
MODEL_PATHS = {
    "Decision Tree": "models/decision_tree.pkl",
    "Gradient Boosting": "models/gradient_boosting.pkl",
    "Linear Regression": "models/linear_regression.pkl",
    "Random Forest": "models/random_forest.pkl"
}


print("Loading dataset...")
df = pd.read_csv(DATA_PATH)



print("Splitting features and target...")
X, y = split_features_and_target(df)



print("Creating the same train/test split...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)



print("Loading trained models...")
loaded_models = {}

for name, path in MODEL_PATHS.items():

    loaded_models[name] = joblib.load(path)



print("Making predictions...")
predictions = {}

for name, model in loaded_models.items():
    y_pred = model.predict(X_test)
    predictions[name] = y_pred



print("Calculating regression metrics...")
results = {}

for name, y_pred in predictions.items():
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    results[name] = {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }



metrics = pd.DataFrame(results).T
print("\nRegression metrics:")
print(metrics)



print("\nCreating prediction analysis tables...")
prediction_analyses = {}

for name, y_pred in predictions.items():

    prediction_analysis = pd.DataFrame({
        "actual_priceusd": y_test.values,
        "predicted_priceusd": y_pred,
    })

    prediction_analysis["error_priceusd"] = (
        prediction_analysis["actual_priceusd"] -
        prediction_analysis["predicted_priceusd"]
    )

    prediction_analysis["absolute_error_priceusd"] = (
        prediction_analysis["error_priceusd"].abs()
    )

    prediction_analyses[name] = prediction_analysis



print("\nPrediction examples:")
for name, analysis in prediction_analyses.items():
    print(f"\n{name} - Prediction Analysis:")
    print(analysis.sample(10, random_state=42))



print("\nLargest prediction errors:")
for name, analysis in prediction_analyses.items():
    print(f"\n{name} - Prediction Analysis:")
    print(analysis.sort_values("absolute_error_priceusd", ascending=False).head(10))

