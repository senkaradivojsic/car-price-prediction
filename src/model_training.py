import joblib
import pandas as pd
from data_preprocessing import split_features_and_target, build_preprocessor

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DATA_PATH = "data/cars_cleaned_with_features.csv"
MODEL_PATH = "models"


print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

print("Splitting features and target...")
X, y = split_features_and_target(df)

print(X.shape)
print(y.shape)

print("Splitting data into training and test sets...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Creating model pipeline...")

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42)
}

trained_models = {}

for name, regressor in models.items():

    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", regressor),
        ]
    )

    print(f"Training {name}...")
    model.fit(X_train, y_train)

    trained_models[name] = model


print("Saving model...")

for name, model in trained_models.items():

    model_path = f"{MODEL_PATH}/{name.lower().replace(' ', '_')}.pkl"

    joblib.dump(model, model_path)

    print(f"Model saved to: {model_path}")

print("All models saved successfully!")

