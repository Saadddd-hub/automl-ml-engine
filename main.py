# from src.data_ingestion import download_data

# if __name__ == "__main__":
#     download_data()



import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import DataPreprocessor
from src.trainer import ModelTrainer
from src.evaluator import ModelEvaluator
from src.utils import detect_target_column
from src.shap_explainer import ShapExplainer

import joblib
import matplotlib.pyplot as plt


# Load dataset
df = pd.read_csv("data/dataset.csv")

print(df.columns)

#target_column = "species"  # CHANGE THIS
target_column = detect_target_column(df)
print(f"🎯 Auto-detected target column: {target_column}")
if target_column not in df.columns:
    raise ValueError("Target column detection failed")

# Detect problem type
if df[target_column].nunique() < 20:
    task_type = "classification"
else:
    task_type = "regression"

print(f"Task Type: {task_type}")

# Preprocess
preprocessor = DataPreprocessor(target_column)
X, y = preprocessor.fit_transform(df)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train models
trainer = ModelTrainer(task_type)
models = trainer.train(X_train, y_train)

# ✅ CREATE EVALUATOR FIRST (FIX)
evaluator = ModelEvaluator(task_type)

# 🔁 Cross-Validation
print("\n🔁 Running Cross-Validation...")
cv_results = evaluator.cross_validate(models, X, y)

print("\n📊 Cross-Validation Results:")
for model, metrics in cv_results.items():
    print(f"{model} → Mean: {metrics['cv_mean']:.4f}, Std: {metrics['cv_std']:.4f}")

# 📊 Evaluation
results = evaluator.evaluate(models, X_test, y_test)

# 🏆 Leaderboard
leaderboard = evaluator.get_leaderboard(results, cv_results)

print("\n🏆 Leaderboard:")
for i, (model, score) in enumerate(leaderboard, 1):
    print(f"{i}. {model} → Score: {score:.4f}")

# 🔥 Best model
best_model_name, best_model = evaluator.get_best_model(models, leaderboard)

print(f"\n🔥 Best Model: {best_model_name}")

# SHAP Explainability
print("\n🔍 Generating SHAP explanations...")

# Use small sample (important for performance)
X_sample = X_train[:50]

shap_explainer = ShapExplainer(best_model)
shap_explainer.create_explainer(X_sample)

shap_values = shap_explainer.explain(X_sample)

# Global explanation
shap_explainer.summary_plot(shap_values, X_sample)

plt.show()

# Print results
print("\n📊 Model Performance:")
for model, metrics in results.items():
    print(f"\n{model}")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")


# Save best model
safe_name = best_model_name.replace(" ", "_")
joblib.dump(best_model, f"models/{safe_name}.pkl")

print(f"💾 Model saved: models/{safe_name}.pkl")