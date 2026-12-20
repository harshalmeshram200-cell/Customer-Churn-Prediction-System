import joblib
import pandas as pd 
import matplotlib.pyplot as plt

# 1.Load the trained model
model = joblib.load("churn_model.joblib")
print("Model loaded successfully...")

# 2. Access preprocessing pipeline
preprocessor = model.named_steps["preprocessor"]


# 3. Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# 4. Access trained classifier
classifier = model.named_steps["classifier"]

# 5. Calculate feature importance
if hasattr(classifier, "coef_"):

    importance_values = classifier.coef_[0]

    feature_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    feature_df["Absolute Importance"] = (
        feature_df["Importance"].abs()
    )

    feature_df = feature_df.sort_values(
        by="Absolute Importance",
        ascending=False
    )

elif hasattr(classifier, "feature_importances_"):

    importance_values = classifier.feature_importances_

    feature_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    feature_df["Absolute Importance"] = (
        feature_df["Importance"].abs()
    )

    feature_df = feature_df.sort_values(
        by="Absolute Importance",
        ascending=False
    )

else:
    raise ValueError("Feature importance is not available.")

# 6. Display top 15 features
top_features = feature_df.head(15)

print("\nTOP 15 IMPORTANT FEATURES:")
print(top_features[["Feature", "Importance"]].to_string(index=False))

# 7. Plot feature importance
plt.figure(figsize=(10, 7))

plot_data = top_features.sort_values("Importance")

plt.barh(
    plot_data["Feature"],
    plot_data["Importance"]
)

plt.title("Top 15 Customer Churn Features")
plt.xlabel("Model Coefficient / Importance")
plt.ylabel("Features")

plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.show()

# 8. Save feature analysis
feature_df.to_csv("feature_importance.csv", index=False)

print("\nFeature analysis completed!")
print("Graph saved as feature_importance.png")
print("Results saved as feature_importance.csv")
