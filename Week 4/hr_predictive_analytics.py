from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "hr_employee_cleaned.csv"
VIZ_DIR = BASE_DIR / "visualizations"
OUT_DIR = BASE_DIR / "output"
VIZ_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)
df["Department"] = df["Department"].astype(str).str.strip().replace({"Hr": "HR", "It": "IT"})
df["Employment_Status"] = df["Employment_Status"].astype(str).str.strip()
df["Is_Resigned"] = (df["Employment_Status"] == "Resigned").astype(int)

feature_cols = [
    "Age",
    "Gender",
    "Department",
    "Job_Title",
    "Annual_Salary_INR",
    "Performance_Rating",
    "Work_Location",
]
X = df[feature_cols].copy()
y = df["Is_Resigned"].copy()

num_cols = ["Age", "Annual_Salary_INR", "Performance_Rating"]
cat_cols = ["Gender", "Department", "Job_Title", "Work_Location"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ]
)

models = {
    "Logistic Regression": Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)),
        ]
    ),
    "Decision Tree": Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", DecisionTreeClassifier(class_weight="balanced", max_depth=4, random_state=42)),
        ]
    ),
}

metrics_rows = []
plt.figure(figsize=(7, 5))

for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    metrics_rows.append(
        {
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1_Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
        }
    )

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.2f})")

    cm = confusion_matrix(y_test, y_pred)
    fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Resigned", "Resigned"],
        yticklabels=["Not Resigned", "Resigned"],
        ax=ax_cm,
    )
    ax_cm.set_title(f"Confusion Matrix — {name}")
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    fig_cm.tight_layout()
    fig_cm.savefig(VIZ_DIR / f"cm_{name.lower().replace(' ', '_')}.png", dpi=150)
    plt.close(fig_cm)

plt.plot([0, 1], [0, 1], "k--", label="Random Baseline (AUC = 0.50)")
plt.title("ROC Curve Comparison — Resignation Prediction")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(VIZ_DIR / "roc_curve_comparison.png", dpi=150)
plt.close()

metrics_df = pd.DataFrame(metrics_rows)
metrics_df.to_excel(OUT_DIR / "model_metrics_summary.xlsx", index=False)

print("=== MODEL EVALUATION SUMMARY ===")
print(metrics_df.to_string(index=False))