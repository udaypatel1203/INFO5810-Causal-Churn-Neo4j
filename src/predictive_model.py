"""
Stage 2 of the KDD Pipeline: Predictive Modeling (Rung 1 — Association).
Compares Logistic Regression and Decision Tree classifiers on the Telco dataset.
"""
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "telco_churn.csv"


def main():
    df = pd.read_csv(DATA_PATH)
    features = ["TenureMonths", "MonthlyCharges", "Contract", "InternetService", "PaymentMethod"]
    X = df[features]
    y = df["ChurnValue"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=5810, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["TenureMonths", "MonthlyCharges"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["Contract", "InternetService", "PaymentMethod"]),
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=5810),
        "Decision Tree (max_depth=5)": DecisionTreeClassifier(max_depth=5, random_state=5810),
    }

    print(f"Evaluating on {len(X_test):,} held-out subscribers (80/20 split):\n")
    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        print(f"  {name:28s} | Accuracy: {accuracy_score(y_test, preds):.1%} | ROC-AUC: {roc_auc_score(y_test, probs):.3f}")


if __name__ == "__main__":
    main()
