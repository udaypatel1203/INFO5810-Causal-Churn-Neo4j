"""
Stage 4 of the KDD Pipeline: Causal Inference (Pearl's Ladder Rung 2 & 3).
Demonstrates Simpson's Paradox in retention discounts:
  - Naive dashboard: RetentionOffer appears to INCREASE churn (selection bias).
  - Confounder-adjusted IPW / DoWhy: Reveals true NEGATIVE ATE (offers REDUCE churn).
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "telco_churn.csv"


def fit_logistic_newton(X: np.ndarray, y: np.ndarray, steps: int = 12) -> np.ndarray:
    """Pure NumPy logistic regression (IRLS) for propensity score estimation."""
    beta = np.zeros(X.shape[1])
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -20, 20)))
        w = np.clip(p * (1.0 - p), 1e-6, None)
        H = X.T @ (w[:, None] * X) + 1e-4 * np.eye(X.shape[1])
        grad = X.T @ (y - p)
        beta += np.linalg.solve(H, grad)
    return 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -20, 20)))


def run_ipw_causal_analysis(df: pd.DataFrame) -> None:
    T = df["RetentionOffer"].to_numpy()
    Y = df["ChurnValue"].to_numpy()

    naive_treated = Y[T == 1].mean()
    naive_control = Y[T == 0].mean()
    naive_diff = naive_treated - naive_control

    # Confounder matrix Z: Contract, InternetService, PaymentMethod, Tenure, MonthlyCharges
    Z_df = pd.get_dummies(
        df[["Contract", "InternetService", "PaymentMethod", "TenureMonths", "MonthlyCharges"]],
        drop_first=True,
        dtype=float,
    )
    Z_df["TenureMonths"] = (Z_df["TenureMonths"] - Z_df["TenureMonths"].mean()) / Z_df["TenureMonths"].std()
    Z_df["MonthlyCharges"] = (Z_df["MonthlyCharges"] - Z_df["MonthlyCharges"].mean()) / Z_df["MonthlyCharges"].std()
    X = np.column_stack([np.ones(len(Z_df)), Z_df.to_numpy()])

    # Propensity score e(Z) = P(RetentionOffer = 1 | Z)
    ps = np.clip(fit_logistic_newton(X, T), 0.03, 0.97)

    # Stabilized Hajek Inverse Probability Weighting (IPW) estimator
    w1 = T / ps
    w0 = (1 - T) / (1 - ps)
    y1_hat = np.sum(w1 * Y) / np.sum(w1)
    y0_hat = np.sum(w0 * Y) / np.sum(w0)
    ate_ipw = y1_hat - y0_hat

    print("=== CAUSAL RETENTION ANALYSIS (SIMPSON'S PARADOX CHECK) ===")
    print(f"Naive Association (Rung 1):")
    print(f"  Churn with Offer:    {naive_treated:.1%}")
    print(f"  Churn without Offer: {naive_control:.1%}")
    print(f"  Naive Difference:    {naive_diff:+.1%}  <-- Misleading selection bias!")
    print()
    print(f"Confounder-Adjusted Causal Effect (Rung 2 — IPW):")
    print(f"  E[Churn | do(Offer=1)]: {y1_hat:.1%}")
    print(f"  E[Churn | do(Offer=0)]: {y0_hat:.1%}")
    print(f"  True Causal ATE:        {ate_ipw:+.1%}  <-- Offers genuinely REDUCE churn!")

    # Optional DoWhy formal 4-step workflow (Model -> Identify -> Estimate -> Refute)
    try:
        from dowhy import CausalModel

        df_model = pd.get_dummies(
            df[["RetentionOffer", "ChurnValue", "Contract", "InternetService", "PaymentMethod", "TenureMonths", "MonthlyCharges"]],
            drop_first=True,
            dtype=float,
        )
        confounders = [c for c in df_model.columns if c not in ("RetentionOffer", "ChurnValue")]
        model = CausalModel(
            data=df_model,
            treatment="RetentionOffer",
            outcome="ChurnValue",
            common_causes=confounders,
        )
        identified = model.identify_effect(proceed_when_unidentifiable=True)
        estimate = model.estimate_effect(identified, method_name="backdoor.propensity_score_weighting")
        refute = model.refute_estimate(identified, estimate, method_name="placebo_treatment_refuter")
        print(f"\nDoWhy IPW Estimate: {estimate.value:+.4f} | Placebo Refutation: {refute.new_effect:+.4f}")
    except ImportError:
        print("\n(Install `dowhy` via requirements.txt to also run the formal DoWhy 4-step refutation suite.)")


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    run_ipw_causal_analysis(df)
