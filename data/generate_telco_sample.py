"""
Generate a 7,043-row dataset matching the IBM Telco Customer Churn schema
with realistic retention-offer confounding (Simpson's Paradox) so you can
run the full Neo4j + ML + Causal Inference pipeline out of the box.

To use the official Kaggle CSV instead, download it and replace data/telco_churn.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd


def generate_dataset(n: int = 7043, seed: int = 5810) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Contracts: ~55% Month-to-month, ~21% One year, ~24% Two year
    contracts = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n,
        p=[0.55, 0.21, 0.24],
    )
    # Internet service: ~44% Fiber optic, ~34% DSL, ~22% No
    internet = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=n,
        p=[0.44, 0.34, 0.22],
    )
    # Payment method: ~34% Electronic check, rest split across other 3 methods
    payment = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    # Tenure (months) depends on contract length
    tenure = np.where(
        contracts == "Two year",
        rng.integers(24, 73, size=n),
        np.where(
            contracts == "One year",
            rng.integers(12, 60, size=n),
            rng.integers(1, 36, size=n),
        ),
    )

    # Monthly charges depend on internet tier
    base_charge = np.where(
        internet == "Fiber optic",
        rng.normal(86, 12, size=n),
        np.where(internet == "DSL", rng.normal(58, 10, size=n), rng.normal(23, 4, size=n)),
    )
    monthly_charges = np.round(np.clip(base_charge, 18.25, 118.75), 2)
    total_charges = np.round(monthly_charges * tenure, 2)

    # Latent churn risk score (confounder driving BOTH retention offer & churn!)
    logit_risk = (
        -2.25
        + 1.65 * (contracts == "Month-to-month")
        + 0.45 * (contracts == "One year")
        + 0.95 * (internet == "Fiber optic")
        + 0.25 * (internet == "DSL")
        + 0.85 * (payment == "Electronic check")
        - 0.032 * tenure
        + 0.012 * (monthly_charges - 60.0)
    )
    baseline_prob = 1.0 / (1.0 + np.exp(-logit_risk))

    # Selection bias: retention offers are targeted disproportionately at high-risk accounts!
    offer_prob = np.clip(0.06 + 0.72 * baseline_prob, 0.05, 0.85)
    retention_offer = rng.binomial(1, offer_prob)

    # True causal effect of retention offer: REDUCES churn log-odds by -0.85!
    actual_logit = logit_risk - 0.85 * retention_offer
    churn_prob = 1.0 / (1.0 + np.exp(-actual_logit))
    churn_value = rng.binomial(1, churn_prob)

    # Satisfaction score (1-5) & Churn Reason for Knowledge Graph / GraphRAG
    satisfaction = np.where(
        churn_value == 1,
        rng.choice([1, 2, 3], size=n, p=[0.45, 0.40, 0.15]),
        rng.choice([3, 4, 5], size=n, p=[0.20, 0.45, 0.35]),
    )

    reasons_fiber = [
        "Competitor made better offer",
        "Competitor had better devices",
        "Network reliability issues",
        "Price too high",
    ]
    reasons_other = [
        "Competitor made better offer",
        "Attitude of support person",
        "Price too high",
        "Moved out of service area",
    ]
    churn_reason = []
    for c, net in zip(churn_value, internet):
        if c == 0:
            churn_reason.append("None")
        elif net == "Fiber optic":
            churn_reason.append(rng.choice(reasons_fiber, p=[0.35, 0.28, 0.22, 0.15]))
        else:
            churn_reason.append(rng.choice(reasons_other, p=[0.32, 0.28, 0.25, 0.15]))

    df = pd.DataFrame(
        {
            "CustomerID": [f"CUST-{i:05d}" for i in range(1, n + 1)],
            "TenureMonths": tenure,
            "Contract": contracts,
            "InternetService": internet,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "SatisfactionScore": satisfaction,
            "RetentionOffer": retention_offer,
            "ChurnValue": churn_value,
            "ChurnLabel": np.where(churn_value == 1, "Yes", "No"),
            "ChurnReason": churn_reason,
        }
    )
    return df


if __name__ == "__main__":
    out_file = Path(__file__).resolve().parent / "telco_churn.csv"
    df = generate_dataset()
    df.to_csv(out_file, index=False)
    print(f"Saved {len(df):,} rows to {out_file}")
    print(f"Overall churn rate: {df['ChurnValue'].mean():.1%}")
    print("Churn by Contract:\n", df.groupby("Contract")["ChurnValue"].mean().round(3))
    print("Naive churn by RetentionOffer:\n", df.groupby("RetentionOffer")["ChurnValue"].mean().round(3))
