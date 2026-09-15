import pandas as pd
import numpy as np
import statsmodels.api as sm

INPUT = "results/error_analysis_with_training_degree.csv"

df = pd.read_csv(INPUT)

df["error"] = (df["error_type"] != "correct").astype(int)
df["false_negative"] = (df["error_type"] == "false_negative").astype(int)
df["false_positive"] = (df["error_type"] == "false_positive").astype(int)


def fit(subset, outcome, title):
    X = subset[[
        "log_microbe_degree",
        "log_drug_degree",
    ]].copy()

    X = sm.add_constant(X)
    y = subset[outcome].astype(int)

    model = sm.Logit(y, X).fit(disp=False, maxiter=300)

    print("\n" + "-" * 100)
    print(title)
    print("-" * 100)

    rows = []

    for p in ["log_microbe_degree", "log_drug_degree"]:
        beta = model.params[p]
        ci = model.conf_int().loc[p]

        rows.append({
            "predictor": p,
            "odds_ratio": np.exp(beta),
            "or_low_95": np.exp(ci[0]),
            "or_high_95": np.exp(ci[1]),
            "p_value": model.pvalues[p],
        })

        print(
            f"{p}: OR={np.exp(beta):.6f}, "
            f"95% CI=[{np.exp(ci[0]):.6f}, {np.exp(ci[1]):.6f}], "
            f"p={model.pvalues[p]:.6g}"
        )

    print("n =", len(subset))

    return rows


results = []

# ============================================================
# Analysis variants
# ============================================================

variants = {
    "Full log1p degree": df.copy(),

    "Exclude top 1% microbe degree": df[
        df["microbe_train_degree"]
        <= df["microbe_train_degree"].quantile(0.99)
    ].copy(),

    "Exclude top 1% drug degree": df[
        df["drug_train_degree"]
        <= df["drug_train_degree"].quantile(0.99)
    ].copy(),

    "Exclude top 1% both": df[
        (df["microbe_train_degree"]
         <= df["microbe_train_degree"].quantile(0.99))
        &
        (df["drug_train_degree"]
         <= df["drug_train_degree"].quantile(0.99))
    ].copy(),
}


# ============================================================
# Run overall-error models
# ============================================================

for name, sub in variants.items():

    sub["log_microbe_degree"] = np.log1p(
        sub["microbe_train_degree"]
    )

    sub["log_drug_degree"] = np.log1p(
        sub["drug_train_degree"]
    )

    results.extend([
        {
            "analysis": name,
            "outcome": "overall_error",
            **r
        }
        for r in fit(
            sub,
            "error",
            f"{name} -> overall error",
        )
    ])


# ============================================================
# Positive-only FN
# ============================================================

for name, base in variants.items():

    sub = base[
        base["true_label"] == 1
    ].copy()

    sub["log_microbe_degree"] = np.log1p(
        sub["microbe_train_degree"]
    )

    sub["log_drug_degree"] = np.log1p(
        sub["drug_train_degree"]
    )

    results.extend([
        {
            "analysis": name,
            "outcome": "false_negative",
            **r
        }
        for r in fit(
            sub,
            "false_negative",
            f"{name} -> FN among positives",
        )
    ])


# ============================================================
# Pseudo-negative-only FP
# ============================================================

for name, base in variants.items():

    sub = base[
        base["true_label"] == 0
    ].copy()

    sub["log_microbe_degree"] = np.log1p(
        sub["microbe_train_degree"]
    )

    sub["log_drug_degree"] = np.log1p(
        sub["drug_train_degree"]
    )

    results.extend([
        {
            "analysis": name,
            "outcome": "false_positive",
            **r
        }
        for r in fit(
            sub,
            "false_positive",
            f"{name} -> FP among pseudo-negatives",
        )
    ])


out = pd.DataFrame(results)

out.to_csv(
    "results/degree_robustness_sensitivity.csv",
    index=False,
)

print("\n" + "=" * 100)
print("ROBUSTNESS RESULTS")
print("=" * 100)
print(out.to_string(index=False))

print("\nSaved:")
print("results/degree_robustness_sensitivity.csv")
