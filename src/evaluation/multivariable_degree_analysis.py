import pandas as pd
import numpy as np
import statsmodels.api as sm

INPUT = "results/error_analysis_with_training_degree.csv"

df = pd.read_csv(INPUT)

df["log_microbe_degree"] = np.log1p(df["microbe_train_degree"])
df["log_drug_degree"] = np.log1p(df["drug_train_degree"])

df["error"] = (
    df["error_type"] != "correct"
).astype(int)

df["false_negative"] = (
    df["error_type"] == "false_negative"
).astype(int)

df["false_positive"] = (
    df["error_type"] == "false_positive"
).astype(int)


def multivariable_logit(
    subset,
    outcome,
    title,
):
    X = subset[
        [
            "log_microbe_degree",
            "log_drug_degree",
        ]
    ].copy()

    X = sm.add_constant(X)

    y = subset[outcome].astype(int)

    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)

    model = sm.Logit(y, X).fit(
        disp=False,
        maxiter=300,
    )

    coef = model.params
    pvals = model.pvalues
    conf = model.conf_int()

    result = []

    for predictor in [
        "log_microbe_degree",
        "log_drug_degree",
    ]:
        beta = coef[predictor]
        p = pvals[predictor]

        low = conf.loc[predictor, 0]
        high = conf.loc[predictor, 1]

        or_value = np.exp(beta)
        or_low = np.exp(low)
        or_high = np.exp(high)

        print(
            f"\n{predictor}"
        )
        print(f"  beta       = {beta:.6f}")
        print(f"  odds ratio = {or_value:.6f}")
        print(
            f"  95% CI OR  = "
            f"[{or_low:.6f}, {or_high:.6f}]"
        )
        print(f"  p-value    = {p:.6g}")

        result.append({
            "outcome": title,
            "predictor": predictor,
            "beta": beta,
            "odds_ratio": or_value,
            "or_low_95": or_low,
            "or_high_95": or_high,
            "p_value": p,
            "pseudo_r2": model.prsquared,
            "n": len(subset),
        })

    print(
        f"\nMcFadden pseudo-R2 = "
        f"{model.prsquared:.6f}"
    )
    print(f"n = {len(subset)}")

    return result


results = []


# ------------------------------------------------------------
# Overall prediction error
# ------------------------------------------------------------

results.extend(
    multivariable_logit(
        df,
        "error",
        "MULTIVARIABLE: DEGREE -> OVERALL PREDICTION ERROR",
    )
)


# ------------------------------------------------------------
# Positive examples: false negatives
# ------------------------------------------------------------

positive = df[
    df["true_label"] == 1
].copy()

results.extend(
    multivariable_logit(
        positive,
        "false_negative",
        "MULTIVARIABLE: DEGREE -> FALSE NEGATIVE AMONG POSITIVES",
    )
)


# ------------------------------------------------------------
# Pseudo-negative examples: false positives
# ------------------------------------------------------------

negative = df[
    df["true_label"] == 0
].copy()

results.extend(
    multivariable_logit(
        negative,
        "false_positive",
        "MULTIVARIABLE: DEGREE -> FALSE POSITIVE AMONG PSEUDO-NEGATIVES",
    )
)


# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

result_df = pd.DataFrame(results)

result_df.to_csv(
    "results/multivariable_degree_logistic_tests.csv",
    index=False,
)

print("\n" + "=" * 110)
print("SAVED")
print("=" * 110)
print(
    "results/multivariable_degree_logistic_tests.csv"
)
