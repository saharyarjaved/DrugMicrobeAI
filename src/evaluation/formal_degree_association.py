import pandas as pd
import numpy as np
from scipy.stats import spearmanr
import statsmodels.api as sm

INPUT = "results/error_analysis_with_training_degree.csv"

df = pd.read_csv(INPUT)

df["log_microbe_degree"] = np.log1p(
    df["microbe_train_degree"]
)

df["log_drug_degree"] = np.log1p(
    df["drug_train_degree"]
)

df["error"] = (
    df["error_type"] != "correct"
).astype(int)

df["false_negative"] = (
    df["error_type"] == "false_negative"
).astype(int)

df["false_positive"] = (
    df["error_type"] == "false_positive"
).astype(int)


print("=" * 110)
print("FORMAL DEGREE-ASSOCIATION ANALYSIS")
print("=" * 110)

print("\nTest pairs:", len(df))


# ============================================================
# SPEARMAN: DEGREE -> PREDICTED PROBABILITY
# ============================================================

def spearman_report(x, y, name_x, name_y):
    rho, p = spearmanr(x, y)

    print("\n" + "-" * 110)
    print(f"SPEARMAN: {name_x} vs {name_y}")
    print("-" * 110)

    print(f"rho      = {rho:.6f}")
    print(f"p-value  = {p:.6g}")
    print(f"n        = {len(x)}")

    return {
        "x": name_x,
        "y": name_y,
        "rho": rho,
        "p_value": p,
        "n": len(x),
    }


spearman_results = []

spearman_results.append(
    spearman_report(
        df["microbe_train_degree"],
        df["prob_mean"],
        "Microbe training degree",
        "Mean prediction probability",
    )
)

spearman_results.append(
    spearman_report(
        df["drug_train_degree"],
        df["prob_mean"],
        "Drug training degree",
        "Mean prediction probability",
    )
)


# ============================================================
# SPEARMAN: DEGREE -> ERROR
# ============================================================

spearman_results.append(
    spearman_report(
        df["microbe_train_degree"],
        df["error"],
        "Microbe training degree",
        "Prediction error",
    )
)

spearman_results.append(
    spearman_report(
        df["drug_train_degree"],
        df["error"],
        "Drug training degree",
        "Prediction error",
    )
)


# ============================================================
# LOGISTIC REGRESSION HELPER
# ============================================================

def logistic_report(
    x,
    y,
    predictor_name,
    outcome_name,
):
    X = pd.DataFrame({
        "intercept": 1.0,
        "degree_log1p": x.astype(float),
    })

    y = y.astype(int)

    print("\n" + "-" * 110)
    print(f"LOGISTIC REGRESSION: {predictor_name} -> {outcome_name}")
    print("-" * 110)

    try:
        model = sm.Logit(y, X).fit(
            disp=False,
            maxiter=200,
        )

        beta = model.params["degree_log1p"]
        p_value = model.pvalues["degree_log1p"]
        ci_low, ci_high = model.conf_int().loc[
            "degree_log1p"
        ]

        odds_ratio = np.exp(beta)
        or_low = np.exp(ci_low)
        or_high = np.exp(ci_high)

        print(f"beta              = {beta:.6f}")
        print(f"odds ratio        = {odds_ratio:.6f}")
        print(f"95% CI OR         = [{or_low:.6f}, {or_high:.6f}]")
        print(f"p-value           = {p_value:.6g}")
        print(f"McFadden pseudo-R2 = {model.prsquared:.6f}")
        print(f"n                 = {len(y)}")

        return {
            "predictor": predictor_name,
            "outcome": outcome_name,
            "beta": beta,
            "odds_ratio": odds_ratio,
            "or_low_95": or_low,
            "or_high_95": or_high,
            "p_value": p_value,
            "pseudo_r2": model.prsquared,
            "n": len(y),
            "status": "ok",
        }

    except Exception as e:
        print("MODEL FAILED:", repr(e))

        return {
            "predictor": predictor_name,
            "outcome": outcome_name,
            "beta": np.nan,
            "odds_ratio": np.nan,
            "or_low_95": np.nan,
            "or_high_95": np.nan,
            "p_value": np.nan,
            "pseudo_r2": np.nan,
            "n": len(y),
            "status": str(e),
        }


logistic_results = []

logistic_results.append(
    logistic_report(
        df["log_microbe_degree"],
        df["error"],
        "Microbe training degree",
        "Prediction error",
    )
)

logistic_results.append(
    logistic_report(
        df["log_drug_degree"],
        df["error"],
        "Drug training degree",
        "Prediction error",
    )
)


# ============================================================
# ERROR TYPE MODELS
# ============================================================

# Only positive examples can be false negatives.
positive = df[df["true_label"] == 1].copy()

# Only pseudo-negative examples can be false positives.
negative = df[df["true_label"] == 0].copy()


print("\n" + "=" * 110)
print("POSITIVE-ONLY: DEGREE -> FALSE NEGATIVE")
print("=" * 110)

if positive["false_negative"].nunique() >= 2:
    logistic_results.append(
        logistic_report(
            np.log1p(positive["microbe_train_degree"]),
            positive["false_negative"],
            "Microbe training degree",
            "False negative among positives",
        )
    )

    logistic_results.append(
        logistic_report(
            np.log1p(positive["drug_train_degree"]),
            positive["false_negative"],
            "Drug training degree",
            "False negative among positives",
        )
    )
else:
    print("Insufficient outcome variation for logistic regression.")


print("\n" + "=" * 110)
print("PSEUDO-NEGATIVE-ONLY: DEGREE -> FALSE POSITIVE")
print("=" * 110)

if negative["false_positive"].nunique() >= 2:
    logistic_results.append(
        logistic_report(
            np.log1p(negative["microbe_train_degree"]),
            negative["false_positive"],
            "Microbe training degree",
            "False positive among pseudo-negatives",
        )
    )

    logistic_results.append(
        logistic_report(
            np.log1p(negative["drug_train_degree"]),
            negative["false_positive"],
            "Drug training degree",
            "False positive among pseudo-negatives",
        )
    )
else:
    print("Insufficient outcome variation for logistic regression.")


# ============================================================
# SAVE RESULTS
# ============================================================

spearman_df = pd.DataFrame(spearman_results)
logistic_df = pd.DataFrame(logistic_results)

spearman_df.to_csv(
    "results/formal_degree_spearman_tests.csv",
    index=False,
)

logistic_df.to_csv(
    "results/formal_degree_logistic_tests.csv",
    index=False,
)


print("\n" + "=" * 110)
print("SUMMARY")
print("=" * 110)

print("\nSpearman tests:")
print(spearman_df.to_string(index=False))

print("\nLogistic tests:")
print(logistic_df.to_string(index=False))

print("\nSaved:")
print("results/formal_degree_spearman_tests.csv")
print("results/formal_degree_logistic_tests.csv")
