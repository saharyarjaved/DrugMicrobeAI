from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PYTHON = sys.executable

SEEDS = [42, 52, 62, 72, 82]

TRAINING_STEPS = [
    ("GCN", "src.training.train_gcn_clean"),
    ("GAT", "src.training.train_gat_clean"),
    ("HaGAT", "src.training.train_hagat_clean"),
    ("Hierarchical-HaGAT", "src.training.train_hierarchical_hagat"),
    ("H-HaGAT - Relation Attention", "src.training.train_hierarchical_hagat_no_relation_attention"),
    ("H-HaGAT - Second MP", "src.training.train_hierarchical_hagat_no_second_mp"),
]

ANALYSIS_STEPS = [
    ("Integrity audit", "src.evaluation.final_integrity_audit"),
    ("Statistical analysis", "src.evaluation.final_statistical_analysis"),
    ("Degree popularity baseline", "src.evaluation.degree_popularity_baseline"),
    ("H-HaGAT vs degree bootstrap", "src.evaluation.hagat_vs_degree_bootstrap"),
    ("H-HaGAT error analysis", "src.evaluation.hierarchical_hagat_error_analysis"),
    ("Publication tables", "src.evaluation.build_publication_tables"),
]


def run_command(label: str, module: str, *args: str) -> bool:
    print()
    print("=" * 70)
    print(label)
    print("=" * 70)
    print(f"Running: python -m {module} {' '.join(args)}")

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    result = subprocess.run(
        [PYTHON, "-m", module, *args],
        cwd=ROOT,
        env=env,
    )

    if result.returncode != 0:
        print(f"[FAIL] {label} (exit code {result.returncode})")
        return False

    print(f"[PASS] {label}")
    return True


def run_training() -> bool:
    total = len(TRAINING_STEPS) * len(SEEDS)
    current = 0

    print()
    print("=" * 70)
    print("FULL MULTI-SEED RETRAINING")
    print("=" * 70)
    print(f"Models : {len(TRAINING_STEPS)}")
    print(f"Seeds  : {SEEDS}")
    print(f"Runs   : {total}")

    for model_name, module in TRAINING_STEPS:
        for seed in SEEDS:
            current += 1
            label = f"[{current}/{total}] {model_name} | seed={seed}"

            if not run_command(label, module, str(seed)):
                return False

    return True


def run_analysis() -> bool:
    for label, module in ANALYSIS_STEPS:
        if not run_command(label, module):
            return False

    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="DrugMicrobeAI reproducible research pipeline"
    )

    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Run fresh training for all six models across five seeds.",
    )

    args = parser.parse_args()

    print()
    print("=" * 70)
    print("DrugMicrobeAI Research Pipeline")
    print("=" * 70)
    print(f"Project root: {ROOT}")
    print(f"Python: {PYTHON}")

    if args.retrain:
        print()
        print("MODE: FULL RESEARCH RETRAIN")
        print("Six models × five seeds = 30 training runs.")
        print("Existing result files may be replaced by fresh runs.")

        if not run_training():
            print()
            print("RESEARCH PIPELINE: FAIL")
            print("Training stage failed.")
            return 1
    else:
        print()
        print("MODE: VERIFY EXISTING RESULTS")

    if not run_analysis():
        print()
        print("RESEARCH PIPELINE: FAIL")
        print("Analysis stage failed.")
        return 1

    print()
    print("=" * 70)
    print("PIPELINE SUMMARY")
    print("=" * 70)

    if args.retrain:
        print("Training : PASS")
    else:
        print("Training : SKIPPED (verification mode)")

    print("Analysis : PASS")
    print()
    print("RESEARCH PIPELINE: PASS")
    print("All requested stages completed successfully.")
    print(f"Results directory: {ROOT / 'results'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
