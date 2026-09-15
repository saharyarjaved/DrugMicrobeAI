from pathlib import Path
import subprocess
import sys

seeds = [62, 72, 82]
models = [
    "src.training.train_gcn_clean",
    "src.training.train_gat_clean",
    "src.training.train_hagat_clean",
]

for seed in seeds:
    for model in models:
        print("\n" + "=" * 80)
        print(f"RUNNING: {model} | SEED: {seed}")
        print("=" * 80)

        result = subprocess.run(
            [sys.executable, "-m", model, str(seed)],
            check=False
        )

        if result.returncode != 0:
            print(f"\n❌ FAILED: {model} seed {seed}")
            print(f"Return code: {result.returncode}")
            sys.exit(result.returncode)

        print(f"\n✅ COMPLETED: {model} seed {seed}")

print("\n" + "=" * 80)
print("ALL 9 ADDITIONAL RUNS COMPLETED")
print("=" * 80)
