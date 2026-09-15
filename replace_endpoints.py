from pathlib import Path

file_path = Path("server/main.py")

text = file_path.read_text(encoding="utf-8")

old = '''@app.get("/drugs")
def get_drugs():
    return [{"id": i, "name": f"Drug_{i}"} for i in range(20)]

@app.get("/microbes")
def get_microbes():
    return [{"id": i, "name": f"Microbe_{i}"} for i in range(10)]
'''

new = '''# ============================================================
# REAL DRUG & MICROBE DATA
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DRUGS_FILE = BASE_DIR / "data" / "raw" / "drugs.xlsx"
MICROBES_FILE = BASE_DIR / "data" / "raw" / "microbes.xlsx"


def load_drugs():
    df = pd.read_excel(DRUGS_FILE, header=None)

    return (
        df.iloc[:, 0]
        .dropna()
        .astype(str)
        .str.strip()
        .tolist()
    )


def load_microbes():
    df = pd.read_excel(MICROBES_FILE, header=None)

    return (
        df.iloc[:, 0]
        .dropna()
        .astype(str)
        .str.strip()
        .tolist()
    )


@app.get("/drugs")
def get_drugs():
    drugs = load_drugs()

    return [
        {"id": i, "name": drug}
        for i, drug in enumerate(drugs)
    ]


@app.get("/microbes")
def get_microbes():
    microbes = load_microbes()

    return [
        {"id": i, "name": microbe}
        for i, microbe in enumerate(microbes)
    ]
'''

if old not in text:
    print("ERROR: Original endpoints not found. File was NOT changed.")
else:
    text = text.replace(old, new)
    file_path.write_text(text, encoding="utf-8")
    print("SUCCESS: Real drug and microbe endpoints added.")
