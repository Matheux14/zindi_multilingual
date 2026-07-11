import os
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(".").resolve()

print("="*80)
print("PROJECT AUDIT")
print("="*80)
print("ROOT:", ROOT)
print("PYTHON:", sys.executable)
print("VERSION:", sys.version)

print("\n" + "="*80)
print("TOP-LEVEL FILES")
print("="*80)
for p in sorted(ROOT.iterdir()):
    if p.is_file():
        print(f"{p.name:40s} {p.stat().st_size/1024/1024:8.2f} MB")
    else:
        print(f"{p.name:40s} <DIR>")

print("\n" + "="*80)
print("OFFICIAL CSV CHECK")
print("="*80)

for name in ["Train.csv", "Val.csv", "Test.csv", "SampleSubmission.csv"]:
    path = ROOT / name
    if not path.exists():
        print(f"[MISSING] {name}")
        continue

    df = pd.read_csv(path)
    print(f"\n{name}")
    print("shape:", df.shape)
    print("columns:", list(df.columns))

    if "subset" in df.columns:
        print("subset counts:")
        print(df["subset"].value_counts().to_string())

    if "ID" in df.columns:
        print("unique IDs:", df["ID"].nunique(), "/", len(df))

print("\n" + "="*80)
print("SUBMISSIONS")
print("="*80)

sub_dir = ROOT / "submissions"
if sub_dir.exists():
    files = sorted(sub_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        print("No submission CSV found.")
    for p in files[:30]:
        try:
            df = pd.read_csv(p, nrows=5)
            cols = list(df.columns)
            full = pd.read_csv(p, usecols=["ID"]) if "ID" in cols else None
            n = len(full) if full is not None else "?"
            print(f"{p.name:55s} rows={n} cols={cols}")
        except Exception as e:
            print(f"{p.name:55s} ERROR: {e}")
else:
    print("No submissions directory.")

print("\n" + "="*80)
print("WORK DIRECTORY")
print("="*80)

work_dir = ROOT / "work"
if work_dir.exists():
    for p in sorted(work_dir.rglob("*"), key=lambda p: p.stat().st_size if p.is_file() else 0, reverse=True)[:40]:
        if p.is_file():
            print(f"{str(p.relative_to(ROOT)):70s} {p.stat().st_size/1024/1024:8.2f} MB")
else:
    print("No work directory.")

print("\n" + "="*80)
print("SCRIPTS")
print("="*80)

scripts_dir = ROOT / "scripts"
if scripts_dir.exists():
    for p in sorted(scripts_dir.glob("*.py")):
        print(p.name)
else:
    print("No scripts directory.")

print("\n" + "="*80)
print("BASIC TEST/SAMPLE ALIGNMENT")
print("="*80)

test = pd.read_csv(ROOT / "Test.csv")
sample = pd.read_csv(ROOT / "SampleSubmission.csv")

print("Test rows:", len(test))
print("Sample rows:", len(sample))
print("Same ID order:", test["ID"].astype(str).tolist() == sample["ID"].astype(str).tolist())

expected_cols = ["ID", "TargetRLF1", "TargetR1F1", "TargetLLM"]
print("Sample has expected columns:", list(sample.columns) == expected_cols)

print("\nAudit complete.")
