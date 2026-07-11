from pathlib import Path
import pandas as pd
import hashlib
import json
import os

ROOT = Path(".").resolve()
OUT_DIR = ROOT / "work" / "v50_submission_inventory"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED = ["ID", "TargetRLF1", "TargetR1F1", "TargetLLM"]

def file_md5(path, chunk_size=1024*1024):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

rows = []

csv_files = list(ROOT.rglob("*.csv"))
print(f"Found CSV files: {len(csv_files)}")

for path in csv_files:
    rel = str(path.relative_to(ROOT))

    # Skip very huge candidate pools unless needed
    size_mb = path.stat().st_size / 1024 / 1024

    try:
        head = pd.read_csv(path, nrows=5)
        cols = list(head.columns)
    except Exception as e:
        rows.append({
            "path": rel,
            "size_mb": round(size_mb, 2),
            "status": f"read_error: {e}",
            "rows": None,
            "cols": None,
            "is_submission": False,
            "md5": None,
        })
        continue

    is_submission_like = cols == EXPECTED

    nrows = None
    md5 = None

    if is_submission_like:
        try:
            df_id = pd.read_csv(path, usecols=["ID"])
            nrows = len(df_id)
            md5 = file_md5(path)
        except Exception as e:
            nrows = f"count_error: {e}"

    rows.append({
        "path": rel,
        "size_mb": round(size_mb, 2),
        "status": "ok",
        "rows": nrows,
        "cols": "|".join(cols),
        "is_submission": is_submission_like,
        "md5": md5,
    })

inv = pd.DataFrame(rows)
inv = inv.sort_values(["is_submission", "size_mb"], ascending=[False, False])

out_all = OUT_DIR / "csv_inventory_all.csv"
out_sub = OUT_DIR / "submission_like_files.csv"

inv.to_csv(out_all, index=False, encoding="utf-8-sig")

subs = inv[inv["is_submission"] == True].copy()
subs.to_csv(out_sub, index=False, encoding="utf-8-sig")

print("\n" + "="*90)
print("SUBMISSION-LIKE FILES")
print("="*90)

if len(subs) == 0:
    print("No submission-like CSV found.")
else:
    print(subs[["path", "rows", "size_mb", "md5"]].to_string(index=False))

print("\nSaved:")
print(out_all)
print(out_sub)

# Also print suspicious CSVs that may be generated submissions but have different columns
print("\n" + "="*90)
print("SUSPICIOUS SMALL/MEDIUM CSV FILES")
print("="*90)

sus = inv[
    (inv["is_submission"] == False)
    & (inv["status"] == "ok")
    & (inv["size_mb"] < 30)
].copy()

keywords = ["submission", "v9", "v19", "safe", "v44", "target", "final", "metric", "blend", "rlf1"]
mask = sus["path"].str.lower().apply(lambda s: any(k in s for k in keywords))
sus = sus[mask]

if len(sus) == 0:
    print("No suspicious small CSV found.")
else:
    print(sus[["path", "size_mb", "cols"]].head(80).to_string(index=False))
