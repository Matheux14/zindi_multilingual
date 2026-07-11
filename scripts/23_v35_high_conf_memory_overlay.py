
# -*- coding: utf-8 -*-
"""
V35 ? High-confidence memory overlay on V9.
CPU-only version: no torch, no v30 import.
"""

from pathlib import Path
import json
import re
from collections import Counter

import numpy as np
import pandas as pd


ROOT = Path(".")
OUT = ROOT / "work/v35_high_conf_memory_overlay"
OUT.mkdir(parents=True, exist_ok=True)


def norm(x):
    if pd.isna(x):
        return ""
    return " ".join(str(x).replace("\n", " ").replace("\r", " ").split()).strip()


def subset_from_id(x):
    parts = str(x).split("_")
    if len(parts) >= 5 and parts[0] == "ID":
        return parts[2] + "_" + parts[3]
    return "UNK_UNK"


def find_file(names):
    for name in names:
        p = ROOT / name
        if p.exists():
            return p
    hits = []
    for name in names:
        hits += list(ROOT.glob(f"**/{name}"))
    if hits:
        return hits[0]
    raise FileNotFoundError(names)


def detect_question_col(df):
    for c in ["Question", "question", "query", "Query", "input", "Input", "text", "Text"]:
        if c in df.columns:
            return c
    bad = {"ID", "id", "Answer", "answer", "Target", "target", "Response", "response", "TargetRLF1", "TargetR1F1", "TargetLLM"}
    candidates = [c for c in df.columns if c not in bad and not str(c).lower().startswith("target")]
    scores = []
    for c in candidates:
        vals = df[c].astype(str).map(norm)
        scores.append((vals.str.len().mean(), vals.nunique(), c))
    scores.sort(reverse=True)
    return scores[0][2]


def detect_answer_col(df, qcol):
    for c in ["Answer", "answer", "Target", "target", "Response", "response", "TargetRLF1", "TargetR1F1", "TargetLLM"]:
        if c in df.columns and c != qcol:
            return c
    bad = {"ID", "id", qcol}
    candidates = [c for c in df.columns if c not in bad]
    scores = []
    for c in candidates:
        vals = df[c].astype(str).map(norm)
        scores.append((vals.str.len().mean(), vals.nunique(), c))
    scores.sort(reverse=True)
    return scores[0][2]


def load_gold():
    train_path = find_file(["Train.csv", "train.csv"])
    val_path = find_file(["Validation.csv", "validation.csv", "Valid.csv", "valid.csv", "Val.csv", "val.csv"])

    train = pd.read_csv(train_path)
    val = pd.read_csv(val_path)

    tq = detect_question_col(train)
    vq = detect_question_col(val)
    ta = detect_answer_col(train, tq)
    va = detect_answer_col(val, vq)

    tr = pd.DataFrame({
        "ID": train["ID"].astype(str),
        "subset": train["ID"].astype(str).map(subset_from_id),
        "answer": train[ta].map(norm),
    })

    va_df = pd.DataFrame({
        "ID": val["ID"].astype(str),
        "subset": val["ID"].astype(str).map(subset_from_id),
        "answer": val[va].map(norm),
    })

    all_data = pd.concat([tr, va_df], ignore_index=True)
    return all_data


def rouge1_f1(pred, ref):
    pt = re.findall(r"\w+", norm(pred).lower(), flags=re.UNICODE)
    rt = re.findall(r"\w+", norm(ref).lower(), flags=re.UNICODE)
    if not pt or not rt:
        return 0.0
    pc, rc = Counter(pt), Counter(rt)
    overlap = sum(min(pc[k], rc[k]) for k in pc.keys() & rc.keys())
    if overlap == 0:
        return 0.0
    p = overlap / len(pt)
    r = overlap / len(rt)
    return 2 * p * r / (p + r)


def lcs_len(a, b):
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            if x == y:
                cur.append(prev[j - 1] + 1)
            else:
                cur.append(max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l_f1(pred, ref):
    pt = re.findall(r"\w+", norm(pred).lower(), flags=re.UNICODE)
    rt = re.findall(r"\w+", norm(ref).lower(), flags=re.UNICODE)
    if not pt or not rt:
        return 0.0
    l = lcs_len(pt, rt)
    if l == 0:
        return 0.0
    p = l / len(pt)
    r = l / len(rt)
    return 2 * p * r / (p + r)


v31_pred_path = ROOT / "work/v31_all_data_loo_cv/V31_all_data_loo_predictions.csv"
v30_test_path = ROOT / "work/v30_all_data_memory_qa/V30_test_retrieval_review.csv"
v9_path = ROOT / "work/v9_candidate_weak/FINAL_REVIEWED_v9_manual_clean_rouge_only_NO_BOM.csv"
sample_path = ROOT / "SampleSubmission.csv"

for fp in [v31_pred_path, v30_test_path, v9_path, sample_path]:
    if not fp.exists():
        raise FileNotFoundError(fp)

all_data = load_gold()
pred = pd.read_csv(v31_pred_path)
test_pred = pd.read_csv(v30_test_path)
v9 = pd.read_csv(v9_path)
sample = pd.read_csv(sample_path)

gold = all_data[["ID", "answer"]].rename(columns={"answer": "gold_answer"})
pred = pred.merge(gold, on="ID", how="left")

pred["rouge1"] = [rouge1_f1(p, r) for p, r in zip(pred["pred_answer"], pred["gold_answer"])]
pred["rougeL"] = [rouge_l_f1(p, r) for p, r in zip(pred["pred_answer"], pred["gold_answer"])]
pred["rouge_avg"] = (pred["rouge1"] + pred["rougeL"]) / 2

weak = pred[pred["subset"].isin(["Aka_Gha", "Amh_Eth", "Eng_Gha"])].copy()

rows = []
for subset, g in weak.groupby("subset"):
    quantiles = sorted(set(np.quantile(g["retrieval_score"], np.linspace(0.50, 0.995, 30))))
    fixed = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    thresholds = sorted(set([float(x) for x in quantiles + fixed]))

    for th in thresholds:
        s = g[g["retrieval_score"] >= th]
        if len(s) == 0:
            continue
        rows.append({
            "subset": subset,
            "threshold": th,
            "n": int(len(s)),
            "coverage": float(len(s) / len(g)),
            "rouge1": float(s["rouge1"].mean()),
            "rougeL": float(s["rougeL"].mean()),
            "rouge_avg": float(s["rouge_avg"].mean()),
            "median_score": float(s["retrieval_score"].median()),
            "min_score": float(s["retrieval_score"].min()),
        })

bins = pd.DataFrame(rows).sort_values(["subset", "rouge_avg", "n"], ascending=[True, False, False])
bins_path = OUT / "V35_calibration_bins.csv"
bins.to_csv(bins_path, index=False, encoding="utf-8-sig")

print("\n=== V35 CALIBRATION TOP BY SUBSET ===")
for subset in ["Aka_Gha", "Amh_Eth", "Eng_Gha"]:
    print("\n---", subset, "---")
    print(
        bins[(bins["subset"] == subset) & (bins["n"] >= 20)]
        .sort_values(["rouge_avg", "n"], ascending=[False, False])
        .head(20)
        .to_string(index=False)
    )

chosen = {}
for subset in ["Aka_Gha", "Amh_Eth", "Eng_Gha"]:
    b = bins[(bins["subset"] == subset) & (bins["n"] >= 20)].copy()

    c = b[b["rouge_avg"] >= 0.55].sort_values(["n", "rouge_avg"], ascending=[False, False])
    if len(c) == 0:
        c = b[b["rouge_avg"] >= 0.50].sort_values(["rouge_avg", "n"], ascending=[False, False])
    if len(c) == 0:
        c = bins[(bins["subset"] == subset) & (bins["n"] >= 10) & (bins["rouge_avg"] >= 0.55)].sort_values(["n", "rouge_avg"], ascending=[False, False])

    if len(c):
        chosen[subset] = float(c.iloc[0]["threshold"])

print("\n=== V35 CHOSEN THRESHOLDS ===")
print(json.dumps(chosen, indent=2))

tp = test_pred.copy()
tp["subset"] = tp["subset"].astype(str)
tp["threshold"] = tp["subset"].map(chosen)

sel = tp[tp["threshold"].notna() & (tp["retrieval_score"] >= tp["threshold"])].copy()
sel["pred_len"] = sel["pred_answer"].map(norm).str.len()
sel = sel[sel["pred_len"] >= 40].copy()

current = v9[["ID", "TargetRLF1"]].rename(columns={"TargetRLF1": "current_TargetRLF1"})
sel = sel.merge(current, on="ID", how="left")
sel["pred_norm"] = sel["pred_answer"].map(norm)
sel["current_norm"] = sel["current_TargetRLF1"].map(norm)
sel = sel[sel["pred_norm"] != sel["current_norm"]].copy()

sel = (
    sel.sort_values(["ID", "retrieval_score"], ascending=[True, False])
    .groupby("ID", group_keys=False)
    .head(1)
    .reset_index(drop=True)
)

sel_path = OUT / "V35_selected_test_candidates.csv"
sel.to_csv(sel_path, index=False, encoding="utf-8-sig")


def make_submission(filename, identical=False):
    out = v9.copy()
    cmap = dict(zip(sel["ID"].astype(str), sel["pred_answer"].astype(str)))
    changed = []

    for idx, rid in enumerate(out["ID"].astype(str)):
        if rid in cmap:
            ans = cmap[rid]
            out.at[idx, "TargetRLF1"] = ans
            if identical:
                out.at[idx, "TargetR1F1"] = ans
                out.at[idx, "TargetLLM"] = ans
            changed.append(rid)

    out = out[["ID", "TargetRLF1", "TargetR1F1", "TargetLLM"]]
    path = OUT / filename
    out.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return path, changed


rlf_path, rlf_changed = make_submission("SUBMISSION_V35A_RLF_ONLY_HIGHCONF_MEMORY_PLUS_V9_NO_BOM.csv", identical=False)
ident_path, ident_changed = make_submission("SUBMISSION_V35B_IDENTICAL_HIGHCONF_MEMORY_PLUS_V9_NO_BOM.csv", identical=True)

summary = {
    "v31_pred": str(v31_pred_path),
    "v30_test": str(v30_test_path),
    "base_v9": str(v9_path),
    "calibration_bins": str(bins_path),
    "chosen_thresholds": chosen,
    "selected_test_candidates": str(sel_path),
    "selected_rows": int(len(sel)),
    "selected_by_subset": sel["subset"].value_counts().to_dict() if len(sel) else {},
    "outputs": {
        "rlf_only": str(rlf_path),
        "identical_columns": str(ident_path),
    },
    "note": "CPU-only high-confidence memory overlay. V35A changes TargetRLF1 only; V35B writes identical answer to all targets."
}

summary_path = OUT / "V35_summary.json"
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("\n=== V35 SUMMARY ===")
print(json.dumps(summary, ensure_ascii=False, indent=2))

print("\n=== V35 SELECTED PREVIEW ===")
cols = [
    "ID", "subset", "retrieval_score", "threshold",
    "retrieved_ID", "retrieved_subset", "retrieved_source",
    "question", "retrieved_question", "current_TargetRLF1", "pred_answer"
]
cols = [c for c in cols if c in sel.columns]
print(sel[cols].head(80).to_string(index=False))

for path in [rlf_path, ident_path]:
    df = pd.read_csv(path)
    print("\nVALIDATE:", path)
    print("shape:", df.shape)
    print("columns:", df.columns.tolist())
    print("IDs unique:", df["ID"].nunique())
    print("nulls:", df.isna().sum().to_dict())
    print("same IDs as sample:", set(df["ID"].astype(str)) == set(sample["ID"].astype(str)))
    print("same shape as sample:", df.shape == sample.shape)
    print("first bytes:", path.read_bytes()[:10])
    print("header:", path.read_text(encoding="utf-8").splitlines()[0])
