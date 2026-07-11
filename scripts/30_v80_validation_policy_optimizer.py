#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V80 validation-first optimizer + submission builder.

1) optimize:
python -u scripts/30_v80_validation_policy_optimizer.py --mode optimize \
  --val_review work/v70_llm_candidate_selector/V70_val_eval_review.csv \
  --out_dir work/v80_validation_policy

2) build:
python -u scripts/30_v80_validation_policy_optimizer.py --mode build \
  --base work/v70_llm_candidate_selector/SUBMISSION_V72_COMBO_ENG5_AKA6_RLF1_R1_SYNC_KEEP_LLM_NO_BOM.csv \
  --guarded work/v70_llm_candidate_selector/V70_changed_candidates_guarded.csv \
  --policy work/v80_validation_policy/V80_policy_positive_total.csv \
  --out_dir work/v80_validation_policy/submissions
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


CONF_GRID = [0.72, 0.80, 0.85, 0.90, 0.95]
SIM_GRID = [0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
LEN_MIN_GRID = [0.20, 0.35, 0.50, 0.70]
LEN_MAX_GRID = [1.50, 2.00, 2.50, 3.50]


def clean_text(x):
    if pd.isna(x):
        return ""
    x = str(x).replace("\r", " ").replace("\n", " ")
    return re.sub(r"\s+", " ", x).strip()


def num(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_val(path):
    df = pd.read_csv(path, low_memory=False)
    required = [
        "ID", "subset", "choice", "confidence", "selected_sim",
        "base_rouge1", "base_rougeL", "base_rouge_avg",
        "selected_rouge1", "selected_rougeL", "selected_rouge_avg",
    ]
    miss = [c for c in required if c not in df.columns]
    if miss:
        raise ValueError(f"Missing columns in {path}: {miss}")

    df = num(df, [
        "confidence", "selected_sim", "base_rouge1", "base_rougeL",
        "base_rouge_avg", "selected_rouge1", "selected_rougeL",
        "selected_rouge_avg", "oracle_rouge_avg",
    ])
    df["choice"] = df["choice"].fillna("BASE").astype(str)
    df["subset"] = df["subset"].astype(str)
    df["is_change"] = df["choice"].ne("BASE")

    df["delta_r1"] = df["selected_rouge1"] - df["base_rouge1"]
    df["delta_rl"] = df["selected_rougeL"] - df["base_rougeL"]
    df["delta_avg"] = df["selected_rouge_avg"] - df["base_rouge_avg"]
    df["delta_score_keep_llm"] = 0.37 * df["delta_r1"] + 0.37 * df["delta_rl"]

    if "base_answer" in df.columns and "selected_answer" in df.columns:
        df["base_answer"] = df["base_answer"].map(clean_text)
        df["selected_answer"] = df["selected_answer"].map(clean_text)
        df["base_len"] = df["base_answer"].str.len().replace(0, np.nan)
        df["selected_len"] = df["selected_answer"].str.len()
        df["len_ratio"] = (df["selected_len"] / df["base_len"]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    else:
        df["len_ratio"] = 1.0

    return df


def policy_eval(df, subset, min_conf, min_sim, len_min, len_max):
    sub_all = df[df["subset"].eq(subset)]
    sub = sub_all[sub_all["is_change"]].copy()
    x = sub[
        (sub["confidence"] >= min_conf) &
        (sub["selected_sim"] >= min_sim) &
        (sub["len_ratio"] >= len_min) &
        (sub["len_ratio"] <= len_max)
    ].copy()

    total_rows = len(sub_all)
    subset_mean_delta_score = x["delta_score_keep_llm"].sum() / max(total_rows, 1)
    subset_mean_delta_avg = x["delta_avg"].sum() / max(total_rows, 1)

    if len(x) == 0:
        return dict(
            subset=subset, min_conf=min_conf, min_sim=min_sim,
            len_ratio_min=len_min, len_ratio_max=len_max,
            n=0, n_total_subset=total_rows, coverage=0.0,
            mean_delta_avg_selected=0.0, sum_delta_avg_selected=0.0,
            subset_mean_delta_avg=subset_mean_delta_avg,
            mean_delta_score_selected=0.0, sum_delta_score_selected=0.0,
            subset_mean_delta_score=subset_mean_delta_score,
            pos_rate=0.0, neg_rate=0.0, mean_conf=0.0, mean_sim=0.0
        )

    return dict(
        subset=subset, min_conf=min_conf, min_sim=min_sim,
        len_ratio_min=len_min, len_ratio_max=len_max,
        n=len(x), n_total_subset=total_rows, coverage=len(x) / max(total_rows, 1),
        mean_delta_avg_selected=x["delta_avg"].mean(),
        median_delta_avg_selected=x["delta_avg"].median(),
        sum_delta_avg_selected=x["delta_avg"].sum(),
        subset_mean_delta_avg=subset_mean_delta_avg,
        mean_delta_score_selected=x["delta_score_keep_llm"].mean(),
        sum_delta_score_selected=x["delta_score_keep_llm"].sum(),
        subset_mean_delta_score=subset_mean_delta_score,
        pos_rate=(x["delta_avg"] > 0).mean(),
        neg_rate=(x["delta_avg"] < 0).mean(),
        mean_conf=x["confidence"].mean(),
        mean_sim=x["selected_sim"].mean(),
    )


def optimize(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load_val(Path(args.val_review))

    print("=" * 100)
    print("V80 OPTIMIZE")
    print("review:", args.val_review)
    print("shape:", df.shape)
    print("=" * 100)

    print("\n=== CURRENT SELECTOR GLOBAL ===")
    print(pd.Series({
        "base_rouge1": df["base_rouge1"].mean(),
        "base_rougeL": df["base_rougeL"].mean(),
        "base_rouge_avg": df["base_rouge_avg"].mean(),
        "selected_rouge1": df["selected_rouge1"].mean(),
        "selected_rougeL": df["selected_rougeL"].mean(),
        "selected_rouge_avg": df["selected_rouge_avg"].mean(),
        "delta_score_keep_llm": df["delta_score_keep_llm"].mean(),
    }).to_string())

    overall = df.groupby("subset").agg(
        rows=("ID", "count"),
        changes=("is_change", "sum"),
        base_rouge_avg=("base_rouge_avg", "mean"),
        selected_rouge_avg=("selected_rouge_avg", "mean"),
        oracle_rouge_avg=("oracle_rouge_avg", "mean") if "oracle_rouge_avg" in df.columns else ("selected_rouge_avg", "mean"),
        mean_delta_avg=("delta_avg", "mean"),
        sum_delta_avg=("delta_avg", "sum"),
        mean_delta_score=("delta_score_keep_llm", "mean"),
        sum_delta_score=("delta_score_keep_llm", "sum"),
    ).sort_values("sum_delta_score", ascending=False)
    print("\n=== OVERALL BY SUBSET ===")
    print(overall.to_string())
    overall.to_csv(out / "V80_overall_by_subset.csv", encoding="utf-8-sig")

    rows = []
    for subset in sorted(df["subset"].dropna().unique()):
        for conf in CONF_GRID:
            for sim in SIM_GRID:
                for lmin in LEN_MIN_GRID:
                    for lmax in LEN_MAX_GRID:
                        if lmin <= lmax:
                            rows.append(policy_eval(df, subset, conf, sim, lmin, lmax))
    sweep = pd.DataFrame(rows)
    sweep.to_csv(out / "V80_threshold_sweep_all.csv", index=False, encoding="utf-8-sig")

    cand = sweep[(sweep["n"] >= args.min_n) & (sweep["subset_mean_delta_score"] > 0)].copy()
    if args.min_pos_rate > 0:
        cand = cand[cand["pos_rate"] >= args.min_pos_rate].copy()

    best_total = cand.sort_values(
        ["subset", "subset_mean_delta_score", "sum_delta_score_selected"],
        ascending=[True, False, False]
    ).groupby("subset").head(1).reset_index(drop=True)

    best_precision = cand.sort_values(
        ["subset", "mean_delta_score_selected", "subset_mean_delta_score"],
        ascending=[True, False, False]
    ).groupby("subset").head(1).reset_index(drop=True)

    conservative = best_total[best_total["subset_mean_delta_score"] >= args.min_subset_delta_score].copy()

    policies = {
        "V80_policy_positive_total.csv": best_total,
        "V80_policy_conservative.csv": conservative,
        "V80_policy_precision.csv": best_precision,
    }

    for name, pol in policies.items():
        path = out / name
        pol.to_csv(path, index=False, encoding="utf-8-sig")
        print("\nSAVED", path)
        if len(pol):
            print(pol[[
                "subset", "min_conf", "min_sim", "len_ratio_min", "len_ratio_max",
                "n", "coverage", "subset_mean_delta_score",
                "sum_delta_score_selected", "mean_delta_avg_selected", "pos_rate"
            ]].to_string(index=False))
        else:
            print("(empty)")

    print("\n=== TOP THRESHOLDS BY SUBSET ===")
    top = sweep[sweep["n"] >= args.min_n].sort_values(
        ["subset", "subset_mean_delta_score"], ascending=[True, False]
    ).groupby("subset").head(10)
    print(top[[
        "subset", "min_conf", "min_sim", "len_ratio_min", "len_ratio_max",
        "n", "coverage", "subset_mean_delta_score",
        "sum_delta_score_selected", "mean_delta_avg_selected", "pos_rate"
    ]].to_string(index=False))


def build(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(args.base)
    guarded = pd.read_csv(args.guarded, low_memory=False)
    sample = pd.read_csv(args.sample)
    policy = pd.read_csv(args.policy, low_memory=False)

    guarded = num(guarded, ["confidence", "selected_sim", "old_len", "new_len"])
    policy = num(policy, ["min_conf", "min_sim", "len_ratio_min", "len_ratio_max"])

    guarded["selected_answer"] = guarded["selected_answer"].map(clean_text)
    guarded["old_len"] = guarded["old_len"].fillna(guarded.get("base_answer", "").astype(str).str.len()).replace(0, np.nan)
    guarded["new_len"] = guarded["new_len"].fillna(guarded["selected_answer"].str.len())
    guarded["len_ratio"] = (guarded["new_len"] / guarded["old_len"]).replace([np.inf, -np.inf], np.nan).fillna(1.0)

    frames = []
    for _, p in policy.iterrows():
        subset = str(p["subset"])
        lmin = float(p["len_ratio_min"]) if "len_ratio_min" in p and not pd.isna(p["len_ratio_min"]) else 0.2
        lmax = float(p["len_ratio_max"]) if "len_ratio_max" in p and not pd.isna(p["len_ratio_max"]) else 3.5
        x = guarded[
            guarded["subset"].astype(str).eq(subset) &
            (guarded["confidence"] >= float(p["min_conf"])) &
            (guarded["selected_sim"] >= float(p["min_sim"])) &
            (guarded["len_ratio"] >= lmin) &
            (guarded["len_ratio"] <= lmax)
        ].copy()
        if len(x):
            frames.append(x)

    selected = pd.concat(frames, ignore_index=True) if frames else guarded.iloc[:0].copy()
    selected = selected.drop_duplicates("ID", keep="first")
    selected = selected[selected["selected_answer"].str.len().between(args.min_answer_len, args.max_answer_len)].copy()

    subset_rank = {s: i for i, s in enumerate(policy["subset"].astype(str).tolist())}
    selected["subset_rank"] = selected["subset"].astype(str).map(lambda x: subset_rank.get(x, 999))
    selected["priority_score"] = (
        -0.2 * selected["subset_rank"]
        + 0.7 * selected["confidence"]
        + 0.5 * selected["selected_sim"]
        - 0.05 * (selected["len_ratio"] - 1).abs()
    )
    selected = selected.sort_values(["priority_score", "confidence", "selected_sim"], ascending=False)
    selected.to_csv(out / "V80_selected_candidates.csv", index=False, encoding="utf-8-sig")

    print("=" * 100)
    print("V80 BUILD")
    print("selected:", len(selected))
    print("by subset:", selected["subset"].value_counts().to_dict() if len(selected) else {})
    print("=" * 100)

    sample_ids = set(sample["ID"].astype(str))
    top_list = sorted(set([5, 10, 20, 50, 100, 200, 300, 500, len(selected)]))
    top_list = [n for n in top_list if 0 < n <= len(selected)]

    for n in top_list:
        keep = selected.head(n).copy()
        sub = base.copy()
        mapping = dict(zip(keep["ID"].astype(str), keep["selected_answer"].astype(str)))
        mask = sub["ID"].astype(str).isin(mapping)
        sub.loc[mask, "TargetRLF1"] = sub.loc[mask, "ID"].astype(str).map(mapping)
        sub.loc[mask, "TargetR1F1"] = sub.loc[mask, "ID"].astype(str).map(mapping)
        # TargetLLM stays unchanged.

        out_file = out / f"SUBMISSION_V80_TOP{n}_RLF1_R1_SYNC_KEEP_LLM_NO_BOM.csv"
        rev_file = out / f"V80_TOP{n}_review.csv"
        sub.to_csv(out_file, index=False, encoding="utf-8", lineterminator="\n")
        keep.to_csv(rev_file, index=False, encoding="utf-8-sig")

        chk = pd.read_csv(out_file)
        print(f"\nCHECK TOP{n}: {out_file}")
        print("changed:", int(mask.sum()), "shape:", chk.shape, "unique:", chk["ID"].nunique())
        print("nulls:", chk.isna().sum().to_dict(), "same IDs:", set(chk["ID"].astype(str)) == sample_ids)
        print("first bytes:", out_file.read_bytes()[:10])

    if len(selected):
        print("\n=== TOP 30 SELECTED ===")
        cols = ["ID", "subset", "choice", "confidence", "selected_sim", "len_ratio", "old_len", "new_len", "input", "neighbor_question"]
        cols = [c for c in cols if c in selected.columns]
        print(selected[cols].head(30).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["optimize", "build"], required=True)
    ap.add_argument("--val_review", default="work/v70_llm_candidate_selector/V70_val_eval_review.csv")
    ap.add_argument("--out_dir", default="work/v80_validation_policy")
    ap.add_argument("--min_n", type=int, default=10)
    ap.add_argument("--min_pos_rate", type=float, default=0.0)
    ap.add_argument("--min_subset_delta_score", type=float, default=0.0005)

    ap.add_argument("--base", default="work/v70_llm_candidate_selector/SUBMISSION_V72_COMBO_ENG5_AKA6_RLF1_R1_SYNC_KEEP_LLM_NO_BOM.csv")
    ap.add_argument("--guarded", default="work/v70_llm_candidate_selector/V70_changed_candidates_guarded.csv")
    ap.add_argument("--policy", default="work/v80_validation_policy/V80_policy_positive_total.csv")
    ap.add_argument("--sample", default="SampleSubmission.csv")
    ap.add_argument("--min_answer_len", type=int, default=80)
    ap.add_argument("--max_answer_len", type=int, default=1200)
    args = ap.parse_args()

    if args.mode == "optimize":
        optimize(args)
    else:
        build(args)


if __name__ == "__main__":
    main()
