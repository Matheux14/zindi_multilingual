# -*- coding: utf-8 -*-
r"""
13_v17_subset_tabular_reranker.py

V17 — Subset-specialized tabular meta-reranker.
DIAGNOSTIC ONLY. NO SUBMISSION CREATED.

Why:
- V16 supervised neural head improved Eng_Gha but degraded Aka_Gha/Amh_Eth.
- V17 trains one lightweight supervised ranker per subset using the real Val labels.
- It uses all engineered retrieval features instead of one global neural threshold.
- It calibrates thresholds per subset to avoid Eng_Gha domination.

Inputs:
  work/v10_canonical_graph/val_candidate_bank.csv
  work/v11_known_pool_graph/v11_known_pool_candidate_bank_features.csv
     or work/v13_cross_encoder_rerank/V13_ALL_RERANKED_PAIRS.csv

Outputs:
  work/v17_subset_tabular_reranker/V17_val_holdout_scored.csv
  work/v17_subset_tabular_reranker/V17_val_holdout_top1.csv
  work/v17_subset_tabular_reranker/V17_threshold_calibration_by_subset.csv
  work/v17_subset_tabular_reranker/V17_test_scored_candidates.csv
  work/v17_subset_tabular_reranker/V17_test_review.csv
  work/v17_subset_tabular_reranker/V17_summary.json

Run:
  python -u .\scripts\13_v17_subset_tabular_reranker.py
"""

from pathlib import Path
import argparse
import json
import math
import random
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_squared_error
from sklearn.base import clone
import joblib

warnings.filterwarnings("ignore")

WEAK_SUBSETS = ["Aka_Gha", "Amh_Eth", "Eng_Gha"]


def log(*args):
    print(*args, flush=True)


def norm(x):
    if pd.isna(x):
        return ""
    return " ".join(str(x).replace("\n", " ").replace("\r", " ").split()).strip()


def safe_len(x):
    return len(norm(x))


def detect_candidate_file(root):
    p1 = root / "work" / "v11_known_pool_graph" / "v11_known_pool_candidate_bank_features.csv"
    p2 = root / "work" / "v13_cross_encoder_rerank" / "V13_ALL_RERANKED_PAIRS.csv"
    if p1.exists():
        return p1
    if p2.exists():
        return p2
    raise FileNotFoundError("Missing V11 candidate bank features or V13 reranked pairs.")


BASE_FEATURES = [
    "consensus_score",
    "n_views",
    "char4_jaccard",
    "char3_jaccard",
    "word_jaccard",
    "word_containment",
    "seq_ratio",
    "anchor_cont",
    "anchor_n",
    "anchor_hit",
    "concept_n",
    "concept_recall_any",
    "topic_mismatch",
    "rrf",
    "mean_view_score",
    "max_view_score",
    "min_rank",
    "same_subset",
    "bridge",
    "bge_rerank_score",
    "pre_score",
    "candidate_answer_len",
    "candidate_question_len",
    "query_len",
    "answer_query_len_ratio",
    "source_is_train",
    "source_is_val",
    "source_is_v9",
]


def add_meta_features(df):
    x = df.copy()
    for c in ["query_input", "candidate_answer", "candidate_question"]:
        if c not in x.columns:
            x[c] = ""
        x[c] = x[c].map(norm)

    x["candidate_answer_len"] = x["candidate_answer"].map(safe_len)
    x["candidate_question_len"] = x["candidate_question"].map(safe_len)
    x["query_len"] = x["query_input"].map(safe_len)
    x["answer_query_len_ratio"] = x["candidate_answer_len"] / (x["query_len"].clip(lower=1))

    if "candidate_source" in x.columns:
        src = x["candidate_source"].astype(str)
    else:
        src = pd.Series([""] * len(x), index=x.index)

    x["source_is_train"] = src.eq("Train").astype(float)
    x["source_is_val"] = src.eq("Val").astype(float)
    x["source_is_v9"] = src.eq("V9").astype(float)

    if "same_subset" not in x.columns and "candidate_subset" in x.columns:
        x["same_subset"] = x["subset"].astype(str).eq(x["candidate_subset"].astype(str)).astype(float)
    if "bridge" not in x.columns and "candidate_subset" in x.columns:
        x["bridge"] = (~x["subset"].astype(str).eq(x["candidate_subset"].astype(str))).astype(float)

    for c in BASE_FEATURES:
        if c not in x.columns:
            x[c] = 0.0

    for c in BASE_FEATURES:
        x[c] = pd.to_numeric(x[c], errors="coerce").replace([np.inf, -np.inf], np.nan)

    return x


def feature_columns(df):
    cols = [c for c in BASE_FEATURES if c in df.columns]
    # Remove constants safely later.
    usable = []
    for c in cols:
        vals = pd.to_numeric(df[c], errors="coerce")
        if vals.notna().sum() == 0:
            continue
        if vals.fillna(vals.median()).nunique() <= 1:
            continue
        usable.append(c)
    return usable


def prepare_X(df, cols, fill_values=None):
    X = df[cols].copy()
    for c in cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if fill_values is None:
        fill_values = X.median(numeric_only=True).to_dict()
    X = X.fillna(fill_values)
    return X.astype(np.float32), fill_values


def load_val_bank(root):
    p = root / "work" / "v10_canonical_graph" / "val_candidate_bank.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}")
    df = pd.read_csv(p)
    required = {"query_id", "subset", "query_input", "candidate_answer", "rouge1", "rougeL", "rouge_avg"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"val_candidate_bank missing columns: {missing}")

    df = df[df["subset"].astype(str).isin(WEAK_SUBSETS)].copy()
    df = add_meta_features(df)
    df = df[df["candidate_answer_len"].between(20, 2200)].copy()

    # Reduce excessive duplicates while preserving strong and hard candidates.
    sort_cols = ["query_id", "rouge_avg"]
    asc = [True, False]
    if "consensus_score" in df.columns:
        sort_cols.append("consensus_score"); asc.append(False)
    df = (
        df.sort_values(sort_cols, ascending=asc)
        .groupby("query_id", group_keys=False)
        .head(30)
        .reset_index(drop=True)
    )
    return df


def query_split(df, valid_frac=0.20, seed=42):
    rng = np.random.default_rng(seed)
    train_ids, valid_ids = [], []
    qq = df[["query_id", "subset"]].drop_duplicates()
    for subset, g in qq.groupby("subset"):
        ids = g["query_id"].astype(str).tolist()
        rng.shuffle(ids)
        n_valid = max(1, int(round(len(ids) * valid_frac)))
        valid_ids += ids[:n_valid]
        train_ids += ids[n_valid:]
    return set(train_ids), set(valid_ids)


def subset_weighted_sample(train_df, max_pairs_per_subset=0, seed=42):
    pieces = []
    rng = np.random.default_rng(seed)
    for subset, s in train_df.groupby("subset"):
        rows = []
        for _, g in s.groupby("query_id"):
            g = g.copy()
            g = g.sort_values(["rouge_avg", "consensus_score"], ascending=[False, False])
            # Positives: best labels.
            pos = g[g["rouge_avg"] >= max(0.22, g["rouge_avg"].quantile(0.80))].head(5)
            # Hard negatives: high consensus but low label.
            low_thr = g["rouge_avg"].quantile(0.35)
            hard = g[g["rouge_avg"] <= low_thr].sort_values("consensus_score", ascending=False).head(10)
            # Mid candidates.
            mid = g.iloc[5:14]
            rows.append(pd.concat([pos, hard, mid], ignore_index=True))
        ss = pd.concat(rows, ignore_index=True).drop_duplicates(["query_id", "candidate_answer"])
        if max_pairs_per_subset and len(ss) > max_pairs_per_subset:
            ss = ss.sample(max_pairs_per_subset, random_state=seed)
        pieces.append(ss)
    return pd.concat(pieces, ignore_index=True)


def build_models(seed=42):
    # Two complementary models; averaged prediction tends to be more stable.
    hgb = HistGradientBoostingRegressor(
        max_iter=450,
        learning_rate=0.035,
        max_leaf_nodes=31,
        min_samples_leaf=18,
        l2_regularization=0.05,
        random_state=seed,
        loss="squared_error",
    )
    et = ExtraTreesRegressor(
        n_estimators=350,
        max_depth=14,
        min_samples_leaf=3,
        max_features=0.85,
        random_state=seed,
        n_jobs=-1,
    )
    return {"hgb": hgb, "et": et}


def fit_subset_models(train_df, args):
    models = {}
    metadata = {}
    for subset in WEAK_SUBSETS:
        s = train_df[train_df["subset"].astype(str).eq(subset)].copy()
        if len(s) < 200:
            log(f"[warn] subset {subset} has few rows: {len(s)}")
        cols = feature_columns(s)
        X, fills = prepare_X(s, cols)
        y_avg = s["rouge_avg"].astype(float).clip(0, 1).values
        y_r1 = s["rouge1"].astype(float).clip(0, 1).values
        y_rl = s["rougeL"].astype(float).clip(0, 1).values

        subset_models = {}
        for target_name, y in [("avg", y_avg), ("r1", y_r1), ("rl", y_rl)]:
            subset_models[target_name] = {}
            for name, model in build_models(args.seed).items():
                m = clone(model)
                log(f"[fit] subset={subset} target={target_name} model={name} rows={len(X)} features={len(cols)}")
                m.fit(X, y)
                subset_models[target_name][name] = m

        models[subset] = subset_models
        metadata[subset] = {"features": cols, "fills": fills}
    return models, metadata


def predict_subset(models, metadata, df):
    out = df.copy()
    out["v17_pred_avg"] = np.nan
    out["v17_pred_r1"] = np.nan
    out["v17_pred_rl"] = np.nan

    for subset in WEAK_SUBSETS:
        mask = out["subset"].astype(str).eq(subset)
        if mask.sum() == 0 or subset not in models:
            continue
        cols = metadata[subset]["features"]
        fills = metadata[subset]["fills"]
        X, _ = prepare_X(out.loc[mask], cols, fills)

        for target_name, out_col in [("avg", "v17_pred_avg"), ("r1", "v17_pred_r1"), ("rl", "v17_pred_rl")]:
            preds = []
            for name, model in models[subset][target_name].items():
                preds.append(model.predict(X))
            out.loc[mask, out_col] = np.mean(preds, axis=0).clip(0, 1)

    # final ranker favors avg, with a slight reward for both Rouge heads.
    out["v17_score"] = 0.70 * out["v17_pred_avg"] + 0.15 * out["v17_pred_r1"] + 0.15 * out["v17_pred_rl"]
    return out


def eval_top1(df, score_col):
    top = (
        df.sort_values(["query_id", score_col], ascending=[True, False])
        .groupby("query_id", group_keys=False)
        .head(1)
        .reset_index(drop=True)
    )
    result = {
        "n_queries": int(top["query_id"].nunique()),
        "rouge1": float(top["rouge1"].mean()),
        "rougeL": float(top["rougeL"].mean()),
        "rouge_avg": float(top["rouge_avg"].mean()),
        "macro_subset_avg": float(top.groupby("subset")["rouge_avg"].mean().mean()),
        "by_subset": {},
    }
    for subset, g in top.groupby("subset"):
        result["by_subset"][subset] = {
            "n": int(len(g)),
            "rouge1": float(g["rouge1"].mean()),
            "rougeL": float(g["rougeL"].mean()),
            "rouge_avg": float(g["rouge_avg"].mean()),
        }
    return result, top


def threshold_by_subset(valid_scored, consensus_eval):
    top = (
        valid_scored.sort_values(["query_id", "v17_score"], ascending=[True, False])
        .groupby("query_id", group_keys=False)
        .head(1)
        .reset_index(drop=True)
    )
    rows = []
    chosen = {}
    for subset, g in top.groupby("subset"):
        base = consensus_eval["by_subset"].get(subset, {}).get("rouge_avg", 0.0)
        qs = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95]
        thresholds = sorted(set(float(g["v17_score"].quantile(q)) for q in qs), reverse=True)
        min_n = 20 if subset != "Amh_Eth" else 8
        subset_rows = []
        for thr in thresholds:
            s = g[g["v17_score"] >= thr]
            if len(s) == 0:
                continue
            row = {
                "subset": subset,
                "threshold": thr,
                "n": int(len(s)),
                "coverage": float(len(s) / max(len(g), 1)),
                "rouge1": float(s["rouge1"].mean()),
                "rougeL": float(s["rougeL"].mean()),
                "rouge_avg": float(s["rouge_avg"].mean()),
                "baseline_subset_rouge_avg": float(base),
                "delta_vs_subset_baseline": float(s["rouge_avg"].mean() - base),
            }
            rows.append(row)
            subset_rows.append(row)
        subcal = pd.DataFrame(subset_rows)
        eligible = subcal[(subcal["n"] >= min_n) & (subcal["delta_vs_subset_baseline"] >= 0.03)].copy()
        if len(eligible) == 0:
            eligible = subcal[subcal["n"] >= max(5, min_n // 2)].copy()
        if len(eligible) == 0:
            eligible = subcal.copy()
        if len(eligible):
            best = eligible.sort_values(["delta_vs_subset_baseline", "rouge_avg", "n"], ascending=[False, False, False]).iloc[0]
            chosen[subset] = float(best["threshold"])
        else:
            chosen[subset] = 1.1
    return pd.DataFrame(rows).sort_values(["subset", "rouge_avg"], ascending=[True, False]), chosen, top


def load_test_candidates(root):
    p = detect_candidate_file(root)
    df = pd.read_csv(p)
    df = df[df["subset"].astype(str).isin(WEAK_SUBSETS)].copy()

    if "candidate_subset" in df.columns:
        df = df[df["subset"].astype(str).eq(df["candidate_subset"].astype(str))].copy()
    if "topic_mismatch" in df.columns:
        df = df[df["topic_mismatch"].fillna(0).astype(int).eq(0)]
    if "n_views" in df.columns:
        df = df[df["n_views"].fillna(0).astype(float) >= 3]
    if "char4_jaccard" in df.columns:
        df = df[df["char4_jaccard"].fillna(0).astype(float) >= 0.20]
    if "seq_ratio" in df.columns:
        df = df[df["seq_ratio"].fillna(0).astype(float) >= 0.42]
    if "anchor_cont" in df.columns:
        df = df[df["anchor_cont"].fillna(0).astype(float) >= 0.20]
    if {"concept_n", "concept_recall_any"}.issubset(df.columns):
        df = df[
            (df["concept_n"].fillna(0).astype(float).eq(0)) |
            (df["concept_recall_any"].fillna(0).astype(float) >= 0.50)
        ].copy()

    df = add_meta_features(df)
    df = df[df["candidate_answer_len"].between(20, 2200)].copy()

    # Limit per query for speed and avoid poor tail candidates.
    sort_cols = []
    asc = []
    for c in ["consensus_score", "bge_rerank_score", "seq_ratio", "char4_jaccard"]:
        if c in df.columns:
            sort_cols.append(c); asc.append(False)
    if not sort_cols:
        df["fallback_score"] = 0.0
        sort_cols = ["fallback_score"]; asc = [False]

    df = (
        df.sort_values(["query_id"] + sort_cols, ascending=[True] + asc)
        .groupby("query_id", group_keys=False)
        .head(40)
        .reset_index(drop=True)
    )
    return df, str(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="work/v17_subset_tabular_reranker")
    ap.add_argument("--valid_frac", type=float, default=0.20)
    ap.add_argument("--max_pairs_per_subset", type=int, default=0, help="0 = use all selected training pairs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    root = Path(".")
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    log("=" * 100)
    log("V17 — Subset-specialized tabular meta-reranker — DIAGNOSTIC ONLY")
    log("NO SUBMISSION CREATED")
    log("ROOT:", root.resolve())
    log("OUT :", out_dir.resolve())
    log("CONFIG:", json.dumps(vars(args), indent=2, ensure_ascii=False))
    log("=" * 100)

    val = load_val_bank(root)
    log("val bank:", val.shape, val["subset"].value_counts().to_dict())

    train_ids, valid_ids = query_split(val, valid_frac=args.valid_frac, seed=args.seed)
    train_raw = val[val["query_id"].astype(str).isin(train_ids)].copy()
    valid = val[val["query_id"].astype(str).isin(valid_ids)].copy().reset_index(drop=True)

    train = subset_weighted_sample(train_raw, max_pairs_per_subset=args.max_pairs_per_subset, seed=args.seed)
    log("train raw:", train_raw.shape, train_raw["subset"].value_counts().to_dict())
    log("train selected:", train.shape, train["subset"].value_counts().to_dict())
    log("valid:", valid.shape, valid["subset"].value_counts().to_dict(), "queries:", valid["query_id"].nunique())

    models, metadata = fit_subset_models(train, args)

    # Save models and metadata.
    joblib.dump({"models": models, "metadata": metadata}, model_dir / "v17_models.joblib")

    valid_scored = predict_subset(models, metadata, valid)
    valid_scored_path = out_dir / "V17_val_holdout_scored.csv"
    valid_scored.to_csv(valid_scored_path, index=False, encoding="utf-8-sig")

    consensus_eval, consensus_top = eval_top1(valid_scored, "consensus_score")
    v17_eval, v17_top = eval_top1(valid_scored, "v17_score")
    oracle = valid_scored.groupby("query_id")["rouge_avg"].max().mean()
    macro_oracle = (
        valid_scored.sort_values(["query_id", "rouge_avg"], ascending=[True, False])
        .groupby("query_id").head(1)
        .groupby("subset")["rouge_avg"].mean().mean()
    )

    v17_top_path = out_dir / "V17_val_holdout_top1.csv"
    v17_top.to_csv(v17_top_path, index=False, encoding="utf-8-sig")

    cal, chosen_thresholds, valid_top_for_threshold = threshold_by_subset(valid_scored, consensus_eval)
    cal_path = out_dir / "V17_threshold_calibration_by_subset.csv"
    cal.to_csv(cal_path, index=False, encoding="utf-8-sig")

    log("\n=== V17 VALID HOLDOUT METRICS ===")
    log("Consensus top1:", json.dumps(consensus_eval, indent=2, ensure_ascii=False))
    log("V17 top1     :", json.dumps(v17_eval, indent=2, ensure_ascii=False))
    log("Oracle avg   :", float(oracle))
    log("Oracle macro :", float(macro_oracle))
    log("Chosen thresholds:", json.dumps(chosen_thresholds, indent=2, ensure_ascii=False))

    log("\n=== V17 THRESHOLD CALIBRATION BY SUBSET TOP 30 ===")
    log(cal.head(30).to_string(index=False))

    # Test review only.
    test, test_source = load_test_candidates(root)
    log("\nScoring test candidates...")
    log("test source:", test_source)
    log("test candidates:", test.shape, "queries:", test["query_id"].nunique(), "by subset:", test["subset"].value_counts().to_dict())

    test_scored = predict_subset(models, metadata, test)
    test_scored_path = out_dir / "V17_test_scored_candidates.csv"
    test_scored.to_csv(test_scored_path, index=False, encoding="utf-8-sig")

    test_best = (
        test_scored.sort_values(["query_id", "v17_score"], ascending=[True, False])
        .groupby("query_id", group_keys=False)
        .head(1)
        .reset_index(drop=True)
    )
    test_best["v17_threshold"] = test_best["subset"].map(chosen_thresholds).fillna(1.1)
    test_best["v17_review_tier"] = np.where(
        test_best["v17_score"] >= test_best["v17_threshold"],
        "V17_HIGH_CONF_REVIEW",
        "V17_MANUAL_REVIEW",
    )

    # V9 overlap if available.
    v9_rep = root / "work" / "v9_candidate_weak" / "FINAL_REVIEWED_v9_manual_clean_replaced_rows.csv"
    if v9_rep.exists():
        rep = pd.read_csv(v9_rep)
        v9_ids = set(rep["ID"].astype(str))
    else:
        v9_ids = set()
    test_best["v9_status"] = test_best["query_id"].astype(str).apply(lambda x: "ALREADY_IN_V9" if x in v9_ids else "NEW_V17")

    test_review = test_best.sort_values(["v17_review_tier", "v17_score"], ascending=[True, False]).reset_index(drop=True)

    review_cols = [
        "v17_review_tier", "v9_status",
        "query_id", "subset", "candidate_source", "candidate_subset",
        "v17_score", "v17_pred_avg", "v17_pred_r1", "v17_pred_rl", "v17_threshold",
        "consensus_score", "bge_rerank_score",
        "n_views", "char4_jaccard", "seq_ratio", "anchor_cont",
        "concept_n", "concept_recall_any", "topic_mismatch",
        "q_concepts", "candidate_concepts_any", "mismatch_reasons",
        "query_input", "candidate_question", "candidate_answer",
    ]
    review_cols = [c for c in review_cols if c in test_review.columns]
    test_review_path = out_dir / "V17_test_review.csv"
    test_review[review_cols].to_csv(test_review_path, index=False, encoding="utf-8-sig")

    summary = {
        "train_selected_rows": int(len(train)),
        "valid_rows": int(len(valid)),
        "valid_queries": int(valid["query_id"].nunique()),
        "consensus_top1": consensus_eval,
        "v17_top1": v17_eval,
        "oracle_avg": float(oracle),
        "oracle_macro_subset_avg": float(macro_oracle),
        "chosen_thresholds": chosen_thresholds,
        "test_source": test_source,
        "test_candidates": int(len(test_scored)),
        "test_queries": int(test_scored["query_id"].nunique()),
        "test_review_counts": test_review["v17_review_tier"].value_counts().to_dict(),
        "test_high_conf_by_subset": test_review[test_review["v17_review_tier"].eq("V17_HIGH_CONF_REVIEW")]["subset"].value_counts().to_dict(),
        "test_high_conf_v9_status": test_review[test_review["v17_review_tier"].eq("V17_HIGH_CONF_REVIEW")]["v9_status"].value_counts().to_dict(),
        "outputs": {
            "valid_scored": str(valid_scored_path),
            "valid_top1": str(v17_top_path),
            "threshold_calibration": str(cal_path),
            "test_scored": str(test_scored_path),
            "test_review": str(test_review_path),
            "models": str(model_dir / "v17_models.joblib"),
        },
        "note": "No submission created. V17 diagnostic/review only.",
    }

    with open(out_dir / "V17_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    log("\n=== V17 SUMMARY ===")
    log(json.dumps(summary, indent=2, ensure_ascii=False))

    log("\n=== V17 TEST REVIEW PREVIEW TOP 100 ===")
    log(test_review[review_cols].head(100).to_string(index=False))


if __name__ == "__main__":
    main()
