# -*- coding: utf-8 -*-
r"""
16_v20_rlf1_only_selector.py

V20 — TargetRLF1-only high-volume selector.
INTERNAL DATA ONLY. DIAGNOSTIC + HOLD FILES. NO automatic submission decision.

Goal:
- Stop micro-corrections.
- Optimize only TargetRLF1 / RougeL.
- Keep TargetR1F1 and TargetLLM exactly equal to V9.
- Build conservative / medium / aggressive RLF-only candidate files.

Inputs expected:
  work/v10_canonical_graph/val_candidate_bank.csv
  work/v9_candidate_weak/FINAL_REVIEWED_v9_manual_clean_rouge_only_NO_BOM.csv
  work/v11_known_pool_graph/v11_known_pool_candidate_bank_features.csv
    OR work/v13_cross_encoder_rerank/V13_ALL_RERANKED_PAIRS.csv

Outputs:
  work/v20_rlf1_selector/
    V20_oracle_report.csv
    V20_val_holdout_scored.csv
    V20_val_holdout_top1_comparison.csv
    V20_threshold_calibration_by_subset.csv
    V20_thresholds.json
    V20_test_scored_candidates.csv
    V20_test_selected_<policy>_review.csv
    HOLD_DO_NOT_SUBMIT_V20_RLF1_ONLY_<POLICY>_NO_BOM.csv
    V20_summary.json

Run:
  python -u .\scripts\16_v20_rlf1_only_selector.py

Quick debug:
  python -u .\scripts\16_v20_rlf1_only_selector.py --max_pairs_per_subset 5000
"""

from pathlib import Path
import argparse
import json
import math
import random
import re
import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.base import clone
from sklearn.metrics import mean_squared_error
import joblib

warnings.filterwarnings("ignore")

WEAK_SUBSETS = ["Aka_Gha", "Amh_Eth", "Eng_Gha"]


def log(*args):
    print(*args, flush=True)


def norm(x):
    if pd.isna(x):
        return ""
    return " ".join(str(x).replace("\n", " ").replace("\r", " ").split()).strip()


def toks(x):
    return re.findall(r"[\wÀ-ÿƐɛƆɔŊŋƝɲĀ-ž]+", norm(x).lower(), flags=re.UNICODE)


def ngrams_chars(x, n=4):
    s = re.sub(r"\s+", " ", norm(x).lower())
    if len(s) < n:
        return set([s]) if s else set()
    return {s[i:i+n] for i in range(len(s)-n+1)}


def jaccard(a, b):
    if not a and not b:
        return 0.0
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def containment(a, b):
    # containment of a in b
    if not a:
        return 0.0
    return len(a & b) / max(1, len(a))


def add_basic_features(df):
    x = df.copy()

    for c in ["query_input", "candidate_question", "candidate_answer"]:
        if c not in x.columns:
            x[c] = ""
        x[c] = x[c].map(norm)

    x["query_len"] = x["query_input"].str.len()
    x["candidate_question_len"] = x["candidate_question"].str.len()
    x["candidate_answer_len"] = x["candidate_answer"].str.len()
    x["answer_query_len_ratio"] = x["candidate_answer_len"] / x["query_len"].clip(lower=1)
    x["question_query_len_ratio"] = x["candidate_question_len"] / x["query_len"].clip(lower=1)

    # Fill absent source flags
    if "candidate_source" not in x.columns:
        x["candidate_source"] = ""

    src = x["candidate_source"].astype(str)
    x["source_is_train"] = src.eq("Train").astype(float)
    x["source_is_val"] = src.eq("Val").astype(float)
    x["source_is_v9"] = src.eq("V9").astype(float)

    if "candidate_subset" in x.columns:
        x["same_subset"] = x["subset"].astype(str).eq(x["candidate_subset"].astype(str)).astype(float)
        x["bridge"] = 1.0 - x["same_subset"]
    else:
        x["same_subset"] = 1.0
        x["bridge"] = 0.0

    # Compute missing question-question lexical features if needed.
    need_word = ("word_jaccard" not in x.columns) or ("word_containment" not in x.columns)
    need_c3 = "char3_jaccard" not in x.columns
    need_c4 = "char4_jaccard" not in x.columns
    if need_word or need_c3 or need_c4:
        q_toks = x["query_input"].map(lambda s: set(toks(s)))
        cq_toks = x["candidate_question"].map(lambda s: set(toks(s)))
        if "word_jaccard" not in x.columns:
            x["word_jaccard"] = [jaccard(a, b) for a, b in zip(q_toks, cq_toks)]
        if "word_containment" not in x.columns:
            x["word_containment"] = [max(containment(a, b), containment(b, a)) for a, b in zip(q_toks, cq_toks)]
        if "char3_jaccard" not in x.columns:
            q3 = x["query_input"].map(lambda s: ngrams_chars(s, 3))
            c3 = x["candidate_question"].map(lambda s: ngrams_chars(s, 3))
            x["char3_jaccard"] = [jaccard(a, b) for a, b in zip(q3, c3)]
        if "char4_jaccard" not in x.columns:
            q4 = x["query_input"].map(lambda s: ngrams_chars(s, 4))
            c4 = x["candidate_question"].map(lambda s: ngrams_chars(s, 4))
            x["char4_jaccard"] = [jaccard(a, b) for a, b in zip(q4, c4)]

    # Question-answer lexical features specifically useful for RLF answer fit.
    if "qa_word_jaccard" not in x.columns:
        q_toks2 = x["query_input"].map(lambda s: set(toks(s)))
        a_toks2 = x["candidate_answer"].map(lambda s: set(toks(s)))
        x["qa_word_jaccard"] = [jaccard(a, b) for a, b in zip(q_toks2, a_toks2)]
        x["qa_word_containment"] = [containment(a, b) for a, b in zip(q_toks2, a_toks2)]
    if "qa_char4_jaccard" not in x.columns:
        q4b = x["query_input"].map(lambda s: ngrams_chars(s, 4))
        a4b = x["candidate_answer"].map(lambda s: ngrams_chars(s, 4))
        x["qa_char4_jaccard"] = [jaccard(a, b) for a, b in zip(q4b, a4b)]

    # Make missing numeric features exist.
    for c in [
        "consensus_score", "n_views", "seq_ratio", "anchor_cont", "anchor_n", "anchor_hit",
        "concept_n", "concept_recall_any", "topic_mismatch", "rrf", "mean_view_score",
        "max_view_score", "min_rank", "bge_rerank_score", "pre_score",
        "rouge1", "rougeL", "rouge_avg"
    ]:
        if c not in x.columns:
            x[c] = 0.0

    return x


FEATURES = [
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
    "question_query_len_ratio",
    "qa_word_jaccard",
    "qa_word_containment",
    "qa_char4_jaccard",
    "source_is_train",
    "source_is_val",
    "source_is_v9",
]


def usable_features(df):
    cols = []
    for c in FEATURES:
        if c not in df.columns:
            continue
        v = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if v.notna().sum() == 0:
            continue
        if v.fillna(v.median()).nunique() <= 1:
            continue
        cols.append(c)
    return cols


def prepare_X(df, cols, fills=None):
    X = df[cols].copy()
    for c in cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if fills is None:
        fills = X.median(numeric_only=True).to_dict()
    X = X.fillna(fills).astype(np.float32)
    return X, fills


def detect_test_candidate_file(root):
    p1 = root / "work" / "v11_known_pool_graph" / "v11_known_pool_candidate_bank_features.csv"
    p2 = root / "work" / "v13_cross_encoder_rerank" / "V13_ALL_RERANKED_PAIRS.csv"
    if p1.exists():
        return p1
    if p2.exists():
        return p2
    raise FileNotFoundError("Missing V11 candidate bank features or V13 reranked pairs.")


def load_val_bank(root, max_per_query=35):
    p = root / "work" / "v10_canonical_graph" / "val_candidate_bank.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}")
    df = pd.read_csv(p)
    req = {"query_id", "subset", "query_input", "candidate_answer", "rouge1", "rougeL", "rouge_avg"}
    missing = sorted(req - set(df.columns))
    if missing:
        raise ValueError(f"val_candidate_bank missing columns: {missing}")

    df = df[df["subset"].astype(str).isin(WEAK_SUBSETS)].copy()
    df = add_basic_features(df)
    df = df[df["candidate_answer_len"].between(20, 2400)].copy()

    # Keep candidate diversity but avoid huge tails.
    sort_cols = ["query_id", "rougeL"]
    asc = [True, False]
    if "consensus_score" in df.columns:
        sort_cols.append("consensus_score")
        asc.append(False)

    df = (
        df.sort_values(sort_cols, ascending=asc)
        .groupby("query_id", group_keys=False)
        .head(max_per_query)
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
        valid_ids.extend(ids[:n_valid])
        train_ids.extend(ids[n_valid:])
    return set(train_ids), set(valid_ids)


def selected_training_pairs(df, train_ids, max_pairs_per_subset=0, seed=42):
    tr = df[df["query_id"].astype(str).isin(train_ids)].copy()
    pieces = []
    for subset, s in tr.groupby("subset"):
        rows = []
        for _, g in s.groupby("query_id"):
            g = g.sort_values(["rougeL", "consensus_score"], ascending=[False, False])
            # positives = top RougeL; hard negatives = high consensus but low RougeL
            pos = g[g["rougeL"] >= max(0.20, g["rougeL"].quantile(0.80))].head(5)
            low_thr = g["rougeL"].quantile(0.35)
            hard = g[g["rougeL"] <= low_thr].sort_values("consensus_score", ascending=False).head(10)
            mid = g.iloc[5:16]
            rows.append(pd.concat([pos, hard, mid], ignore_index=True))
        ss = pd.concat(rows, ignore_index=True).drop_duplicates(["query_id", "candidate_answer"])
        if max_pairs_per_subset and len(ss) > max_pairs_per_subset:
            ss = ss.sample(max_pairs_per_subset, random_state=seed)
        pieces.append(ss)
    out = pd.concat(pieces, ignore_index=True)
    # weights for RougeL: positives matter, hard negatives matter too
    out["sample_weight"] = 1.0 + 4.0 * out["rougeL"].astype(float).clip(0, 1)
    return out


def build_models(seed=42):
    # Conservative, stable regressors. No GPU needed.
    hgb = HistGradientBoostingRegressor(
        max_iter=550,
        learning_rate=0.030,
        max_leaf_nodes=31,
        min_samples_leaf=18,
        l2_regularization=0.04,
        random_state=seed,
        loss="squared_error",
    )
    et = ExtraTreesRegressor(
        n_estimators=450,
        max_depth=16,
        min_samples_leaf=3,
        max_features=0.85,
        random_state=seed,
        n_jobs=-1,
    )
    return {"hgb": hgb, "et": et}


def fit_models(train_df, seed=42):
    models = {}
    meta = {}
    for subset in WEAK_SUBSETS:
        s = train_df[train_df["subset"].astype(str).eq(subset)].copy()
        if len(s) == 0:
            continue
        cols = usable_features(s)
        X, fills = prepare_X(s, cols)
        y = s["rougeL"].astype(float).clip(0, 1).values
        w = s["sample_weight"].astype(float).values if "sample_weight" in s.columns else None

        subset_models = {}
        for name, model in build_models(seed).items():
            log(f"[fit] subset={subset} model={name} rows={len(X)} features={len(cols)}")
            m = clone(model)
            try:
                m.fit(X, y, sample_weight=w)
            except TypeError:
                m.fit(X, y)
            subset_models[name] = m

        models[subset] = subset_models
        meta[subset] = {"features": cols, "fills": fills}
    return models, meta


def predict(models, meta, df):
    out = df.copy()
    out["v20_pred_rl"] = np.nan
    out["v20_pred_rl_std"] = np.nan
    for subset in WEAK_SUBSETS:
        mask = out["subset"].astype(str).eq(subset)
        if mask.sum() == 0 or subset not in models:
            continue
        cols = meta[subset]["features"]
        fills = meta[subset]["fills"]
        X, _ = prepare_X(out.loc[mask], cols, fills)
        preds = []
        for name, m in models[subset].items():
            preds.append(m.predict(X))
        arr = np.vstack(preds)
        out.loc[mask, "v20_pred_rl"] = arr.mean(axis=0).clip(0, 1)
        out.loc[mask, "v20_pred_rl_std"] = arr.std(axis=0)
    return out


def top1(df, score_col):
    return (
        df.sort_values(["query_id", score_col], ascending=[True, False])
        .groupby("query_id", group_keys=False)
        .head(1)
        .reset_index(drop=True)
    )


def summarize_top(top, metric_col="rougeL"):
    res = {
        "n_queries": int(top["query_id"].nunique()),
        "rougeL": float(top["rougeL"].mean()),
        "rouge1": float(top["rouge1"].mean()) if "rouge1" in top.columns else np.nan,
        "rouge_avg": float(top["rouge_avg"].mean()) if "rouge_avg" in top.columns else np.nan,
        "macro_subset_rougeL": float(top.groupby("subset")["rougeL"].mean().mean()),
        "by_subset": {},
    }
    for subset, g in top.groupby("subset"):
        res["by_subset"][subset] = {
            "n": int(len(g)),
            "rougeL": float(g["rougeL"].mean()),
            "rouge1": float(g["rouge1"].mean()) if "rouge1" in g.columns else np.nan,
            "rouge_avg": float(g["rouge_avg"].mean()) if "rouge_avg" in g.columns else np.nan,
        }
    return res


def oracle_report(df):
    rows = []
    for subset, s in df.groupby("subset"):
        cons = top1(s, "consensus_score")
        oracle_rl = top1(s, "rougeL")
        oracle_r1 = top1(s, "rouge1") if "rouge1" in s.columns else oracle_rl
        oracle_avg = top1(s, "rouge_avg") if "rouge_avg" in s.columns else oracle_rl
        rows.append({
            "subset": subset,
            "queries": int(s["query_id"].nunique()),
            "consensus_rougeL": float(cons["rougeL"].mean()),
            "oracle_rougeL": float(oracle_rl["rougeL"].mean()),
            "gap_rougeL": float(oracle_rl["rougeL"].mean() - cons["rougeL"].mean()),
            "consensus_rouge1": float(cons["rouge1"].mean()) if "rouge1" in cons.columns else np.nan,
            "oracle_rouge1": float(oracle_r1["rouge1"].mean()) if "rouge1" in oracle_r1.columns else np.nan,
            "gap_rouge1": float(oracle_r1["rouge1"].mean() - cons["rouge1"].mean()) if "rouge1" in cons.columns else np.nan,
            "consensus_rouge_avg": float(cons["rouge_avg"].mean()) if "rouge_avg" in cons.columns else np.nan,
            "oracle_rouge_avg": float(oracle_avg["rouge_avg"].mean()) if "rouge_avg" in oracle_avg.columns else np.nan,
            "gap_rouge_avg": float(oracle_avg["rouge_avg"].mean() - cons["rouge_avg"].mean()) if "rouge_avg" in cons.columns else np.nan,
        })
    # global
    cons = top1(df, "consensus_score")
    oracle_rl = top1(df, "rougeL")
    oracle_r1 = top1(df, "rouge1") if "rouge1" in df.columns else oracle_rl
    oracle_avg = top1(df, "rouge_avg") if "rouge_avg" in df.columns else oracle_rl
    rows.append({
        "subset": "__GLOBAL__",
        "queries": int(df["query_id"].nunique()),
        "consensus_rougeL": float(cons["rougeL"].mean()),
        "oracle_rougeL": float(oracle_rl["rougeL"].mean()),
        "gap_rougeL": float(oracle_rl["rougeL"].mean() - cons["rougeL"].mean()),
        "consensus_rouge1": float(cons["rouge1"].mean()) if "rouge1" in cons.columns else np.nan,
        "oracle_rouge1": float(oracle_r1["rouge1"].mean()) if "rouge1" in oracle_r1.columns else np.nan,
        "gap_rouge1": float(oracle_r1["rouge1"].mean() - cons["rouge1"].mean()) if "rouge1" in cons.columns else np.nan,
        "consensus_rouge_avg": float(cons["rouge_avg"].mean()) if "rouge_avg" in cons.columns else np.nan,
        "oracle_rouge_avg": float(oracle_avg["rouge_avg"].mean()) if "rouge_avg" in oracle_avg.columns else np.nan,
        "gap_rouge_avg": float(oracle_avg["rouge_avg"].mean() - cons["rouge_avg"].mean()) if "rouge_avg" in cons.columns else np.nan,
    })
    return pd.DataFrame(rows)


def threshold_calibration(valid_scored, consensus_top):
    pred_top = top1(valid_scored, "v20_pred_rl")
    base_by_subset = consensus_top.groupby("subset")["rougeL"].mean().to_dict()

    rows = []
    thresholds_by_policy = {"conservative": {}, "medium": {}, "aggressive": {}}

    for subset, g in pred_top.groupby("subset"):
        base = base_by_subset.get(subset, np.nan)
        qs = [0.98, 0.95, 0.92, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.40, 0.30]
        thrs = sorted(set(float(g["v20_pred_rl"].quantile(q)) for q in qs), reverse=True)
        min_n = 10 if subset != "Amh_Eth" else 5

        subset_rows = []
        for thr in thrs:
            s = g[g["v20_pred_rl"] >= thr].copy()
            if len(s) == 0:
                continue
            row = {
                "subset": subset,
                "threshold": thr,
                "n": int(len(s)),
                "coverage": float(len(s) / max(len(g), 1)),
                "rougeL": float(s["rougeL"].mean()),
                "rouge1": float(s["rouge1"].mean()) if "rouge1" in s.columns else np.nan,
                "rouge_avg": float(s["rouge_avg"].mean()) if "rouge_avg" in s.columns else np.nan,
                "baseline_subset_rougeL": float(base),
                "delta_vs_subset_baseline_rougeL": float(s["rougeL"].mean() - base),
            }
            rows.append(row)
            subset_rows.append(row)

        subcal = pd.DataFrame(subset_rows)

        # Conservative: high quality, lower volume.
        cons = subcal[
            (subcal["n"] >= min_n) &
            (subcal["delta_vs_subset_baseline_rougeL"] >= 0.035)
        ].copy()
        if len(cons) == 0:
            cons = subcal[
                (subcal["n"] >= max(5, min_n // 2)) &
                (subcal["delta_vs_subset_baseline_rougeL"] >= 0.020)
            ].copy()

        # Medium: moderate volume with positive delta.
        med = subcal[
            (subcal["n"] >= min_n) &
            (subcal["delta_vs_subset_baseline_rougeL"] >= 0.015)
        ].copy()
        if len(med) == 0:
            med = subcal[
                (subcal["n"] >= max(5, min_n // 2)) &
                (subcal["delta_vs_subset_baseline_rougeL"] >= 0.005)
            ].copy()

        # Aggressive: non-negative or broad.
        agg = subcal[
            (subcal["n"] >= min_n) &
            (subcal["delta_vs_subset_baseline_rougeL"] >= 0.000)
        ].copy()
        if len(agg) == 0:
            agg = subcal[subcal["n"] >= max(5, min_n // 2)].copy()

        def choose(d):
            if len(d) == 0:
                return 1.1
            # prefer delta, then n
            r = d.sort_values(["delta_vs_subset_baseline_rougeL", "rougeL", "n"], ascending=[False, False, False]).iloc[0]
            return float(r["threshold"])

        thresholds_by_policy["conservative"][subset] = choose(cons)
        thresholds_by_policy["medium"][subset] = choose(med)
        thresholds_by_policy["aggressive"][subset] = choose(agg)

    cal = pd.DataFrame(rows)
    if len(cal):
        cal = cal.sort_values(["subset", "delta_vs_subset_baseline_rougeL", "rougeL"], ascending=[True, False, False])
    return cal, thresholds_by_policy, pred_top


def bootstrap_delta(cons_top, pred_top, n_boot=300, seed=42):
    rng = np.random.default_rng(seed)
    a = cons_top[["query_id", "subset", "rougeL"]].rename(columns={"rougeL": "baseline_rl"})
    b = pred_top[["query_id", "rougeL"]].rename(columns={"rougeL": "pred_rl"})
    m = a.merge(b, on="query_id", how="inner")
    ids = m["query_id"].astype(str).unique().tolist()
    rows = []
    for i in range(n_boot):
        sample_ids = rng.choice(ids, size=len(ids), replace=True)
        s = pd.DataFrame({"query_id": sample_ids}).merge(m, on="query_id", how="left")
        rows.append(float((s["pred_rl"] - s["baseline_rl"]).mean()))
    arr = np.array(rows)
    return {
        "n_boot": n_boot,
        "mean_delta": float(arr.mean()),
        "std_delta": float(arr.std()),
        "p_delta_positive": float((arr > 0).mean()),
        "q05": float(np.quantile(arr, 0.05)),
        "q50": float(np.quantile(arr, 0.50)),
        "q95": float(np.quantile(arr, 0.95)),
    }


def load_test_candidates(root, max_per_query=45):
    p = detect_test_candidate_file(root)
    df = pd.read_csv(p)
    req = {"query_id", "subset", "query_input", "candidate_answer"}
    missing = sorted(req - set(df.columns))
    if missing:
        raise ValueError(f"test candidate file missing columns: {missing}")

    df = df[df["subset"].astype(str).isin(WEAK_SUBSETS)].copy()
    if "candidate_subset" in df.columns:
        df = df[df["subset"].astype(str).eq(df["candidate_subset"].astype(str))].copy()
    if "topic_mismatch" in df.columns:
        df = df[df["topic_mismatch"].fillna(0).astype(int).eq(0)].copy()
    if "n_views" in df.columns:
        df = df[df["n_views"].fillna(0).astype(float) >= 3].copy()
    if "char4_jaccard" in df.columns:
        df = df[df["char4_jaccard"].fillna(0).astype(float) >= 0.15].copy()
    if "seq_ratio" in df.columns:
        df = df[df["seq_ratio"].fillna(0).astype(float) >= 0.35].copy()
    if "anchor_cont" in df.columns:
        df = df[df["anchor_cont"].fillna(0).astype(float) >= 0.10].copy()
    if {"concept_n", "concept_recall_any"}.issubset(df.columns):
        df = df[
            (df["concept_n"].fillna(0).astype(float).eq(0)) |
            (df["concept_recall_any"].fillna(0).astype(float) >= 0.50)
        ].copy()

    df = add_basic_features(df)
    df = df[df["candidate_answer_len"].between(20, 2400)].copy()

    sort_cols = []
    asc = []
    for c in ["consensus_score", "bge_rerank_score", "seq_ratio", "char4_jaccard"]:
        if c in df.columns:
            sort_cols.append(c)
            asc.append(False)
    if not sort_cols:
        df["fallback_score"] = 0.0
        sort_cols = ["fallback_score"]
        asc = [False]

    df = (
        df.sort_values(["query_id"] + sort_cols, ascending=[True] + asc)
        .groupby("query_id", group_keys=False)
        .head(max_per_query)
        .reset_index(drop=True)
    )
    return df, p


def apply_policy(v9, test_top, thresholds, policy_name, out_dir):
    out = v9.copy()
    base = v9.set_index("ID")

    sel = test_top.copy()
    sel["threshold"] = sel["subset"].map(thresholds).fillna(1.1)
    sel = sel[sel["v20_pred_rl"] >= sel["threshold"]].copy()

    # Do not change identical answers.
    sel = sel.merge(
        v9[["ID", "TargetRLF1"]].rename(columns={"ID": "query_id", "TargetRLF1": "current_TargetRLF1"}),
        on="query_id",
        how="left"
    )
    sel["candidate_norm"] = sel["candidate_answer"].map(norm)
    sel["current_norm"] = sel["current_TargetRLF1"].map(norm)
    sel = sel[sel["candidate_norm"] != sel["current_norm"]].copy()

    # Apply only TargetRLF1.
    changed = []
    cand_map = dict(zip(sel["query_id"].astype(str), sel["candidate_answer"].astype(str)))
    for idx, rid in enumerate(out["ID"].astype(str)):
        if rid in cand_map:
            out.at[idx, "TargetRLF1"] = cand_map[rid]
            # keep other columns exactly V9
            out.at[idx, "TargetR1F1"] = base.loc[rid, "TargetR1F1"]
            out.at[idx, "TargetLLM"] = base.loc[rid, "TargetLLM"]
            changed.append(rid)

    out = out[["ID", "TargetRLF1", "TargetR1F1", "TargetLLM"]]

    out_path = out_dir / f"HOLD_DO_NOT_SUBMIT_V20_RLF1_ONLY_{policy_name.upper()}_NO_BOM.csv"
    review_path = out_dir / f"V20_test_selected_{policy_name}_review.csv"
    summary_path = out_dir / f"V20_{policy_name}_summary.json"

    out.to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n")

    review_cols = [
        "query_id", "subset", "candidate_source", "candidate_subset",
        "v20_pred_rl", "v20_pred_rl_std", "threshold",
        "consensus_score", "bge_rerank_score",
        "n_views", "char4_jaccard", "seq_ratio", "anchor_cont",
        "concept_n", "concept_recall_any", "topic_mismatch",
        "query_input", "candidate_question", "current_TargetRLF1", "candidate_answer",
    ]
    review_cols = [c for c in review_cols if c in sel.columns]
    sel[review_cols].to_csv(review_path, index=False, encoding="utf-8-sig")

    summary = {
        "policy": policy_name,
        "output": str(out_path),
        "review": str(review_path),
        "changed_rows": int(len(changed)),
        "by_subset": sel["subset"].value_counts().to_dict() if len(sel) else {},
        "thresholds": thresholds,
        "changed_ids": changed,
        "note": "HOLD only. TargetRLF1-only; TargetR1F1 and TargetLLM are V9.",
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="work/v20_rlf1_selector")
    ap.add_argument("--valid_frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_per_query", type=int, default=35)
    ap.add_argument("--max_test_per_query", type=int, default=45)
    ap.add_argument("--max_pairs_per_subset", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    root = Path(".")
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    log("=" * 100)
    log("V20 — TargetRLF1-only high-volume selector — INTERNAL DATA ONLY")
    log("NO automatic submission decision")
    log("ROOT:", root.resolve())
    log("OUT :", out_dir.resolve())
    log("CONFIG:", json.dumps(vars(args), indent=2, ensure_ascii=False))
    log("=" * 100)

    v9_path = root / "work" / "v9_candidate_weak" / "FINAL_REVIEWED_v9_manual_clean_rouge_only_NO_BOM.csv"
    if not v9_path.exists():
        raise FileNotFoundError(f"Missing V9 file: {v9_path}")
    v9 = pd.read_csv(v9_path)

    val = load_val_bank(root, max_per_query=args.max_per_query)
    log("val bank:", val.shape, val["subset"].value_counts().to_dict(), "queries:", val["query_id"].nunique())

    # Oracle full-Val report.
    oracle = oracle_report(val)
    oracle_path = out_dir / "V20_oracle_report.csv"
    oracle.to_csv(oracle_path, index=False, encoding="utf-8-sig")
    log("\n=== V20 ORACLE REPORT ===")
    log(oracle.to_string(index=False))

    train_ids, valid_ids = query_split(val, valid_frac=args.valid_frac, seed=args.seed)
    train_raw = val[val["query_id"].astype(str).isin(train_ids)].copy()
    valid = val[val["query_id"].astype(str).isin(valid_ids)].copy().reset_index(drop=True)
    train = selected_training_pairs(train_raw, train_ids, max_pairs_per_subset=args.max_pairs_per_subset, seed=args.seed)

    log("\ntrain raw:", train_raw.shape, train_raw["subset"].value_counts().to_dict())
    log("train selected:", train.shape, train["subset"].value_counts().to_dict())
    log("valid:", valid.shape, valid["subset"].value_counts().to_dict(), "queries:", valid["query_id"].nunique())

    models, meta = fit_models(train, seed=args.seed)
    joblib.dump({"models": models, "meta": meta, "args": vars(args)}, model_dir / "v20_rlf_models.joblib")

    valid_scored = predict(models, meta, valid)
    valid_scored_path = out_dir / "V20_val_holdout_scored.csv"
    valid_scored.to_csv(valid_scored_path, index=False, encoding="utf-8-sig")

    cons_top = top1(valid_scored, "consensus_score")
    pred_top = top1(valid_scored, "v20_pred_rl")
    oracle_top = top1(valid_scored, "rougeL")

    cons_sum = summarize_top(cons_top)
    pred_sum = summarize_top(pred_top)
    oracle_sum = summarize_top(oracle_top)

    boot = bootstrap_delta(cons_top, pred_top, n_boot=300, seed=args.seed)

    cmp = cons_top[["query_id", "subset", "rougeL", "rouge1", "rouge_avg", "candidate_question", "candidate_answer"]].merge(
        pred_top[["query_id", "rougeL", "rouge1", "rouge_avg", "v20_pred_rl", "candidate_question", "candidate_answer"]],
        on="query_id",
        suffixes=("_consensus", "_v20"),
        how="outer"
    )
    cmp["delta_rougeL"] = cmp["rougeL_v20"] - cmp["rougeL_consensus"]
    cmp_path = out_dir / "V20_val_holdout_top1_comparison.csv"
    cmp.to_csv(cmp_path, index=False, encoding="utf-8-sig")

    cal, thresholds_by_policy, pred_top_for_thr = threshold_calibration(valid_scored, cons_top)
    cal_path = out_dir / "V20_threshold_calibration_by_subset.csv"
    cal.to_csv(cal_path, index=False, encoding="utf-8-sig")
    thresholds_path = out_dir / "V20_thresholds.json"
    with open(thresholds_path, "w", encoding="utf-8") as f:
        json.dump(thresholds_by_policy, f, ensure_ascii=False, indent=2)

    log("\n=== V20 VALID HOLDOUT METRICS ===")
    log("Consensus top1:", json.dumps(cons_sum, indent=2, ensure_ascii=False))
    log("V20 top1     :", json.dumps(pred_sum, indent=2, ensure_ascii=False))
    log("Oracle top1  :", json.dumps(oracle_sum, indent=2, ensure_ascii=False))
    log("Bootstrap delta V20-consensus RougeL:", json.dumps(boot, indent=2, ensure_ascii=False))

    log("\n=== V20 THRESHOLD CALIBRATION BY SUBSET TOP 40 ===")
    log(cal.head(40).to_string(index=False) if len(cal) else "No calibration rows")

    log("\n=== V20 CHOSEN THRESHOLDS ===")
    log(json.dumps(thresholds_by_policy, indent=2, ensure_ascii=False))

    # Test scoring and HOLD file creation.
    test, test_source = load_test_candidates(root, max_per_query=args.max_test_per_query)
    log("\nTest candidates:", test.shape, test["subset"].value_counts().to_dict(), "queries:", test["query_id"].nunique())
    log("Test source:", test_source)

    test_scored = predict(models, meta, test)
    test_scored_path = out_dir / "V20_test_scored_candidates.csv"
    test_scored.to_csv(test_scored_path, index=False, encoding="utf-8-sig")

    test_top = top1(test_scored, "v20_pred_rl")
    test_top_path = out_dir / "V20_test_top1_candidates.csv"
    test_top.to_csv(test_top_path, index=False, encoding="utf-8-sig")

    policy_summaries = {}
    for policy, thresholds in thresholds_by_policy.items():
        summary = apply_policy(v9, test_top, thresholds, policy, out_dir)
        policy_summaries[policy] = summary
        log(f"\n=== V20 {policy.upper()} SUMMARY ===")
        log(json.dumps(summary, indent=2, ensure_ascii=False))

    global_summary = {
        "oracle_report": str(oracle_path),
        "valid_scored": str(valid_scored_path),
        "valid_comparison": str(cmp_path),
        "calibration": str(cal_path),
        "thresholds": str(thresholds_path),
        "test_source": str(test_source),
        "test_scored": str(test_scored_path),
        "test_top1": str(test_top_path),
        "consensus_top1": cons_sum,
        "v20_top1": pred_sum,
        "oracle_top1": oracle_sum,
        "bootstrap_delta": boot,
        "thresholds_by_policy": thresholds_by_policy,
        "policy_summaries": policy_summaries,
        "go_no_go_hint": {
            "rougeL_delta_holdout": float(pred_sum["rougeL"] - cons_sum["rougeL"]),
            "macro_subset_rougeL_delta_holdout": float(pred_sum["macro_subset_rougeL"] - cons_sum["macro_subset_rougeL"]),
            "p_delta_positive_bootstrap": boot["p_delta_positive"],
            "recommended": (
                (pred_sum["rougeL"] - cons_sum["rougeL"] >= 0.008)
                and (boot["p_delta_positive"] >= 0.80)
            ),
        },
        "note": "No automatic submission decision. Files are HOLD only. TargetRLF1-only.",
    }

    with open(out_dir / "V20_summary.json", "w", encoding="utf-8") as f:
        json.dump(global_summary, f, ensure_ascii=False, indent=2)

    log("\n=== V20 GLOBAL SUMMARY ===")
    log(json.dumps(global_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
