# -*- coding: utf-8 -*-
from pathlib import Path
import json
import time
import gc
import numpy as np
import pandas as pd

ROOT = Path.cwd()
WORK = ROOT / "work" / "v6_weak_valid"
OUT = WORK / "minimal_eval"
OUT.mkdir(parents=True, exist_ok=True)

PER_SOURCE_TOP = 35
MAX_CANDS_PER_QUERY = 180

FILES = [
    ("tfidf24", WORK / "valid_tfidf_24.parquet"),
    ("tfidf35", WORK / "valid_tfidf_35.parquet"),
    ("tfidf25", WORK / "valid_tfidf_25.parquet"),
    ("bm25", WORK / "valid_bm25.parquet"),
    ("e5", WORK / "valid_e5_large.parquet"),
    ("afrie5", WORK / "valid_afrie5.parquet"),
    ("bge", WORK / "valid_bge_m3_dense.parquet"),
    ("bridge", WORK / "valid_bridge.parquet"),
]

COLS = [
    "query_id", "subset", "query_output",
    "candidate_id", "candidate_output", "candidate_subset",
    "source_retriever", "source_rank", "raw_score"
]

def log(*args):
    print(*args, flush=True)

def tokenize(x):
    return str(x).lower().strip().split()

def lcs_len(a, b):
    if not a or not b:
        return 0
    if len(a) > 220:
        a = a[:220]
    if len(b) > 220:
        b = b[:220]
    if len(a) < len(b):
        short, long = a, b
    else:
        short, long = b, a
    prev = [0] * (len(short) + 1)
    for tok in long:
        cur = [0]
        left = 0
        for j, s in enumerate(short, 1):
            up = prev[j]
            diag = prev[j - 1] + 1 if tok == s else 0
            val = max(up, left, diag)
            cur.append(val)
            left = val
        prev = cur
    return prev[-1]

def rouge_pair(pred, ref):
    p = tokenize(pred)
    r = tokenize(ref)
    if not p or not r:
        return 0.0, 0.0, 0.0

    from collections import Counter
    cp, cr = Counter(p), Counter(r)
    overlap = sum(min(cp[k], cr[k]) for k in cp.keys() & cr.keys())

    prec1 = overlap / max(len(p), 1)
    rec1 = overlap / max(len(r), 1)
    r1 = 2 * prec1 * rec1 / max(prec1 + rec1, 1e-12)

    lcs = lcs_len(p, r)
    precl = lcs / max(len(p), 1)
    recl = lcs / max(len(r), 1)
    rl = 2 * precl * recl / max(precl + recl, 1e-12)

    return float(r1), float(rl), float((r1 + rl) / 2)

def load_trim_file(family, path):
    log(f"[LOAD] {family}: {path.name}")
    if not path.exists():
        log(f"[WARN] missing {path}")
        return None

    df = pd.read_parquet(path, columns=COLS)
    log(f"  raw shape={df.shape}")

    df["family"] = family
    df["source_rank"] = pd.to_numeric(df["source_rank"], errors="coerce").fillna(999999).astype(np.int32)
    df["raw_score"] = pd.to_numeric(df["raw_score"], errors="coerce").fillna(-1e9).astype(np.float32)

    df = df.sort_values(
        ["query_id", "source_retriever", "source_rank", "raw_score"],
        ascending=[True, True, True, False]
    )

    before = len(df)
    df = (
        df.groupby(["query_id", "source_retriever"], group_keys=False)
          .head(PER_SOURCE_TOP)
          .reset_index(drop=True)
    )

    log(f"  trim per query/source <= {PER_SOURCE_TOP}: {before:,} -> {len(df):,}")
    return df

def build_pretrim_pool():
    cache = OUT / "pretrim_pool.parquet"
    if cache.exists():
        log("[CACHE] load pretrim_pool.parquet")
        return pd.read_parquet(cache)

    parts = []
    for family, path in FILES:
        df = load_trim_file(family, path)
        if df is not None and len(df):
            parts.append(df)
        gc.collect()

    pool = pd.concat(parts, ignore_index=True)
    log("[POOL] pretrim shape:", pool.shape)
    pool.to_parquet(cache, index=False)
    return pool

def build_features(pool):
    cache = OUT / "features_unlabeled.parquet"
    if cache.exists():
        log("[CACHE] load features_unlabeled.parquet")
        return pd.read_parquet(cache)

    log("[FEATURES] building meta via drop_duplicates")
    meta_cols = [
        "query_id", "candidate_id", "subset", "query_output",
        "candidate_output", "candidate_subset"
    ]

    meta = (
        pool.sort_values(["query_id", "candidate_id", "source_rank", "raw_score"],
                         ascending=[True, True, True, False])
            [meta_cols]
            .drop_duplicates(["query_id", "candidate_id"])
            .reset_index(drop=True)
    )

    log("[FEATURES] numeric groupby")
    pool["rrf"] = 1.0 / (60.0 + pool["source_rank"].astype(np.float32))

    feat = pool.groupby(["query_id", "candidate_id"], as_index=False).agg(
        source_count=("source_retriever", "nunique"),
        family_count=("family", "nunique"),
        min_rank=("source_rank", "min"),
        mean_rank=("source_rank", "mean"),
        max_score=("raw_score", "max"),
        mean_score=("raw_score", "mean"),
        rrf_sum=("rrf", "sum"),
    )

    log("[FEATURES] family scores")
    fam_score = (
        pool.groupby(["query_id", "candidate_id", "family"])["raw_score"]
            .max()
            .unstack()
            .add_prefix("score_")
            .reset_index()
    )

    fam_rank = (
        pool.groupby(["query_id", "candidate_id", "family"])["source_rank"]
            .min()
            .unstack()
            .add_prefix("rank_")
            .reset_index()
    )

    feat = feat.merge(fam_score, on=["query_id", "candidate_id"], how="left")
    feat = feat.merge(fam_rank, on=["query_id", "candidate_id"], how="left")
    feat = feat.merge(meta, on=["query_id", "candidate_id"], how="left")

    # z-score par query pour familles comparables
    for col in [c for c in feat.columns if c.startswith("score_")]:
        mean = feat.groupby("query_id")[col].transform("mean")
        std = feat.groupby("query_id")[col].transform("std").fillna(0)
        feat["z_" + col] = (feat[col] - mean) / (std + 1e-6)

    dense_z = [c for c in ["z_score_bge", "z_score_e5", "z_score_afrie5"] if c in feat.columns]
    lex_z = [c for c in ["z_score_bm25", "z_score_tfidf24", "z_score_tfidf25", "z_score_tfidf35"] if c in feat.columns]

    if dense_z:
        feat["score_dense_combo"] = feat[dense_z].mean(axis=1)
    if lex_z:
        feat["score_lex_combo"] = feat[lex_z].mean(axis=1)
    if dense_z and lex_z:
        feat["score_dense_lex_combo"] = 0.65 * feat[dense_z].mean(axis=1) + 0.35 * feat[lex_z].mean(axis=1)

    feat["score_rrf"] = feat["rrf_sum"]
    feat["score_count"] = feat["source_count"]
    feat["score_family_count"] = feat["family_count"]
    feat["score_rank"] = -feat["min_rank"].astype(np.float32)
    feat["score_count_rrf"] = feat["source_count"] * 0.05 + feat["family_count"] * 0.10 + feat["rrf_sum"]

    log("[FEATURES] before final trim:", feat.shape)

    sort_cols = ["query_id", "source_count", "family_count", "rrf_sum", "min_rank", "max_score"]
    feat = (
        feat.sort_values(sort_cols, ascending=[True, False, False, False, True, False])
            .groupby("query_id", group_keys=False)
            .head(MAX_CANDS_PER_QUERY)
            .reset_index(drop=True)
    )

    log("[FEATURES] after candidates/query trim:", feat.shape)
    feat.to_parquet(cache, index=False)
    return feat

def add_labels(feat):
    cache = OUT / "features_labeled.parquet"
    if cache.exists():
        log("[CACHE] load features_labeled.parquet")
        return pd.read_parquet(cache)

    log("[LABELS] computing ROUGE for", len(feat), "pairs")
    r1s, rls, avgs = [], [], []
    t0 = time.time()

    preds = feat["candidate_output"].fillna("").astype(str).values
    refs = feat["query_output"].fillna("").astype(str).values

    for i, (pred, ref) in enumerate(zip(preds, refs), 1):
        r1, rl, avg = rouge_pair(pred, ref)
        r1s.append(r1)
        rls.append(rl)
        avgs.append(avg)

        if i % 50000 == 0:
            log(f"  {i:,}/{len(feat):,} done in {(time.time()-t0)/60:.1f} min")

    feat["label_rouge1"] = np.array(r1s, dtype=np.float32)
    feat["label_rougeL"] = np.array(rls, dtype=np.float32)
    feat["label_avg"] = np.array(avgs, dtype=np.float32)

    feat.to_parquet(cache, index=False)
    return feat

def top_by_score(df, score_col):
    tmp = df.copy()
    tmp[score_col] = pd.to_numeric(tmp[score_col], errors="coerce").fillna(-1e9)
    return (
        tmp.sort_values(
            ["query_id", score_col, "source_count", "min_rank"],
            ascending=[True, False, False, True]
        )
        .groupby("query_id", group_keys=False)
        .head(1)
        .reset_index(drop=True)
    )

def summarize(top, name):
    return {
        "name": name,
        "n_queries": int(top["query_id"].nunique()),
        "rouge1": float(top["label_rouge1"].mean()),
        "rougeL": float(top["label_rougeL"].mean()),
        "avg": float(top["label_avg"].mean()),
    }

def main():
    log("=" * 80)
    log("03C V6 minimal eval — no sklearn, no LightGBM, no submission")
    log("ROOT:", ROOT)
    log("WORK:", WORK)
    log("=" * 80)

    pool = build_pretrim_pool()
    feat = build_features(pool)
    del pool
    gc.collect()

    feat = add_labels(feat)

    log("\n=== V6 WEAK ORACLE GLOBAL ===")
    oracle_avg = feat.groupby("query_id")["label_avg"].max().mean()
    oracle_r1 = feat.groupby("query_id")["label_rouge1"].max().mean()
    oracle_rl = feat.groupby("query_id")["label_rougeL"].max().mean()
    log("oracle_avg:", oracle_avg)
    log("oracle_r1 :", oracle_r1)
    log("oracle_rl :", oracle_rl)

    log("\n=== V6 WEAK ORACLE BY SUBSET ===")
    oracle_rows = []
    for subset, g in feat.groupby("subset"):
        oracle_rows.append({
            "subset": subset,
            "n_queries": g["query_id"].nunique(),
            "oracle_avg": g.groupby("query_id")["label_avg"].max().mean(),
            "oracle_r1": g.groupby("query_id")["label_rouge1"].max().mean(),
            "oracle_rl": g.groupby("query_id")["label_rougeL"].max().mean(),
        })
    oracle_df = pd.DataFrame(oracle_rows).sort_values("oracle_avg", ascending=False)
    log(oracle_df.to_string(index=False))

    score_cols = [
        c for c in feat.columns
        if c.startswith("score_") or c in ["rrf_sum", "source_count", "family_count"]
    ]

    rows = []
    by_rows = []

    for col in score_cols:
        top = top_by_score(feat, col)
        rows.append(summarize(top, col))

        for subset, g in top.groupby("subset"):
            row = summarize(g, col)
            row["subset"] = subset
            by_rows.append(row)

    results = pd.DataFrame(rows).sort_values("avg", ascending=False)
    by_subset = pd.DataFrame(by_rows).sort_values(["subset", "avg"], ascending=[True, False])

    log("\n=== V6 WEAK VALID RESULTS TOP 30 ===")
    log(results.head(30).to_string(index=False))

    log("\n=== V6 WEAK BY SUBSET TOP MODELS ===")
    log(by_subset.groupby("subset").head(10).to_string(index=False))

    best = results.iloc[0].to_dict()
    best_name = best["name"]

    # Seuils conservateurs : on ne construit Test que si le signal est vraiment supérieur aux baselines weak connues.
    thresholds = {
        "Aka_Gha": 0.33,
        "Amh_Eth": 0.28,
        "Eng_Gha": 0.34,
    }

    top_best = top_by_score(feat, best_name)
    best_by_subset = top_best.groupby("subset")["label_avg"].mean().to_dict()

    subset_pass = {
        s: float(best_by_subset.get(s, 0.0)) >= thr
        for s, thr in thresholds.items()
    }

    gate = {
        "best_strategy": best_name,
        "best_avg": float(best["avg"]),
        "best_rouge1": float(best["rouge1"]),
        "best_rougeL": float(best["rougeL"]),
        "best_by_subset_avg": {k: float(v) for k, v in best_by_subset.items()},
        "thresholds": thresholds,
        "subset_pass": subset_pass,
        "safe_to_build_test_suggestion": bool(all(subset_pass.values()) and float(best["avg"]) >= 0.335),
        "note": "This is a no-submission validation. Build test only if the gate is strong."
    }

    log("\n=== GATE SUMMARY ===")
    log(json.dumps(gate, indent=2, ensure_ascii=False))

    results.to_csv(OUT / "v6_minimal_results.csv", index=False)
    by_subset.to_csv(OUT / "v6_minimal_by_subset.csv", index=False)
    oracle_df.to_csv(OUT / "v6_minimal_oracle_by_subset.csv", index=False)
    with open(OUT / "v6_minimal_gate_summary.json", "w", encoding="utf-8") as f:
        json.dump(gate, f, ensure_ascii=False, indent=2)

    log("\nSaved outputs in:", OUT)

    if gate["safe_to_build_test_suggestion"]:
        log("POTENTIAL GO: we can build a targeted test candidate, but still no auto-submit.")
    else:
        log("NO-GO: do not build/submit V6 yet.")

if __name__ == "__main__":
    main()
