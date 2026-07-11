# -*- coding: utf-8 -*-
"""
03B_v6_eval_minimal_no_sklearn.py

V6 weak-subset validation evaluator that avoids sklearn and LightGBM completely.
It reuses retrieval parquet files in work/v6_weak_valid/ and creates no submission.
"""
from __future__ import annotations
from pathlib import Path
import json, re, time, gc
import numpy as np
import pandas as pd

ROOT = Path.cwd()
WORK = ROOT / "work" / "v6_weak_valid"
WEAK_SUBSETS = ("Aka_Gha", "Amh_Eth", "Eng_Gha")
PER_SOURCE_TOP = 25
PER_QUERY_FINAL_TOP = 260
RRF_K = 60.0
POOL_FILES = [
    "valid_tfidf_24.parquet", "valid_tfidf_35.parquet", "valid_tfidf_25.parquet",
    "valid_bm25.parquet", "valid_e5_large.parquet", "valid_afrie5.parquet",
    "valid_bge_m3_dense.parquet", "valid_bridge.parquet",
]
BASE_COLS = ["query_id","subset","query_output","candidate_id","candidate_output","candidate_subset","source_retriever","source_rank","raw_score"]

def log(*args): print(*args, flush=True)

def normalize_text(x):
    if pd.isna(x): return ""
    return re.sub(r"\s+", " ", str(x).replace("\r", " ").replace("\n", " ")).strip()

def rouge_tokens(x):
    return re.findall(r"\w+|[^\w\s]", normalize_text(x).lower(), flags=re.UNICODE)

def f1(overlap, pn, rn):
    if pn <= 0 or rn <= 0 or overlap <= 0: return 0.0
    p, r = overlap / pn, overlap / rn
    return 2.0 * p * r / (p + r + 1e-12)

def rouge1_f1(pred, ref):
    from collections import Counter
    pt, rt = rouge_tokens(pred), rouge_tokens(ref)
    if not pt or not rt: return 0.0
    pc, rc = Counter(pt), Counter(rt)
    ov = sum(min(pc[k], rc.get(k, 0)) for k in pc)
    return f1(ov, len(pt), len(rt))

def lcs_len(a, b):
    if not a or not b: return 0
    if len(a) < len(b): short, long = a, b
    else: short, long = b, a
    prev = [0] * (len(short) + 1)
    for x in long:
        cur = [0]
        left = 0
        for j, y in enumerate(short, 1):
            if x == y: val = prev[j - 1] + 1
            else: val = prev[j] if prev[j] >= left else left
            cur.append(val); left = val
        prev = cur
    return prev[-1]

def rougeL_f1(pred, ref):
    pt, rt = rouge_tokens(pred), rouge_tokens(ref)
    if not pt or not rt: return 0.0
    return f1(lcs_len(pt, rt), len(pt), len(rt))

def rouge_pair(pred, ref):
    r1 = rouge1_f1(pred, ref); rl = rougeL_f1(pred, ref)
    return r1, rl, (r1 + rl) / 2.0

def source_family(src):
    s = str(src).lower()
    if "bge" in s: return "bge"
    if "afrie5" in s: return "afrie5"
    if "e5" in s: return "e5"
    if "bm25" in s: return "bm25"
    if "tfidf" in s: return "tfidf"
    if "bridge" in s: return "bridge"
    return "other"

def read_and_pretrim_one(path: Path) -> pd.DataFrame:
    log(f"[READ] {path.name}")
    if not path.exists():
        log(f"[WARN] missing {path}"); return pd.DataFrame(columns=BASE_COLS)
    try:
        df = pd.read_parquet(path, columns=BASE_COLS)
    except Exception as e:
        log("[WARN] column read failed, reading full:", repr(e))
        df = pd.read_parquet(path)
        df = df[[c for c in BASE_COLS if c in df.columns]].copy()
    missing = [c for c in BASE_COLS if c not in df.columns]
    if missing: raise RuntimeError(f"{path.name} missing columns: {missing}; cols={list(df.columns)}")
    df["source_rank"] = pd.to_numeric(df["source_rank"], errors="coerce").fillna(999999).astype(np.int32)
    df["raw_score"] = pd.to_numeric(df["raw_score"], errors="coerce").fillna(-1e9).astype(np.float32)
    df = df[df["subset"].astype(str).isin(WEAK_SUBSETS)].copy()
    before = len(df)
    df = (df.sort_values(["query_id","source_retriever","source_rank","raw_score"], ascending=[True, True, True, False])
            .groupby(["query_id","source_retriever"], sort=False, group_keys=False)
            .head(PER_SOURCE_TOP).reset_index(drop=True))
    log(f"[PRETRIM] {path.name}: {before:,} -> {len(df):,}")
    return df

def build_pretrim_pool():
    out = WORK / f"valid_pretrim_top{PER_SOURCE_TOP}_minimal.parquet"
    if out.exists():
        log("[CKPT] load", out.name); return pd.read_parquet(out)
    parts = []
    for fname in POOL_FILES:
        part = read_and_pretrim_one(WORK / fname)
        if len(part): parts.append(part)
        gc.collect()
    pool = pd.concat(parts, ignore_index=True)
    log("[POOL] pretrim concat:", pool.shape, "sources:", pool["source_retriever"].nunique())
    pool.to_parquet(out, index=False)
    log("[CKPT] saved", out, pool.shape)
    return pool

def merge_numeric_safe(pool):
    out = WORK / f"valid_merged_minimal_top{PER_SOURCE_TOP}_q{PER_QUERY_FINAL_TOP}.parquet"
    if out.exists():
        log("[CKPT] load", out.name); return pd.read_parquet(out)
    log("[MERGE] numeric safe")
    pool = pool.copy()
    pool["family"] = pool["source_retriever"].map(source_family)
    pool["rrf"] = (1.0 / (RRF_K + pool["source_rank"].astype(np.float32))).astype(np.float32)
    meta = (pool.sort_values(["query_id","candidate_id","source_rank","raw_score"], ascending=[True, True, True, False])
              .drop_duplicates(["query_id","candidate_id"], keep="first")
              [["query_id","candidate_id","subset","query_output","candidate_output","candidate_subset"]].copy())
    num = (pool.groupby(["query_id","candidate_id"], sort=False)
              .agg(source_count=("source_retriever","nunique"), family_count=("family","nunique"),
                   min_rank_any=("source_rank","min"), mean_rank_any=("source_rank","mean"),
                   max_score_any=("raw_score","max"), mean_score_any=("raw_score","mean"),
                   rrf_sum=("rrf","sum"), rrf_max=("rrf","max"))
              .reset_index())
    for fam in ["bge","e5","afrie5","bm25","tfidf","bridge"]:
        sub = pool[pool["family"].eq(fam)]
        if len(sub) == 0: continue
        famagg = (sub.groupby(["query_id","candidate_id"], sort=False)
                    .agg(**{f"{fam}_best_score": ("raw_score","max"), f"{fam}_min_rank": ("source_rank","min"), f"{fam}_rrf": ("rrf","sum")})
                    .reset_index())
        num = num.merge(famagg, on=["query_id","candidate_id"], how="left")
        gc.collect()
    merged = num.merge(meta, on=["query_id","candidate_id"], how="left")
    for c in merged.columns:
        if c.endswith("_best_score"): merged[c] = merged[c].fillna(-1e9).astype(np.float32)
        elif c.endswith("_min_rank"): merged[c] = merged[c].fillna(999999).astype(np.float32)
        elif c.endswith("_rrf"): merged[c] = merged[c].fillna(0).astype(np.float32)
    before = len(merged)
    merged = (merged.sort_values(["query_id","source_count","family_count","rrf_sum","min_rank_any","max_score_any"], ascending=[True, False, False, False, True, False])
                    .groupby("query_id", sort=False, group_keys=False).head(PER_QUERY_FINAL_TOP).reset_index(drop=True))
    log(f"[FINAL TRIM] {before:,} -> {len(merged):,}")
    merged.to_parquet(out, index=False)
    log("[CKPT] saved", out, merged.shape)
    return merged

def add_labels(df):
    out = WORK / f"valid_merged_minimal_labeled_top{PER_SOURCE_TOP}_q{PER_QUERY_FINAL_TOP}.parquet"
    if out.exists():
        log("[CKPT] load", out.name); return pd.read_parquet(out)
    log("[LABELS] computing ROUGE for", len(df), "pairs")
    r1s, rls, avgs = [], [], []
    t0 = time.time()
    for i, (pred, ref) in enumerate(zip(df["candidate_output"].fillna(""), df["query_output"].fillna("")), 1):
        r1, rl, avg = rouge_pair(pred, ref)
        r1s.append(r1); rls.append(rl); avgs.append(avg)
        if i % 50000 == 0: log(f"[LABELS] {i:,}/{len(df):,} in {(time.time()-t0)/60:.1f} min")
    outdf = df.copy()
    outdf["label_rouge1"] = np.asarray(r1s, dtype=np.float32)
    outdf["label_rougeL"] = np.asarray(rls, dtype=np.float32)
    outdf["label_avg"] = np.asarray(avgs, dtype=np.float32)
    outdf.to_parquet(out, index=False)
    log("[CKPT] saved", out, outdf.shape)
    return outdf

def top_by(df, score_col, ascending=False):
    tmp = df.copy()
    tmp[score_col] = pd.to_numeric(tmp[score_col], errors="coerce").fillna(-1e9 if not ascending else 1e9)
    return (tmp.sort_values(["query_id", score_col, "source_count", "family_count", "min_rank_any"], ascending=[True, ascending, False, False, True])
               .groupby("query_id", sort=False, group_keys=False).head(1).reset_index(drop=True))

def eval_top(top, name):
    return {"name": name, "n_queries": int(top["query_id"].nunique()), "rouge1": float(top["label_rouge1"].mean()), "rougeL": float(top["label_rougeL"].mean()), "avg": float(top["label_avg"].mean())}

def main():
    log("="*80)
    log("03B V6 minimal eval — no sklearn, no LightGBM, no submission")
    log("ROOT:", ROOT); log("WORK:", WORK)
    log("PER_SOURCE_TOP:", PER_SOURCE_TOP, "PER_QUERY_FINAL_TOP:", PER_QUERY_FINAL_TOP)
    log("="*80)
    pool = build_pretrim_pool()
    merged = merge_numeric_safe(pool)
    del pool; gc.collect()
    labeled = add_labels(merged)
    del merged; gc.collect()
    oracle = labeled.groupby("query_id")[["label_rouge1","label_rougeL","label_avg"]].max().mean()
    oracle_by_subset = (labeled.groupby("subset")
        .apply(lambda g: pd.Series({"n_queries": g["query_id"].nunique(), "oracle_rouge1": g.groupby("query_id")["label_rouge1"].max().mean(), "oracle_rougeL": g.groupby("query_id")["label_rougeL"].max().mean(), "oracle_avg": g.groupby("query_id")["label_avg"].max().mean()}))
        .reset_index().sort_values("oracle_avg", ascending=False))
    log("\n=== V6 WEAK ORACLE GLOBAL ==="); log(oracle.to_string())
    log("\n=== V6 WEAK ORACLE BY SUBSET ==="); log(oracle_by_subset.to_string(index=False))
    strategy_defs = []
    for col in ["rrf_sum","source_count","family_count","max_score_any","bge_best_score","e5_best_score","afrie5_best_score","bm25_best_score","tfidf_best_score","bridge_best_score","bge_rrf","e5_rrf","afrie5_rrf","bm25_rrf","tfidf_rrf","bridge_rrf"]:
        if col in labeled.columns: strategy_defs.append((col, False))
    for col in ["min_rank_any","bge_min_rank","e5_min_rank","afrie5_min_rank","bm25_min_rank","tfidf_min_rank","bridge_min_rank"]:
        if col in labeled.columns: strategy_defs.append((col, True))
    rows, by_rows = [], []
    for col, asc in strategy_defs:
        top = top_by(labeled, col, ascending=asc)
        rows.append(eval_top(top, col))
        bs = top.groupby("subset").agg(n=("query_id","nunique"), rouge1=("label_rouge1","mean"), rougeL=("label_rougeL","mean"), avg=("label_avg","mean")).reset_index()
        bs.insert(0, "name", col); by_rows.append(bs)
    results = pd.DataFrame(rows).sort_values("avg", ascending=False)
    by_subset = pd.concat(by_rows, ignore_index=True).sort_values(["subset","avg"], ascending=[True, False])
    results_path = WORK / "v6_weak_valid_results_minimal.csv"
    by_path = WORK / "v6_weak_valid_by_subset_minimal.csv"
    results.to_csv(results_path, index=False); by_subset.to_csv(by_path, index=False)
    log("\n=== V6 WEAK VALID RESULTS TOP 30 ==="); log(results.head(30).to_string(index=False))
    log("\n=== V6 WEAK BY SUBSET TOP MODELS ==="); log(by_subset.groupby("subset").head(10).to_string(index=False))
    best = results.iloc[0].to_dict() if len(results) else {}
    gate = {"best_strategy": best.get("name"), "best_avg": float(best.get("avg", 0.0)) if best else 0.0, "best_rouge1": float(best.get("rouge1", 0.0)) if best else 0.0, "best_rougeL": float(best.get("rougeL", 0.0)) if best else 0.0, "oracle_avg": float(oracle["label_avg"]), "oracle_rouge1": float(oracle["label_rouge1"]), "oracle_rougeL": float(oracle["label_rougeL"]), "recommendation": "DO_NOT_SUBMIT_YET", "reason": "Minimal no-sklearn validation only; use this as go/no-go signal."}
    gate_path = WORK / "v6_gate_summary_minimal.json"
    gate_path.write_text(json.dumps(gate, indent=2, ensure_ascii=False), encoding="utf-8")
    log("\n=== GATE SUMMARY ==="); log(json.dumps(gate, indent=2, ensure_ascii=False))
    log("\nSaved:"); log(results_path); log(by_path); log(gate_path)

if __name__ == "__main__":
    main()
