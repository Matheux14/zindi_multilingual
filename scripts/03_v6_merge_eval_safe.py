# -*- coding: utf-8 -*-
"""
V6 Targeted Booster — Weak-subset validation only.

Run from project root:
    python scripts\02_build_v6_weak_valid.py

This script DOES NOT create a submission. It only tests whether targeted
candidate expansion improves the weak subsets on a strict Train -> Val setup.

Weak subsets:
    Aka_Gha, Amh_Eth, Eng_Gha

Outputs:
    work/v6_weak_valid/valid_long_pool.parquet
    work/v6_weak_valid/valid_merged_labeled.parquet
    work/v6_weak_valid/v6_weak_valid_results.csv
    work/v6_weak_valid/v6_weak_valid_by_subset.csv
    work/v6_weak_valid/v6_gate_summary.json
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from rank_bm25 import BM25Okapi
except Exception:
    BM25Okapi = None


# ============================================================
# Config
# ============================================================

@dataclass
class CFG:
    root: Path = Path.cwd()
    work_dir: Path = Path.cwd() / "work" / "v6_weak_valid"
    models_dir: Path = Path.cwd() / "models"
    submissions_dir: Path = Path.cwd() / "submissions"

    seed: int = 42
    weak_subsets: Tuple[str, ...] = ("Aka_Gha", "Amh_Eth", "Eng_Gha")

    topk_lexical: int = 200
    topk_dense: int = 200
    topk_bridge: int = 80
    max_candidates_per_query: int = 260

    # Memory-safe merge controls for local PC runs.
    source_top_per_query_for_merge: int = 80
    bridge_top_per_query_for_merge: int = 12

    run_tfidf: bool = True
    run_bm25: bool = True
    run_e5: bool = True
    run_afrie5: bool = True
    run_bge_m3: bool = True
    run_bridge: bool = True

    # RTX 4060 Laptop 8GB safe defaults
    st_batch_size: int = 16
    bge_batch_size: int = 8
    max_seq_length: int = 256

    # ROUGE speed guard
    max_rouge_tokens: int = 320

    # From previous Kaggle validation weak-subset best proxies.
    # Used only as a conservative diagnostic gate; it does NOT submit anything.
    baseline_proxy_avg_by_subset: Dict[str, float] = None


def make_cfg() -> CFG:
    c = CFG()
    c.baseline_proxy_avg_by_subset = {
        "Aka_Gha": 0.30609,
        "Amh_Eth": 0.25148,
        "Eng_Gha": 0.31699,
    }
    c.work_dir.mkdir(parents=True, exist_ok=True)
    return c

cfg = make_cfg()
np.random.seed(cfg.seed)


# ============================================================
# Utilities
# ============================================================

def log(*args):
    print(*args, flush=True)


def timer() -> float:
    return time.time()


def elapsed(t0: float) -> str:
    return f"{(time.time() - t0)/60:.1f} min"


def safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)


def save_df(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix.lower() == ".parquet":
        df.to_parquet(tmp, index=False)
    elif path.suffix.lower() == ".csv":
        df.to_csv(tmp, index=False)
    else:
        df.to_pickle(tmp)
    tmp.replace(path)


def load_df(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_pickle(path)


def checkpoint_df(name: str, builder, force: bool = False) -> pd.DataFrame:
    path = cfg.work_dir / f"{name}.parquet"
    if path.exists() and not force:
        log(f"[ckpt] load {path.name}")
        return pd.read_parquet(path)
    log(f"[ckpt] build {path.name}")
    df = builder()
    save_df(df, path)
    log(f"[ckpt] saved {path.name}: {df.shape}")
    return df


def normalize_text(x) -> str:
    if pd.isna(x):
        return ""
    return re.sub(r"\s+", " ", str(x)).strip()


def clean_for_tokenize(x) -> str:
    x = normalize_text(x).lower()
    # Keep unicode word chars, spaces and apostrophes lightly.
    x = re.sub(r"[^\w\s'’/-]+", " ", x, flags=re.UNICODE)
    x = re.sub(r"\s+", " ", x).strip()
    return x


def rouge_tokens(x: str, max_tokens: int = 320) -> List[str]:
    toks = clean_for_tokenize(x).split()
    if max_tokens and len(toks) > max_tokens:
        toks = toks[:max_tokens]
    return toks


def lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    # Iterate over shorter sequence for memory if useful.
    if len(b) > len(a):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        left = 0
        diag = 0
        for j, y in enumerate(b, 1):
            up = prev[j]
            diag = prev[j - 1]
            if x == y:
                val = diag + 1
            else:
                val = up if up >= left else left
            cur.append(val)
            left = val
        prev = cur
    return prev[-1]


def f1_from_overlap(overlap: int, pred_n: int, ref_n: int) -> float:
    if overlap <= 0 or pred_n <= 0 or ref_n <= 0:
        return 0.0
    p = overlap / pred_n
    r = overlap / ref_n
    return 2 * p * r / (p + r + 1e-12)


def rouge_pair(pred: str, ref: str) -> Tuple[float, float, float]:
    pt = rouge_tokens(pred, cfg.max_rouge_tokens)
    rt = rouge_tokens(ref, cfg.max_rouge_tokens)
    if not pt or not rt:
        return 0.0, 0.0, 0.0

    # ROUGE-1 F1
    from collections import Counter
    cp = Counter(pt)
    cr = Counter(rt)
    ov = sum(min(cp[k], cr.get(k, 0)) for k in cp)
    r1 = f1_from_overlap(ov, len(pt), len(rt))

    # ROUGE-L F1
    lcs = lcs_len(pt, rt)
    rl = f1_from_overlap(lcs, len(pt), len(rt))
    return float(r1), float(rl), float((r1 + rl) / 2.0)


def simple_tokenize(x: str) -> List[str]:
    return clean_for_tokenize(x).split()


def country_from_subset(s: str) -> str:
    s = str(s)
    if s.endswith("_Gha"):
        return "Gha"
    if s.endswith("_Eth"):
        return "Eth"
    if s.endswith("_Ken"):
        return "Ken"
    if s.endswith("_Uga"):
        return "Uga"
    return ""


def english_subset_for_country(country: str) -> Optional[str]:
    return {"Gha": "Eng_Gha", "Eth": "Eng_Eth", "Ken": "Eng_Ken", "Uga": "Eng_Uga"}.get(country)


def target_scopes_for_subset(subset: str) -> List[str]:
    country = country_from_subset(subset)
    eng = english_subset_for_country(country)
    scopes = [subset]
    if eng is not None and eng != subset:
        scopes.append(eng)
    if subset == "Eng_Gha":
        scopes.append("Aka_Gha")
    return list(dict.fromkeys(scopes))


def detect_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


# ============================================================
# Data prep
# ============================================================

def load_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    root = cfg.root
    train = safe_read_csv(root / "Train.csv")
    val = safe_read_csv(root / "Val.csv")
    test = safe_read_csv(root / "Test.csv")
    sample = safe_read_csv(root / "SampleSubmission.csv")
    log("Train", train.shape, "Val", val.shape, "Test", test.shape, "Sample", sample.shape)
    return train, val, test, sample


def prepare_query_df(df: pd.DataFrame, is_test: bool = False) -> pd.DataFrame:
    out = pd.DataFrame()
    out["query_id"] = df["ID"].astype(str)
    out["query_index"] = np.arange(len(df), dtype=np.int64)
    out["subset"] = df["subset"].astype(str)
    out["query_text"] = df["input"].fillna("").astype(str)
    out["query_output"] = "" if is_test else df["output"].fillna("").astype(str)
    return out


def prepare_corpus_df(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["candidate_id"] = df["ID"].astype(str)
    out["candidate_pos"] = np.arange(len(df), dtype=np.int64)
    out["candidate_subset"] = df["subset"].astype(str)
    out["candidate_question"] = df["input"].fillna("").astype(str)
    out["candidate_output"] = df["output"].fillna("").astype(str)
    return out


# ============================================================
# Candidate pool builders
# ============================================================

def make_pool_rows(
    query_df: pd.DataFrame,
    corpus_df: pd.DataFrame,
    candidate_indices: np.ndarray,
    candidate_scores: np.ndarray,
    source_name: str,
    topk: int,
) -> pd.DataFrame:
    rows = []

    qids = query_df["query_id"].values
    qidx = query_df["query_index"].values
    qsub = query_df["subset"].values
    qtxt = query_df["query_text"].values
    qout = query_df["query_output"].values

    cids = corpus_df["candidate_id"].values
    cpos = corpus_df["candidate_pos"].values
    csub = corpus_df["candidate_subset"].values
    cques = corpus_df["candidate_question"].values
    cout = corpus_df["candidate_output"].values

    n_q = len(query_df)
    for qi in range(n_q):
        inds = candidate_indices[qi]
        vals = candidate_scores[qi]
        k = min(topk, len(inds))
        for rank in range(k):
            ci = int(inds[rank])
            rows.append({
                "query_id": qids[qi],
                "query_index": int(qidx[qi]),
                "subset": qsub[qi],
                "query_text": qtxt[qi],
                "query_output": qout[qi],
                "candidate_id": cids[ci],
                "candidate_pos": int(cpos[ci]),
                "candidate_subset": csub[ci],
                "candidate_question": cques[ci],
                "candidate_output": cout[ci],
                "source_retriever": source_name,
                "source_rank": int(rank + 1),
                "raw_score": float(vals[rank]),
            })
    return pd.DataFrame(rows)


def topk_from_sparse_sim(sim: sparse.csr_matrix, topk: int, n_corpus: int) -> Tuple[np.ndarray, np.ndarray]:
    idx_rows = []
    val_rows = []
    fallback = np.arange(min(topk, n_corpus), dtype=np.int64)
    fallback_scores = np.zeros(len(fallback), dtype=np.float32)
    for i in range(sim.shape[0]):
        row = sim.getrow(i)
        if row.nnz == 0:
            idx_rows.append(fallback)
            val_rows.append(fallback_scores)
            continue
        data = row.data.astype(np.float32)
        inds = row.indices.astype(np.int64)
        k = min(topk, len(data))
        order = np.argpartition(-data, k - 1)[:k]
        order = order[np.argsort(-data[order])]
        idx_rows.append(inds[order])
        val_rows.append(data[order])

    max_len = max(len(x) for x in idx_rows) if idx_rows else 0
    idx_mat = np.zeros((len(idx_rows), max_len), dtype=np.int64)
    val_mat = np.zeros((len(idx_rows), max_len), dtype=np.float32)
    for i, (idx, vals) in enumerate(zip(idx_rows, val_rows)):
        idx_mat[i, :len(idx)] = idx
        val_mat[i, :len(vals)] = vals
        if len(idx) < max_len and len(idx) > 0:
            idx_mat[i, len(idx):] = idx[-1]
    return idx_mat, val_mat


def tfidf_pool(query_df: pd.DataFrame, corpus_df: pd.DataFrame, ngram: Tuple[int, int], source_base: str, topk: int) -> pd.DataFrame:
    all_parts = []
    for subset in cfg.weak_subsets:
        qsub = query_df[query_df["subset"].eq(subset)].reset_index(drop=True)
        if qsub.empty:
            continue
        for scope in target_scopes_for_subset(subset):
            csub = corpus_df[corpus_df["candidate_subset"].eq(scope)].reset_index(drop=True)
            if csub.empty:
                continue
            log(f"[TFIDF] {source_base} query={subset} corpus={scope} q={len(qsub)} c={len(csub)} ngram={ngram}")
            vect = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=ngram,
                min_df=1,
                dtype=np.float32,
                sublinear_tf=True,
                norm="l2",
            )
            Xc = vect.fit_transform(csub["candidate_question"].fillna("").astype(str))
            Xq = vect.transform(qsub["query_text"].fillna("").astype(str))
            sim = (Xq @ Xc.T).tocsr()
            inds, vals = topk_from_sparse_sim(sim, topk, len(csub))
            all_parts.append(make_pool_rows(qsub, csub, inds, vals, f"{source_base}__q{subset}__c{scope}", topk))
            del vect, Xc, Xq, sim, inds, vals
            gc.collect()
    return pd.concat(all_parts, ignore_index=True) if all_parts else pd.DataFrame()


def bm25_pool(query_df: pd.DataFrame, corpus_df: pd.DataFrame, topk: int) -> pd.DataFrame:
    if BM25Okapi is None:
        log("[BM25] rank_bm25 unavailable; skipping")
        return pd.DataFrame()
    all_parts = []
    for subset in cfg.weak_subsets:
        qsub = query_df[query_df["subset"].eq(subset)].reset_index(drop=True)
        if qsub.empty:
            continue
        for scope in target_scopes_for_subset(subset):
            csub = corpus_df[corpus_df["candidate_subset"].eq(scope)].reset_index(drop=True)
            if csub.empty:
                continue
            log(f"[BM25] query={subset} corpus={scope} q={len(qsub)} c={len(csub)}")
            tokenized = [simple_tokenize(x) for x in csub["candidate_question"].fillna("").astype(str)]
            bm25 = BM25Okapi(tokenized)
            idx_rows = []
            val_rows = []
            for q in qsub["query_text"].fillna("").astype(str):
                scores = np.asarray(bm25.get_scores(simple_tokenize(q)), dtype=np.float32)
                k = min(topk, len(scores))
                if k == 0:
                    idx_rows.append(np.array([0], dtype=np.int64))
                    val_rows.append(np.array([0.0], dtype=np.float32))
                    continue
                inds = np.argpartition(-scores, k - 1)[:k]
                inds = inds[np.argsort(-scores[inds])]
                idx_rows.append(inds.astype(np.int64))
                val_rows.append(scores[inds].astype(np.float32))
            max_len = max(len(x) for x in idx_rows)
            idx_mat = np.zeros((len(idx_rows), max_len), dtype=np.int64)
            val_mat = np.zeros((len(idx_rows), max_len), dtype=np.float32)
            for i, (idx, vals) in enumerate(zip(idx_rows, val_rows)):
                idx_mat[i, :len(idx)] = idx
                val_mat[i, :len(vals)] = vals
                if len(idx) < max_len and len(idx) > 0:
                    idx_mat[i, len(idx):] = idx[-1]
            all_parts.append(make_pool_rows(qsub, csub, idx_mat, val_mat, f"v6_bm25__q{subset}__c{scope}", topk))
            del tokenized, bm25, idx_mat, val_mat
            gc.collect()
    return pd.concat(all_parts, ignore_index=True) if all_parts else pd.DataFrame()


def st_encode(model_name: str, texts: Sequence[str], is_query: bool, batch_size: int, max_seq_length: int) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    import torch

    device = detect_device()
    log(f"[ENCODE] {model_name} n={len(texts)} query={is_query} device={device}")
    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_seq_length

    # Safe fp16 on CUDA for 8GB cards.
    if device == "cuda":
        try:
            model[0].auto_model.half()
        except Exception:
            pass

    lower = model_name.lower()
    prefix = ""
    if "e5" in lower:
        prefix = "query: " if is_query else "passage: "

    arr = model.encode(
        [prefix + normalize_text(x) for x in texts],
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return arr


def dense_pool_st(query_df: pd.DataFrame, corpus_df: pd.DataFrame, model_name: str, source_base: str, topk: int) -> pd.DataFrame:
    all_parts = []
    for subset in cfg.weak_subsets:
        qsub = query_df[query_df["subset"].eq(subset)].reset_index(drop=True)
        if qsub.empty:
            continue
        qemb = st_encode(model_name, qsub["query_text"].tolist(), True, cfg.st_batch_size, cfg.max_seq_length)
        for scope in target_scopes_for_subset(subset):
            csub = corpus_df[corpus_df["candidate_subset"].eq(scope)].reset_index(drop=True)
            if csub.empty:
                continue
            log(f"[DENSE] {source_base} query={subset} corpus={scope} q={len(qsub)} c={len(csub)}")
            cemb = st_encode(model_name, csub["candidate_question"].tolist(), False, cfg.st_batch_size, cfg.max_seq_length)
            sim = qemb @ cemb.T
            k = min(topk, sim.shape[1])
            inds = np.argpartition(-sim, k - 1, axis=1)[:, :k]
            vals = np.take_along_axis(sim, inds, axis=1)
            order = np.argsort(-vals, axis=1)
            inds = np.take_along_axis(inds, order, axis=1).astype(np.int64)
            vals = np.take_along_axis(vals, order, axis=1).astype(np.float32)
            all_parts.append(make_pool_rows(qsub, csub, inds, vals, f"{source_base}__q{subset}__c{scope}", topk))
            del cemb, sim, inds, vals
            gc.collect()
        del qemb
        gc.collect()
    return pd.concat(all_parts, ignore_index=True) if all_parts else pd.DataFrame()


def bge_m3_pool(query_df: pd.DataFrame, corpus_df: pd.DataFrame, topk: int) -> pd.DataFrame:
    try:
        from FlagEmbedding import BGEM3FlagModel
    except Exception as e:
        log("[BGE-M3] FlagEmbedding unavailable; skipping", e)
        return pd.DataFrame()
    import torch

    device = detect_device()
    log(f"[BGE-M3] device={device}")
    if device != "cuda":
        log("[BGE-M3] CUDA unavailable; skipping to avoid very slow CPU run")
        return pd.DataFrame()

    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True, device="cuda")
    all_parts = []
    for subset in cfg.weak_subsets:
        qsub = query_df[query_df["subset"].eq(subset)].reset_index(drop=True)
        if qsub.empty:
            continue
        log(f"[BGE-M3] encode queries {subset} n={len(qsub)}")
        qout = model.encode(
            qsub["query_text"].fillna("").astype(str).tolist(),
            batch_size=cfg.bge_batch_size,
            max_length=cfg.max_seq_length,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        qemb = np.asarray(qout["dense_vecs"], dtype=np.float32)
        qemb /= np.maximum(np.linalg.norm(qemb, axis=1, keepdims=True), 1e-12)

        for scope in target_scopes_for_subset(subset):
            csub = corpus_df[corpus_df["candidate_subset"].eq(scope)].reset_index(drop=True)
            if csub.empty:
                continue
            log(f"[BGE-M3] query={subset} corpus={scope} q={len(qsub)} c={len(csub)}")
            cout = model.encode(
                csub["candidate_question"].fillna("").astype(str).tolist(),
                batch_size=cfg.bge_batch_size,
                max_length=cfg.max_seq_length,
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )
            cemb = np.asarray(cout["dense_vecs"], dtype=np.float32)
            cemb /= np.maximum(np.linalg.norm(cemb, axis=1, keepdims=True), 1e-12)
            sim = qemb @ cemb.T
            k = min(topk, sim.shape[1])
            inds = np.argpartition(-sim, k - 1, axis=1)[:, :k]
            vals = np.take_along_axis(sim, inds, axis=1)
            order = np.argsort(-vals, axis=1)
            inds = np.take_along_axis(inds, order, axis=1).astype(np.int64)
            vals = np.take_along_axis(vals, order, axis=1).astype(np.float32)
            all_parts.append(make_pool_rows(qsub, csub, inds, vals, f"v6_bge_m3_dense__q{subset}__c{scope}", topk))
            del cemb, cout, sim, inds, vals
            gc.collect()
            torch.cuda.empty_cache()
        del qemb, qout
        gc.collect()
        torch.cuda.empty_cache()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return pd.concat(all_parts, ignore_index=True) if all_parts else pd.DataFrame()


def bridge_pool_from_long(long_pool: pd.DataFrame, corpus_df: pd.DataFrame, top_bridge: int) -> pd.DataFrame:
    if long_pool.empty:
        return pd.DataFrame()
    bridge_specs = {"Aka_Gha": "Eng_Gha", "Amh_Eth": "Eng_Eth"}
    bridge_rows = []
    for target_subset, eng_subset in bridge_specs.items():
        pivots = long_pool[(long_pool["subset"].eq(target_subset)) & (long_pool["candidate_subset"].eq(eng_subset))].copy()
        if pivots.empty:
            continue
        pivots = (
            pivots.sort_values(["query_id", "source_rank", "raw_score"], ascending=[True, True, False])
                  .groupby("query_id", group_keys=False)
                  .head(top_bridge)
                  .reset_index(drop=True)
        )
        target_corpus = corpus_df[corpus_df["candidate_subset"].eq(target_subset)].reset_index(drop=True)
        if target_corpus.empty:
            continue
        log(f"[BRIDGE] {target_subset} via {eng_subset}: pivots={len(pivots)} target_corpus={len(target_corpus)}")
        vect = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, dtype=np.float32, sublinear_tf=True, norm="l2")
        Xc = vect.fit_transform(target_corpus["candidate_question"].fillna("").astype(str))
        Xp = vect.transform(pivots["candidate_question"].fillna("").astype(str))
        sim = (Xp @ Xc.T).tocsr()
        cids = target_corpus["candidate_id"].values
        cpos = target_corpus["candidate_pos"].values
        csubs = target_corpus["candidate_subset"].values
        cqs = target_corpus["candidate_question"].values
        couts = target_corpus["candidate_output"].values
        for i in range(sim.shape[0]):
            row = sim.getrow(i)
            if row.nnz == 0:
                continue
            data = row.data.astype(np.float32)
            inds0 = row.indices.astype(np.int64)
            k = min(20, len(data))
            order = np.argpartition(-data, k - 1)[:k]
            order = order[np.argsort(-data[order])]
            base = pivots.iloc[i]
            for rank, oi in enumerate(order, 1):
                ci = int(inds0[oi])
                bridge_rows.append({
                    "query_id": base["query_id"],
                    "query_index": int(base["query_index"]),
                    "subset": base["subset"],
                    "query_text": base["query_text"],
                    "query_output": base.get("query_output", ""),
                    "candidate_id": cids[ci],
                    "candidate_pos": int(cpos[ci]),
                    "candidate_subset": csubs[ci],
                    "candidate_question": cqs[ci],
                    "candidate_output": couts[ci],
                    "source_retriever": f"v6_bridge_{target_subset}_via_{eng_subset}",
                    "source_rank": rank,
                    "raw_score": float(data[oi]),
                })
        del vect, Xc, Xp, sim
        gc.collect()
    return pd.DataFrame(bridge_rows)


def build_targeted_pool(query_df: pd.DataFrame, corpus_df: pd.DataFrame) -> pd.DataFrame:
    parts: List[pd.DataFrame] = []
    if cfg.run_tfidf:
        parts.append(checkpoint_df("valid_tfidf_24", lambda: tfidf_pool(query_df, corpus_df, (2, 4), "v6_tfidf_24", cfg.topk_lexical)))
        parts.append(checkpoint_df("valid_tfidf_35", lambda: tfidf_pool(query_df, corpus_df, (3, 5), "v6_tfidf_35", cfg.topk_lexical)))
        parts.append(checkpoint_df("valid_tfidf_25", lambda: tfidf_pool(query_df, corpus_df, (2, 5), "v6_tfidf_25", cfg.topk_lexical)))
    if cfg.run_bm25:
        parts.append(checkpoint_df("valid_bm25", lambda: bm25_pool(query_df, corpus_df, cfg.topk_lexical)))
    if cfg.run_e5:
        parts.append(checkpoint_df("valid_e5_large", lambda: dense_pool_st(query_df, corpus_df, "intfloat/multilingual-e5-large", "v6_e5_large", cfg.topk_dense)))
    if cfg.run_afrie5:
        parts.append(checkpoint_df("valid_afrie5", lambda: dense_pool_st(query_df, corpus_df, "McGill-NLP/AfriE5-Large-instruct", "v6_afrie5", cfg.topk_dense)))
    if cfg.run_bge_m3:
        parts.append(checkpoint_df("valid_bge_m3_dense", lambda: bge_m3_pool(query_df, corpus_df, cfg.topk_dense)))

    long_pool = pd.concat([p for p in parts if p is not None and not p.empty], ignore_index=True)
    log("[POOL] base", long_pool.shape, "sources", long_pool["source_retriever"].nunique() if not long_pool.empty else 0)

    if cfg.run_bridge:
        bridge = checkpoint_df("valid_bridge", lambda: bridge_pool_from_long(long_pool, corpus_df, cfg.topk_bridge))
        if not bridge.empty:
            long_pool = pd.concat([long_pool, bridge], ignore_index=True)

    log("[POOL] final", long_pool.shape, "sources", long_pool["source_retriever"].nunique() if not long_pool.empty else 0)
    return long_pool


# ============================================================
# Merge, label, evaluate
# ============================================================

def pretrim_part_for_safe_merge(name: str) -> pd.DataFrame:
    """Load one already-built component parquet and aggressively pre-trim it.

    This avoids the 10M-row string-heavy groupby that can crash with ArrowMemoryError.
    It keeps top N rows per (query_id, source_retriever), preserving diversity across
    scopes/retrievers while keeping RAM manageable.
    """
    path = cfg.work_dir / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing required V6 checkpoint: {path}")

    log(f"[SAFE LOAD] {path.name}")
    df = pd.read_parquet(path)
    if df.empty:
        return df

    needed = [
        "query_id", "query_index", "subset", "query_text", "query_output",
        "candidate_id", "candidate_pos", "candidate_subset",
        "candidate_question", "candidate_output", "source_retriever",
        "source_rank", "raw_score",
    ]
    keep = [c for c in needed if c in df.columns]
    df = df[keep].copy()

    # Avoid pyarrow string groupby memory issues on Windows/Pandas/Arrow.
    for c in [
        "query_id", "subset", "query_text", "query_output", "candidate_id",
        "candidate_subset", "candidate_question", "candidate_output", "source_retriever",
    ]:
        if c in df.columns:
            df[c] = df[c].astype("object")

    df["source_rank"] = pd.to_numeric(df["source_rank"], errors="coerce").fillna(10**9).astype(np.int32)
    df["raw_score"] = pd.to_numeric(df["raw_score"], errors="coerce").fillna(0).astype(np.float32)

    topn = cfg.bridge_top_per_query_for_merge if "bridge" in name else cfg.source_top_per_query_for_merge
    before = len(df)
    df = (
        df.sort_values(["query_id", "source_retriever", "source_rank", "raw_score"], ascending=[True, True, True, False])
          .groupby(["query_id", "source_retriever"], group_keys=False, sort=False)
          .head(topn)
          .reset_index(drop=True)
    )
    log(f"[SAFE LOAD] {name}: {before:,} -> {len(df):,} rows using top{topn}/query/source")
    gc.collect()
    return df


def build_safe_long_pool_from_parts() -> pd.DataFrame:
    """Build a pre-trimmed long pool from component checkpoints, not from valid_long_pool.parquet."""
    part_names = [
        "valid_tfidf_24",
        "valid_tfidf_35",
        "valid_tfidf_25",
        "valid_bm25",
        "valid_e5_large",
        "valid_afrie5",
        "valid_bge_m3_dense",
        "valid_bridge",
    ]
    parts = []
    for name in part_names:
        path = cfg.work_dir / f"{name}.parquet"
        if path.exists():
            parts.append(pretrim_part_for_safe_merge(name))
        else:
            log(f"[SAFE LOAD][skip missing] {path.name}")

    if not parts:
        raise RuntimeError("No V6 component checkpoint found. Run 02_build_v6_weak_valid.py first.")

    long_pool = pd.concat([p for p in parts if p is not None and not p.empty], ignore_index=True)
    del parts
    gc.collect()
    log("[SAFE POOL] pretrimmed", long_pool.shape, "sources", long_pool["source_retriever"].nunique())
    return long_pool


def merge_pool(long_pool: pd.DataFrame) -> pd.DataFrame:
    """Memory-safe merge for V6 candidate pool.

    The original merge did a 10M-row groupby with string first aggregations and crashed
    with pyarrow.lib.ArrowMemoryError. This version:
      1) expects an already pre-trimmed long_pool,
      2) uses drop_duplicates for string metadata,
      3) uses numeric-only groupbys for ranks/scores,
      4) pivots per-source scores after trimming.
    """
    if long_pool.empty:
        return long_pool

    t0 = timer()
    keys = ["query_id", "candidate_id"]
    first_cols = [
        "query_index", "subset", "query_text", "query_output", "candidate_pos",
        "candidate_subset", "candidate_question", "candidate_output",
    ]
    first_cols = [c for c in first_cols if c in long_pool.columns]

    # Make dtypes compact and avoid Arrow string extension arrays.
    for c in keys + first_cols + ["source_retriever"]:
        if c in long_pool.columns:
            long_pool[c] = long_pool[c].astype("object")
    long_pool["source_rank"] = pd.to_numeric(long_pool["source_rank"], errors="coerce").fillna(10**9).astype(np.int32)
    long_pool["raw_score"] = pd.to_numeric(long_pool["raw_score"], errors="coerce").fillna(0).astype(np.float32)
    long_pool["retriever_family"] = long_pool["source_retriever"].map(lambda x: str(x).split("__")[0]).astype("object")

    log("[SAFE MERGE] input", long_pool.shape, "sources", long_pool["source_retriever"].nunique())

    # Metadata: no groupby string aggregation.
    meta = (
        long_pool.sort_values(["query_id", "candidate_id", "source_rank", "raw_score"], ascending=[True, True, True, False])
                 [keys + first_cols]
                 .drop_duplicates(keys, keep="first")
                 .reset_index(drop=True)
    )
    log("[SAFE MERGE] meta", meta.shape, elapsed(t0))

    # Numeric/stat aggregation only.
    stats = long_pool.groupby(keys, sort=False).agg(
        min_rank_any=("source_rank", "min"),
        mean_rank_any=("source_rank", "mean"),
        max_rank_any=("source_rank", "max"),
        max_score_any=("raw_score", "max"),
        mean_score_any=("raw_score", "mean"),
        source_count=("source_retriever", "nunique"),
        retriever_family_count=("retriever_family", "nunique"),
    ).reset_index()
    log("[SAFE MERGE] stats", stats.shape, elapsed(t0))

    # Per-source compact rank/score matrices.
    src_rank = long_pool.groupby(keys + ["source_retriever"], sort=False)["source_rank"].min().reset_index()
    rank_wide = src_rank.pivot(index=keys, columns="source_retriever", values="source_rank").astype(np.float32)
    rank_wide.columns = [f"rank__{c}" for c in rank_wide.columns]
    rank_wide = rank_wide.reset_index()
    del src_rank
    gc.collect()
    log("[SAFE MERGE] rank_wide", rank_wide.shape, elapsed(t0))

    src_score = long_pool.groupby(keys + ["source_retriever"], sort=False)["raw_score"].max().reset_index()
    score_wide = src_score.pivot(index=keys, columns="source_retriever", values="raw_score").astype(np.float32)
    score_wide.columns = [f"score__{c}" for c in score_wide.columns]
    score_wide = score_wide.reset_index()
    del src_score
    gc.collect()
    log("[SAFE MERGE] score_wide", score_wide.shape, elapsed(t0))

    base = meta.merge(stats, on=keys, how="left")
    base = base.merge(rank_wide, on=keys, how="left")
    base = base.merge(score_wide, on=keys, how="left")
    del meta, stats, rank_wide, score_wide
    gc.collect()
    log("[SAFE MERGE] joined", base.shape, elapsed(t0))

    # RRF score over all source ranks.
    rank_cols = [c for c in base.columns if c.startswith("rank__")]
    if rank_cols:
        rrf = np.zeros(len(base), dtype=np.float32)
        for c in rank_cols:
            r = base[c].to_numpy(dtype=np.float32, copy=False)
            mask = np.isfinite(r)
            tmp = np.zeros(len(base), dtype=np.float32)
            tmp[mask] = 1.0 / (60.0 + r[mask])
            rrf += tmp
        base["rrf_score"] = rrf
    else:
        base["rrf_score"] = 0.0

    # Dense combo z-score by query.
    for prefix in ["score__v6_e5_large", "score__v6_afrie5", "score__v6_bge_m3_dense"]:
        cols = [c for c in base.columns if c.startswith(prefix)]
        if cols:
            raw_col = prefix.replace("score__", "bestscore__")
            base[raw_col] = base[cols].max(axis=1)
            base[raw_col + "_z"] = base.groupby("query_id")[raw_col].transform(lambda s: (s - s.mean()) / (s.std() + 1e-6))

    zcols = [c for c in base.columns if c.endswith("_z") and c.startswith("bestscore__")]
    if zcols:
        base["dense_combo_z"] = base[zcols].mean(axis=1).fillna(-999).astype(np.float32)
    else:
        base["dense_combo_z"] = np.float32(-999.0)

    # Final trim candidates per query.
    before = len(base)
    base = (
        base.sort_values(
            ["query_id", "source_count", "retriever_family_count", "rrf_score", "min_rank_any"],
            ascending=[True, False, False, False, True],
        )
        .groupby("query_id", group_keys=False, sort=False)
        .head(cfg.max_candidates_per_query)
        .reset_index(drop=True)
    )
    log(f"[SAFE MERGE] {before:,} -> {len(base):,} after top {cfg.max_candidates_per_query}/query", elapsed(t0))
    return base

def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    label_path = cfg.work_dir / "valid_merged_labeled_safe.parquet"
    if label_path.exists():
        cached = pd.read_parquet(label_path)
        needed = {"label_rouge1", "label_rougeL", "label_avg"}
        if needed.issubset(cached.columns) and len(cached) == len(df):
            log("[LABELS] loaded cached labels")
            return cached

    r1s, rls, avgs = [], [], []
    t0 = timer()
    n = len(df)
    log(f"[LABELS] computing ROUGE for {n:,} pairs")
    for i, (pred, ref) in enumerate(zip(df["candidate_output"].fillna(""), df["query_output"].fillna("")), 1):
        r1, rl, avg = rouge_pair(pred, ref)
        r1s.append(r1); rls.append(rl); avgs.append(avg)
        if i % 100000 == 0:
            log(f"[LABELS] {i:,}/{n:,} {elapsed(t0)}")
    df = df.copy()
    df["label_rouge1"] = np.asarray(r1s, dtype=np.float32)
    df["label_rougeL"] = np.asarray(rls, dtype=np.float32)
    df["label_avg"] = np.asarray(avgs, dtype=np.float32)
    save_df(df, label_path)
    return df


def top_by_score(df: pd.DataFrame, score_col: str, ascending: bool = False) -> pd.DataFrame:
    tmp = df.copy()
    tmp[score_col] = tmp[score_col].replace([np.inf, -np.inf], np.nan).fillna(-1e9 if not ascending else 1e9)
    return (
        tmp.sort_values(["query_id", score_col, "source_count", "min_rank_any"], ascending=[True, ascending, False, True])
           .groupby("query_id", group_keys=False)
           .head(1)
           .copy()
    )


def eval_top(top: pd.DataFrame, name: str) -> Dict[str, object]:
    return {
        "name": name,
        "n_queries": int(top["query_id"].nunique()),
        "rouge1": float(top["label_rouge1"].mean()),
        "rougeL": float(top["label_rougeL"].mean()),
        "avg": float(top["label_avg"].mean()),
    }


def evaluate(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    rows = []
    tops: Dict[str, pd.DataFrame] = {}

    # Heuristic score columns.
    score_cols = ["source_count", "retriever_family_count", "rrf_score", "max_score_any", "dense_combo_z"]
    if "min_rank_any" in df.columns:
        # lower is better; invert for standard desc selection.
        df = df.copy()
        df["neg_min_rank_any"] = -df["min_rank_any"].astype(float)
        score_cols.append("neg_min_rank_any")

    # Per-source score columns.
    score_cols += [c for c in df.columns if c.startswith("score__")]
    score_cols += [c for c in df.columns if c.startswith("bestscore__") and not c.endswith("_z")]
    score_cols = list(dict.fromkeys([c for c in score_cols if c in df.columns]))

    for col in score_cols:
        top = top_by_score(df, col, ascending=False)
        rows.append(eval_top(top, col))
        tops[col] = top

    results = pd.DataFrame(rows).sort_values("avg", ascending=False).reset_index(drop=True)

    # Best by subset diagnostic from all evaluated score columns.
    best_per_subset = {}
    by_rows = []
    for col, top in tops.items():
        sub_eval = top.groupby("subset").agg(
            n=("query_id", "nunique"),
            rouge1=("label_rouge1", "mean"),
            rougeL=("label_rougeL", "mean"),
            avg=("label_avg", "mean"),
        ).reset_index()
        sub_eval["model"] = col
        by_rows.append(sub_eval)
        for _, r in sub_eval.iterrows():
            s = r["subset"]
            if s not in best_per_subset or float(r["avg"]) > best_per_subset[s]["avg"]:
                best_per_subset[s] = {"model": col, "avg": float(r["avg"]), "rouge1": float(r["rouge1"]), "rougeL": float(r["rougeL"]), "n": int(r["n"])}

    by_subset = pd.concat(by_rows, ignore_index=True) if by_rows else pd.DataFrame()
    by_subset = by_subset.sort_values(["subset", "avg"], ascending=[True, False])

    # Build hybrid-best-by-subset selector.
    hybrid_parts = []
    for s, info in best_per_subset.items():
        col = info["model"]
        part = top_by_score(df[df["subset"].eq(s)], col, ascending=False)
        hybrid_parts.append(part)
    if hybrid_parts:
        hybrid = pd.concat(hybrid_parts, ignore_index=True)
        hybrid_row = eval_top(hybrid, "HYBRID_best_by_subset_oracle_selector_diagnostic")
        results = pd.concat([results, pd.DataFrame([hybrid_row])], ignore_index=True).sort_values("avg", ascending=False).reset_index(drop=True)
    else:
        hybrid = pd.DataFrame()

    # Oracles.
    oracle = df.groupby("query_id")[["label_rouge1", "label_rougeL", "label_avg"]].max().mean().to_dict()
    oracle_by_subset = df.groupby("subset").apply(lambda g: pd.Series({
        "n_queries": g["query_id"].nunique(),
        "oracle_avg": g.groupby("query_id")["label_avg"].max().mean(),
        "oracle_r1": g.groupby("query_id")["label_rouge1"].max().mean(),
        "oracle_rl": g.groupby("query_id")["label_rougeL"].max().mean(),
    })).reset_index()

    # Gate vs previous weak proxy.
    weights = df.groupby("subset")["query_id"].nunique().to_dict()
    baseline_weighted = 0.0
    total = 0
    for s, n in weights.items():
        if s in cfg.baseline_proxy_avg_by_subset:
            baseline_weighted += n * cfg.baseline_proxy_avg_by_subset[s]
            total += n
    baseline_weighted = baseline_weighted / max(total, 1)
    best_global = float(results.iloc[0]["avg"]) if len(results) else 0.0
    hybrid_avg = float(results[results["name"].eq("HYBRID_best_by_subset_oracle_selector_diagnostic")]["avg"].iloc[0]) if "HYBRID_best_by_subset_oracle_selector_diagnostic" in set(results["name"]) else best_global

    gate = {
        "baseline_proxy_weighted_avg": baseline_weighted,
        "best_single_selector_avg": best_global,
        "hybrid_diagnostic_avg": hybrid_avg,
        "oracle_avg": float(oracle.get("label_avg", 0.0)),
        "oracle_rouge1": float(oracle.get("label_rouge1", 0.0)),
        "oracle_rougeL": float(oracle.get("label_rougeL", 0.0)),
        "best_per_subset": best_per_subset,
        "safe_to_build_test_suggestion": bool(hybrid_avg >= baseline_weighted + 0.025),
        "note": "This is validation-only. Do not submit until test builder is explicitly created after review.",
    }

    save_df(results, cfg.work_dir / "v6_weak_valid_results.csv")
    save_df(by_subset, cfg.work_dir / "v6_weak_valid_by_subset.csv")
    save_df(oracle_by_subset, cfg.work_dir / "v6_weak_valid_oracle_by_subset.csv")
    if not hybrid.empty:
        save_df(hybrid[["query_id", "subset", "candidate_id", "candidate_output", "label_rouge1", "label_rougeL", "label_avg"]], cfg.work_dir / "v6_weak_valid_hybrid_top.csv")
    with open(cfg.work_dir / "v6_gate_summary.json", "w", encoding="utf-8") as f:
        json.dump(gate, f, ensure_ascii=False, indent=2)

    return results, by_subset, gate


# ============================================================
# Main
# ============================================================

def main() -> None:
    log("=" * 80)
    log("V6 Targeted Booster — weak validation only")
    log("ROOT:", cfg.root)
    log("WORK:", cfg.work_dir)
    log("DEVICE:", detect_device())
    log("Weak subsets:", cfg.weak_subsets)
    log("=" * 80)

    train, val, test, sample = load_data()
    valid_query = prepare_query_df(val, is_test=False)
    valid_query = valid_query[valid_query["subset"].isin(cfg.weak_subsets)].reset_index(drop=True)
    corpus = prepare_corpus_df(train)

    log("valid_query", valid_query.shape, valid_query["subset"].value_counts().to_dict())
    log("corpus", corpus.shape, corpus["candidate_subset"].value_counts().to_dict())
    log("target scopes", {s: target_scopes_for_subset(s) for s in cfg.weak_subsets})

    # Memory-safe mode: use component checkpoints already built by the previous run.
    # This avoids loading/merging the 10M-row valid_long_pool.parquet directly.
    long_pool = checkpoint_df("valid_long_pool_pretrim_safe", build_safe_long_pool_from_parts)
    if long_pool.empty:
        raise RuntimeError("No candidate pool built.")

    merged = checkpoint_df("valid_merged_unlabeled_safe", lambda: merge_pool(long_pool))
    merged = add_labels(merged)

    log("merged labeled", merged.shape)
    log("queries", merged["query_id"].nunique())
    log("sources", long_pool["source_retriever"].nunique())

    oracle_global = merged.groupby("query_id")[["label_rouge1", "label_rougeL", "label_avg"]].max().mean()
    log("\n=== V6 WEAK ORACLE GLOBAL ===")
    log(oracle_global)

    oracle_by_subset = merged.groupby("subset").apply(lambda g: pd.Series({
        "n_queries": g["query_id"].nunique(),
        "oracle_avg": g.groupby("query_id")["label_avg"].max().mean(),
        "oracle_r1": g.groupby("query_id")["label_rouge1"].max().mean(),
        "oracle_rl": g.groupby("query_id")["label_rougeL"].max().mean(),
    })).sort_values("oracle_avg", ascending=False)
    log("\n=== V6 WEAK ORACLE BY SUBSET ===")
    log(oracle_by_subset)

    results, by_subset, gate = evaluate(merged)

    log("\n=== V6 WEAK VALID RESULTS TOP 30 ===")
    log(results.head(30).to_string(index=False))

    log("\n=== V6 WEAK BY SUBSET TOP MODELS ===")
    log(by_subset.groupby("subset").head(10).to_string(index=False))

    log("\n=== GATE SUMMARY ===")
    log(json.dumps(gate, indent=2, ensure_ascii=False))

    if gate["safe_to_build_test_suggestion"]:
        log("\nPOTENTIAL: validation suggests a targeted test builder may be worth creating.")
    else:
        log("\nNO-GO: do not build/submit a V6 test file yet.")

    log("\nSaved outputs in:", cfg.work_dir)


if __name__ == "__main__":
    main()
