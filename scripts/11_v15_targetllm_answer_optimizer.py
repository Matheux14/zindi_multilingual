# -*- coding: utf-8 -*-
r"""
11_v15_targetllm_answer_optimizer.py

V15 — TargetLLM answer-aware optimizer DIAGNOSTIC ONLY.
NO SUBMISSION CREATED.

Inputs:
  work/v13_cross_encoder_rerank/V13_ALL_RERANKED_PAIRS.csv
  work/v9_candidate_weak/FINAL_REVIEWED_v9_manual_clean_rouge_only_NO_BOM.csv

Outputs:
  work/v15_targetllm_optimizer/V15_TARGETLLM_ALL_CANDIDATES_SCORED.csv
  work/v15_targetllm_optimizer/V15_TARGETLLM_REVIEW.csv
  work/v15_targetllm_optimizer/V15_TARGETLLM_STRONG_REVIEW.csv
  work/v15_targetllm_optimizer/V15_summary.json

Run:
  python -u .\scripts\11_v15_targetllm_answer_optimizer.py
"""

from pathlib import Path
import os

# Windows stability: env + torch before pandas/numpy.
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_MODULE_LOADING"] = "LAZY"
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"

print("[boot] before torch import", flush=True)
import torch
print("[boot] torch imported", torch.__version__, "cuda=", torch.cuda.is_available(), flush=True)

import json
import re
import math
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification


ROOT = Path(".")
V9_PATH = ROOT / "work" / "v9_candidate_weak" / "FINAL_REVIEWED_v9_manual_clean_rouge_only_NO_BOM.csv"
V13_DIR = ROOT / "work" / "v13_cross_encoder_rerank"
PAIRS_PATH = V13_DIR / "V13_ALL_RERANKED_PAIRS.csv"
OUT_DIR = ROOT / "work" / "v15_targetllm_optimizer"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "BAAI/bge-reranker-v2-m3"


def norm(x):
    if pd.isna(x):
        return ""
    return " ".join(str(x).replace("\n", " ").replace("\r", " ").split()).strip()


def bad_text(x):
    s = norm(x).lower()
    if len(s) < 20:
        return True
    bad_markers = ["i'm sorry", "as an ai", "cannot provide", "i cannot", "nan", "none", "null"]
    return any(m in s for m in bad_markers)


def make_hash_key(q, a):
    return norm(q)[:700] + "\u241f" + norm(a)[:2000]


def score_pair_list(model, tokenizer, device, pair_list, batch_size=8, max_length=384):
    scores = []
    with torch.no_grad():
        for start in range(0, len(pair_list), batch_size):
            batch = pair_list[start:start + batch_size]
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                logits = model(**inputs).logits.view(-1)
            scores.extend(logits.detach().float().cpu().numpy().tolist())
            if start % 400 == 0:
                print(f"scored {start + len(batch):,}/{len(pair_list):,}", flush=True)
    return scores


def load_inputs():
    if not PAIRS_PATH.exists():
        raise FileNotFoundError(f"Missing {PAIRS_PATH}. Run V13 first.")
    if not V9_PATH.exists():
        raise FileNotFoundError(f"Missing {V9_PATH}. Need V9 champion file.")

    pairs = pd.read_csv(PAIRS_PATH)
    v9 = pd.read_csv(V9_PATH)

    required_pairs = {
        "query_id", "subset", "query_input", "candidate_source", "candidate_subset",
        "candidate_question", "candidate_answer", "bge_rerank_score",
        "seq_ratio", "char4_jaccard", "anchor_cont", "n_views",
        "topic_mismatch", "concept_n", "concept_recall_any",
    }
    missing = sorted(required_pairs - set(pairs.columns))
    if missing:
        raise ValueError(f"V13 pairs file missing columns: {missing}")

    required_v9 = {"ID", "TargetRLF1", "TargetR1F1", "TargetLLM"}
    missing_v9 = sorted(required_v9 - set(v9.columns))
    if missing_v9:
        raise ValueError(f"V9 file missing columns: {missing_v9}")

    return pairs, v9


def build_candidates(pairs, v9):
    x = pairs.copy()

    x = x[x["subset"].astype(str).eq(x["candidate_subset"].astype(str))]
    x = x[x["topic_mismatch"].fillna(0).astype(int).eq(0)]
    x = x[x["n_views"].fillna(0).astype(float) >= 3]
    x = x[x["seq_ratio"].fillna(0).astype(float) >= 0.50]
    x = x[x["char4_jaccard"].fillna(0).astype(float) >= 0.25]
    x = x[x["anchor_cont"].fillna(0).astype(float) >= 0.30]
    x = x[
        (x["concept_n"].fillna(0).astype(float).eq(0)) |
        (x["concept_recall_any"].fillna(0).astype(float) >= 0.50)
    ].copy()

    x["candidate_answer"] = x["candidate_answer"].map(norm)
    x = x[~x["candidate_answer"].map(bad_text)]
    x["candidate_answer_len"] = x["candidate_answer"].str.len()
    x = x[(x["candidate_answer_len"] >= 30) & (x["candidate_answer_len"] <= 1800)].copy()

    base_cols = [
        "query_id", "subset", "query_input", "candidate_source", "candidate_subset",
        "candidate_question", "candidate_answer", "candidate_answer_len",
        "bge_rerank_score", "pre_score", "consensus_score",
        "n_views", "char4_jaccard", "seq_ratio", "anchor_cont",
        "concept_n", "concept_recall_any", "topic_mismatch",
        "q_concepts", "candidate_concepts_any", "mismatch_reasons",
    ]
    for c in base_cols:
        if c not in x.columns:
            x[c] = np.nan
    cand = x[base_cols].copy()
    cand["candidate_kind"] = "retrieval_answer"

    v9_small = v9[["ID", "TargetRLF1", "TargetR1F1", "TargetLLM"]].copy()
    v9_map = v9_small.set_index("ID")

    rows = []
    for _, r in cand[["query_id", "subset", "query_input"]].drop_duplicates("query_id").iterrows():
        qid = str(r["query_id"])
        if qid not in v9_map.index:
            continue
        current_llm = norm(v9_map.loc[qid, "TargetLLM"])
        for col in ["TargetRLF1", "TargetR1F1"]:
            ans = norm(v9_map.loc[qid, col])
            if ans and ans != current_llm and not bad_text(ans) and 30 <= len(ans) <= 1800:
                rows.append({
                    "query_id": qid,
                    "subset": r["subset"],
                    "query_input": r["query_input"],
                    "candidate_source": "V9",
                    "candidate_subset": r["subset"],
                    "candidate_question": f"CURRENT_{col}",
                    "candidate_answer": ans,
                    "candidate_answer_len": len(ans),
                    "bge_rerank_score": np.nan,
                    "pre_score": np.nan,
                    "consensus_score": np.nan,
                    "n_views": np.nan,
                    "char4_jaccard": np.nan,
                    "seq_ratio": np.nan,
                    "anchor_cont": np.nan,
                    "concept_n": np.nan,
                    "concept_recall_any": np.nan,
                    "topic_mismatch": 0,
                    "q_concepts": "",
                    "candidate_concepts_any": "",
                    "mismatch_reasons": "",
                    "candidate_kind": col,
                })

    if rows:
        cand = pd.concat([cand, pd.DataFrame(rows)], ignore_index=True)

    cand["current_targetllm"] = cand["query_id"].astype(str).map(v9_map["TargetLLM"].astype(str)).map(norm)
    cand = cand[cand["candidate_answer"].astype(str) != cand["current_targetllm"].astype(str)].copy()

    cand["dedup_key"] = cand["query_id"].astype(str) + "\u241f" + cand["candidate_answer"].astype(str).str[:500]
    cand = cand.sort_values(
        ["query_id", "bge_rerank_score", "seq_ratio", "char4_jaccard"],
        ascending=[True, False, False, False],
        na_position="last",
    ).drop_duplicates("dedup_key").reset_index(drop=True)

    return cand


def main():
    print("=" * 100)
    print("V15 — TargetLLM answer-aware optimizer — DIAGNOSTIC ONLY")
    print("NO SUBMISSION CREATED")
    print("ROOT:", ROOT.resolve())
    print("OUT :", OUT_DIR.resolve())
    print("=" * 100)

    pairs, v9 = load_inputs()
    print("pairs:", pairs.shape)
    print("v9:", v9.shape)

    cand = build_candidates(pairs, v9)
    print("candidate rows:", cand.shape)
    print("candidate queries:", cand["query_id"].nunique())
    print("by subset:", cand["subset"].value_counts().to_dict())
    print("by candidate_source:", cand["candidate_source"].value_counts().to_dict())
    print("by candidate_kind:", cand["candidate_kind"].value_counts().to_dict())

    if len(cand) == 0:
        print("No candidates after filtering.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    print("loading:", MODEL_NAME)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    model.to(device)
    model.eval()

    cand["score_key"] = [make_hash_key(q, a) for q, a in zip(cand["query_input"], cand["candidate_answer"])]
    unique_cand = cand[["score_key", "query_input", "candidate_answer"]].drop_duplicates("score_key").reset_index(drop=True)
    print("unique candidate answer pairs:", len(unique_cand))
    cand_pairs = list(zip(unique_cand["query_input"].astype(str), unique_cand["candidate_answer"].astype(str)))
    unique_cand["candidate_llm_score"] = score_pair_list(model, tokenizer, device, cand_pairs, batch_size=8, max_length=384)
    cand["candidate_llm_score"] = cand["score_key"].map(dict(zip(unique_cand["score_key"], unique_cand["candidate_llm_score"])))

    unique_base = cand[["query_id", "query_input", "current_targetllm"]].drop_duplicates("query_id").reset_index(drop=True)
    unique_base["base_key"] = [make_hash_key(q, a) for q, a in zip(unique_base["query_input"], unique_base["current_targetllm"])]
    unique_base = unique_base.drop_duplicates("base_key").reset_index(drop=True)
    print("unique current TargetLLM pairs:", len(unique_base))
    base_pairs = list(zip(unique_base["query_input"].astype(str), unique_base["current_targetllm"].astype(str)))
    unique_base["current_targetllm_score"] = score_pair_list(model, tokenizer, device, base_pairs, batch_size=8, max_length=384)

    cand["base_key"] = [make_hash_key(q, a) for q, a in zip(cand["query_input"], cand["current_targetllm"])]
    cand["current_targetllm_score"] = cand["base_key"].map(dict(zip(unique_base["base_key"], unique_base["current_targetllm_score"])))
    cand["targetllm_delta"] = cand["candidate_llm_score"] - cand["current_targetllm_score"]

    cand["length_penalty"] = 0.0
    cand.loc[cand["candidate_answer_len"] > 1200, "length_penalty"] -= 0.50
    cand.loc[cand["candidate_answer_len"] < 80, "length_penalty"] -= 0.20

    for c in ["bge_rerank_score", "seq_ratio", "char4_jaccard", "anchor_cont", "consensus_score"]:
        cand[c] = cand[c].fillna(0.0)

    cand["source_bonus"] = cand["candidate_source"].astype(str).eq("Val").astype(float) * 0.20
    cand["v9_kind_bonus"] = cand["candidate_kind"].astype(str).isin(["TargetRLF1", "TargetR1F1"]).astype(float) * 0.10

    cand["v15_score"] = (
        cand["targetllm_delta"].astype(float)
        + 0.10 * cand["bge_rerank_score"].astype(float)
        + 0.55 * cand["seq_ratio"].astype(float)
        + 0.35 * cand["char4_jaccard"].astype(float)
        + 0.35 * cand["anchor_cont"].astype(float)
        + cand["source_bonus"]
        + cand["v9_kind_bonus"]
        + cand["length_penalty"]
    )

    best = (
        cand.sort_values(["query_id", "v15_score", "targetllm_delta"], ascending=[True, False, False])
        .groupby("query_id", group_keys=False)
        .head(1)
        .reset_index(drop=True)
    )

    def tier(r):
        d = float(r["targetllm_delta"])
        cand_score = float(r["candidate_llm_score"])
        seq = float(r["seq_ratio"])
        c4 = float(r["char4_jaccard"])
        anc = float(r["anchor_cont"])
        kind = str(r["candidate_kind"])
        source = str(r["candidate_source"])
        ans_len = int(r["candidate_answer_len"])
        is_v9_candidate = kind in {"TargetRLF1", "TargetR1F1"}

        if d >= 1.25 and cand_score >= 7.2 and ans_len <= 1400 and (is_v9_candidate or (seq >= 0.72 and c4 >= 0.42 and anc >= 0.50)):
            return "V15_A_PLUS_LLM"
        if d >= 0.80 and cand_score >= 6.8 and ans_len <= 1500 and (is_v9_candidate or (seq >= 0.68 and c4 >= 0.38)):
            return "V15_A_STRONG_LLM"
        if d >= 0.45 and cand_score >= 6.3 and ans_len <= 1600:
            if source == "Val" or is_v9_candidate or (seq >= 0.62 and c4 >= 0.34):
                return "V15_B_REVIEW_LLM"
        return "V15_MANUAL_REVIEW"

    best["review_tier"] = best.apply(tier, axis=1)
    order = {
        "V15_A_PLUS_LLM": 0,
        "V15_A_STRONG_LLM": 1,
        "V15_B_REVIEW_LLM": 2,
        "V15_MANUAL_REVIEW": 3,
    }
    best["tier_order"] = best["review_tier"].map(order).fillna(9)

    review = best.sort_values(["tier_order", "v15_score", "targetllm_delta"], ascending=[True, False, False]).reset_index(drop=True)

    cols = [
        "review_tier",
        "query_id", "subset", "candidate_source", "candidate_kind", "candidate_subset",
        "v15_score", "targetllm_delta", "candidate_llm_score", "current_targetllm_score",
        "bge_rerank_score", "consensus_score",
        "n_views", "char4_jaccard", "seq_ratio", "anchor_cont",
        "concept_n", "concept_recall_any", "topic_mismatch",
        "q_concepts", "candidate_concepts_any", "mismatch_reasons",
        "candidate_answer_len",
        "query_input", "candidate_question",
        "current_targetllm", "candidate_answer",
    ]
    for c in cols:
        if c not in review.columns:
            review[c] = np.nan

    all_path = OUT_DIR / "V15_TARGETLLM_ALL_CANDIDATES_SCORED.csv"
    review_path = OUT_DIR / "V15_TARGETLLM_REVIEW.csv"
    strong_path = OUT_DIR / "V15_TARGETLLM_STRONG_REVIEW.csv"

    cand.to_csv(all_path, index=False, encoding="utf-8-sig")
    review[cols].to_csv(review_path, index=False, encoding="utf-8-sig")
    strong = review[review["review_tier"].isin(["V15_A_PLUS_LLM", "V15_A_STRONG_LLM", "V15_B_REVIEW_LLM"])].copy()
    strong[cols].to_csv(strong_path, index=False, encoding="utf-8-sig")

    summary = {
        "candidate_rows": int(len(cand)),
        "candidate_queries": int(cand["query_id"].nunique()),
        "review_rows": int(len(review)),
        "strong_review_rows": int(len(strong)),
        "tier_counts": review["review_tier"].value_counts().to_dict(),
        "strong_tier_counts": strong["review_tier"].value_counts().to_dict(),
        "by_subset": review["subset"].value_counts().to_dict(),
        "strong_by_subset": strong["subset"].value_counts().to_dict() if len(strong) else {},
        "by_candidate_source": review["candidate_source"].value_counts().to_dict(),
        "strong_by_candidate_source": strong["candidate_source"].value_counts().to_dict() if len(strong) else {},
        "delta_stats": {
            "max": float(review["targetllm_delta"].max()),
            "q95": float(review["targetllm_delta"].quantile(0.95)),
            "q90": float(review["targetllm_delta"].quantile(0.90)),
            "q75": float(review["targetllm_delta"].quantile(0.75)),
            "median": float(review["targetllm_delta"].median()),
        },
        "outputs": {
            "all_scored": str(all_path),
            "review": str(review_path),
            "strong_review": str(strong_path),
        },
        "note": "No submission created. TargetLLM diagnostic only.",
    }

    with open(OUT_DIR / "V15_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== V15 SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    print("\n=== V15 TIER COUNTS ===")
    print(review["review_tier"].value_counts().to_string())

    print("\n=== V15 STRONG REVIEW ===")
    if len(strong):
        print(strong[cols].head(80).to_string(index=False))
    else:
        print("No strong TargetLLM candidates.")

    print("\nSaved:", review_path)


if __name__ == "__main__":
    main()
