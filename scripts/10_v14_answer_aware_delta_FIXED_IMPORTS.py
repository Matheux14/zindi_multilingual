# -*- coding: utf-8 -*-
from pathlib import Path
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_MODULE_LOADING"] = "LAZY"
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"

print("[boot] before torch import", flush=True)
import torch
print("[boot] torch imported", torch.__version__, "cuda=", torch.cuda.is_available(), flush=True)

import json
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

ROOT = Path(".")
V9_PATH = ROOT / "work/v9_candidate_weak/FINAL_REVIEWED_v9_manual_clean_rouge_only_NO_BOM.csv"
V13_DIR = ROOT / "work/v13_cross_encoder_rerank"
OUT_DIR = ROOT / "work/v14_answer_aware_delta"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# V13_ALL_RERANKED_PAIRS contient déjà les candidates préfiltrées + scores question-question.
pairs_path = V13_DIR / "V13_ALL_RERANKED_PAIRS.csv"
pairs = pd.read_csv(pairs_path)
v9 = pd.read_csv(V9_PATH)

print("pairs:", pairs.shape)
print("v9:", v9.shape)

# On garde uniquement même subset, pas de mismatch, et candidates raisonnables.
x = pairs.copy()
x = x[x["subset"].astype(str).eq(x["candidate_subset"].astype(str))]
x = x[x["topic_mismatch"].fillna(0).astype(int).eq(0)]
x = x[x["n_views"].fillna(0).astype(float) >= 3]
x = x[x["seq_ratio"].fillna(0).astype(float) >= 0.55]
x = x[x["char4_jaccard"].fillna(0).astype(float) >= 0.30]
x = x[x["anchor_cont"].fillna(0).astype(float) >= 0.35]

# Si concept détecté, il doit être conservé.
x = x[
    (x["concept_n"].fillna(0).astype(float).eq(0)) |
    (x["concept_recall_any"].fillna(0).astype(float) >= 0.50)
].copy()

# Ajouter réponse V9 courante.
v9_map = v9.set_index("ID")
x["v9_answer"] = x["query_id"].astype(str).map(v9_map["TargetRLF1"].astype(str))

# Retirer candidates identiques à V9.
x = x[x["candidate_answer"].astype(str) != x["v9_answer"].astype(str)].copy()

print("filtered candidate pairs:", x.shape)
print("queries:", x["query_id"].nunique())
print("by subset:", x["subset"].value_counts().to_dict())
print("by source:", x["candidate_source"].value_counts().to_dict())

model_name = "BAAI/bge-reranker-v2-m3"
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)
print("loading:", model_name)

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    trust_remote_code=True,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
)
model.to(device)
model.eval()

def score_pair_list(pairs_list, batch_size=8, max_length=384):
    scores = []
    with torch.no_grad():
        for start in range(0, len(pairs_list), batch_size):
            batch = pairs_list[start:start+batch_size]
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt"
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                logits = model(**inputs).logits.view(-1)

            scores.extend(logits.detach().float().cpu().numpy().tolist())

            if start % 400 == 0:
                print(f"scored {start+len(batch):,}/{len(pairs_list):,}", flush=True)
    return scores

# Score candidate answer.
candidate_pairs = list(zip(x["query_input"].astype(str), x["candidate_answer"].astype(str)))
x["candidate_answer_score"] = score_pair_list(candidate_pairs, batch_size=8, max_length=384)

# Score V9 answer une seule fois par query_id.
unique_q = (
    x[["query_id", "query_input", "v9_answer"]]
    .drop_duplicates("query_id")
    .reset_index(drop=True)
)

v9_pairs = list(zip(unique_q["query_input"].astype(str), unique_q["v9_answer"].astype(str)))
unique_q["v9_answer_score"] = score_pair_list(v9_pairs, batch_size=8, max_length=384)

score_map = dict(zip(unique_q["query_id"].astype(str), unique_q["v9_answer_score"]))
x["v9_answer_score"] = x["query_id"].astype(str).map(score_map)

x["answer_delta"] = x["candidate_answer_score"] - x["v9_answer_score"]

# Score final : delta réponse + sécurité question-question.
x["v14_score"] = (
    1.00 * x["answer_delta"].astype(float)
    + 0.18 * x["bge_rerank_score"].astype(float)
    + 0.80 * x["seq_ratio"].astype(float)
    + 0.55 * x["char4_jaccard"].astype(float)
    + 0.45 * x["anchor_cont"].astype(float)
    + 0.15 * (x["candidate_source"].astype(str).eq("Val")).astype(float)
)

# Meilleure candidate par ID.
best = (
    x.sort_values(["query_id", "v14_score", "answer_delta"], ascending=[True, False, False])
    .groupby("query_id", group_keys=False)
    .head(1)
    .reset_index(drop=True)
)

def tier(r):
    d = float(r["answer_delta"])
    ans = float(r["candidate_answer_score"])
    seq = float(r["seq_ratio"])
    c4 = float(r["char4_jaccard"])
    anc = float(r["anchor_cont"])

    if d >= 1.00 and ans >= 8.0 and seq >= 0.76 and c4 >= 0.45 and anc >= 0.55:
        return "V14_A_PLUS_DELTA"
    if d >= 0.65 and ans >= 7.5 and seq >= 0.72 and c4 >= 0.42:
        return "V14_A_STRONG_DELTA"
    if d >= 0.35 and ans >= 7.0 and seq >= 0.68 and c4 >= 0.38:
        return "V14_B_REVIEW_DELTA"
    return "V14_MANUAL_REVIEW"

best["review_tier"] = best.apply(tier, axis=1)

order = {
    "V14_A_PLUS_DELTA": 0,
    "V14_A_STRONG_DELTA": 1,
    "V14_B_REVIEW_DELTA": 2,
    "V14_MANUAL_REVIEW": 3,
}
best["tier_order"] = best["review_tier"].map(order).fillna(9)

review = best.sort_values(
    ["tier_order", "v14_score", "answer_delta"],
    ascending=[True, False, False]
).reset_index(drop=True)

cols = [
    "review_tier",
    "query_id", "subset", "candidate_source", "candidate_subset",
    "v14_score", "answer_delta", "candidate_answer_score", "v9_answer_score",
    "bge_rerank_score", "pre_score", "consensus_score",
    "n_views", "char4_jaccard", "seq_ratio", "anchor_cont",
    "concept_n", "concept_recall_any", "topic_mismatch",
    "q_concepts", "candidate_concepts_any", "mismatch_reasons",
    "query_input", "candidate_question",
    "v9_answer", "candidate_answer"
]

all_path = OUT_DIR / "V14_ANSWER_AWARE_DELTA_ALL.csv"
review_path = OUT_DIR / "V14_ANSWER_AWARE_DELTA_REVIEW.csv"

x.to_csv(all_path, index=False, encoding="utf-8-sig")
review[cols].to_csv(review_path, index=False, encoding="utf-8-sig")

summary = {
    "filtered_pairs": int(len(x)),
    "review_rows": int(len(review)),
    "tier_counts": review["review_tier"].value_counts().to_dict(),
    "by_subset": review["subset"].value_counts().to_dict(),
    "by_source": review["candidate_source"].value_counts().to_dict(),
    "delta_stats": {
        "max": float(review["answer_delta"].max()),
        "q95": float(review["answer_delta"].quantile(0.95)),
        "q90": float(review["answer_delta"].quantile(0.90)),
        "q75": float(review["answer_delta"].quantile(0.75)),
        "median": float(review["answer_delta"].median()),
    },
    "note": "No submission created. V14 compares candidate answer relevance against current V9 answer relevance."
}

with open(OUT_DIR / "V14_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("\n=== V14 SUMMARY ===")
print(json.dumps(summary, indent=2, ensure_ascii=False))

print("\n=== V14 TIER COUNTS ===")
print(review["review_tier"].value_counts().to_string())

print("\n=== V14 TOP 80 REVIEW ===")
print(review[cols].head(80).to_string(index=False))

print("\nSaved:", review_path)
