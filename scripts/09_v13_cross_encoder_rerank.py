# -*- coding: utf-8 -*-
from pathlib import Path
import os, json, math
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

os.environ["TOKENIZERS_PARALLELISM"] = "false"

ROOT = Path(".")
V9_DIR = ROOT / "work" / "v9_candidate_weak"
V11_DIR = ROOT / "work" / "v11_known_pool_graph"
OUT_DIR = ROOT / "work" / "v13_cross_encoder_rerank"
OUT_DIR.mkdir(parents=True, exist_ok=True)

bank_path = V11_DIR / "v11_known_pool_candidate_bank_features.csv"
v9_replaced_path = V9_DIR / "FINAL_REVIEWED_v9_manual_clean_replaced_rows.csv"
clean9_path = V11_DIR / "V11_CLEAN9_ADDED_ROWS.csv"

bank = pd.read_csv(bank_path)
print("bank:", bank.shape)

used_ids = set()

if v9_replaced_path.exists():
    v9_rep = pd.read_csv(v9_replaced_path)
    used_ids |= set(v9_rep["ID"].astype(str))

if clean9_path.exists():
    c9 = pd.read_csv(clean9_path)
    used_ids |= set(c9["query_id"].astype(str))

print("used ids:", len(used_ids))

x = bank.copy()

# On retire ce qui est déjà dans V9/CLEAN9.
x = x[~x["query_id"].astype(str).isin(used_ids)]

# On garde des candidates raisonnables, mais plus larges que V12.
x = x[x["subset"].astype(str).eq(x["candidate_subset"].astype(str))]
x = x[x["topic_mismatch"].fillna(0).astype(int).eq(0)]
x = x[x["n_views"].fillna(0).astype(float) >= 3]
x = x[x["seq_ratio"].fillna(0).astype(float) >= 0.55]
x = x[x["char4_jaccard"].fillna(0).astype(float) >= 0.30]
x = x[x["anchor_cont"].fillna(0).astype(float) >= 0.35]

# Si un concept est détecté, il doit être au moins partiellement conservé.
x = x[
    (x["concept_n"].fillna(0).astype(float).eq(0)) |
    (x["concept_recall_any"].fillna(0).astype(float) >= 0.50)
].copy()

x["source_bonus"] = (x["candidate_source"].astype(str) == "Val").astype(float)

x["pre_score"] = (
    2.2 * x["seq_ratio"].astype(float)
    + 1.7 * x["char4_jaccard"].astype(float)
    + 1.4 * x["anchor_cont"].astype(float)
    + 0.12 * x["consensus_score"].astype(float)
    + 0.25 * x["n_views"].astype(float)
    + 0.45 * x["source_bonus"].astype(float)
)

# Top 12 candidates par question avant reranker.
pref = (
    x.sort_values(["query_id", "pre_score"], ascending=[True, False])
     .groupby("query_id", group_keys=False)
     .head(12)
     .reset_index(drop=True)
)

print("prefiltered pairs:", pref.shape)
print("queries:", pref["query_id"].nunique())
print("by source:", pref["candidate_source"].value_counts().to_dict())
print("by subset:", pref["subset"].value_counts().to_dict())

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

def score_pairs(df, batch_size=8, max_length=256):
    scores = []
    pairs = list(zip(df["query_input"].astype(str), df["candidate_question"].astype(str)))

    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start+batch_size]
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

            if (start // batch_size) % 50 == 0:
                print(f"scored {start+len(batch):,}/{len(pairs):,}", flush=True)

    return scores

pref["bge_rerank_score"] = score_pairs(pref, batch_size=8, max_length=256)

scored_path = OUT_DIR / "V13_ALL_RERANKED_PAIRS.csv"
pref.to_csv(scored_path, index=False, encoding="utf-8-sig")

best = (
    pref.sort_values(
        ["query_id", "bge_rerank_score", "pre_score"],
        ascending=[True, False, False]
    )
    .groupby("query_id", group_keys=False)
    .head(1)
    .reset_index(drop=True)
)

q90 = best["bge_rerank_score"].quantile(0.90)
q80 = best["bge_rerank_score"].quantile(0.80)
q65 = best["bge_rerank_score"].quantile(0.65)

def tier(r):
    s = float(r["bge_rerank_score"])
    seq = float(r["seq_ratio"])
    c4 = float(r["char4_jaccard"])
    anc = float(r["anchor_cont"])
    src = str(r["candidate_source"])

    if s >= q90 and seq >= 0.82 and c4 >= 0.58 and anc >= 0.65:
        return "V13_A_PLUS"
    if s >= q80 and seq >= 0.76 and c4 >= 0.50 and anc >= 0.55:
        return "V13_A_STRONG"
    if src == "Val" and s >= q80 and seq >= 0.72 and c4 >= 0.45:
        return "V13_VAL_REVIEW"
    if s >= q65 and seq >= 0.70 and c4 >= 0.42:
        return "V13_B_REVIEW"
    return "V13_MANUAL_REVIEW"

best["review_tier"] = best.apply(tier, axis=1)

order = {
    "V13_A_PLUS": 0,
    "V13_A_STRONG": 1,
    "V13_VAL_REVIEW": 2,
    "V13_B_REVIEW": 3,
    "V13_MANUAL_REVIEW": 4,
}
best["tier_order"] = best["review_tier"].map(order).fillna(9)

review = best.sort_values(
    ["tier_order", "bge_rerank_score", "pre_score"],
    ascending=[True, False, False]
).reset_index(drop=True)

cols = [
    "review_tier",
    "query_id", "subset", "candidate_source", "candidate_subset",
    "bge_rerank_score", "pre_score", "consensus_score",
    "n_views", "char4_jaccard", "seq_ratio", "anchor_cont",
    "concept_n", "concept_recall_any", "topic_mismatch",
    "q_concepts", "candidate_concepts_any", "mismatch_reasons",
    "query_input", "candidate_question", "candidate_answer"
]

review_path = OUT_DIR / "V13_CROSS_ENCODER_REVIEW.csv"
review[cols].to_csv(review_path, index=False, encoding="utf-8-sig")

summary = {
    "bank_rows": int(len(bank)),
    "prefiltered_pairs": int(len(pref)),
    "review_rows": int(len(review)),
    "tier_counts": review["review_tier"].value_counts().to_dict(),
    "by_subset": review["subset"].value_counts().to_dict(),
    "by_source": review["candidate_source"].value_counts().to_dict(),
    "score_quantiles": {
        "q90": float(q90),
        "q80": float(q80),
        "q65": float(q65),
    },
    "note": "No submission created. Cross-encoder reranking review only."
}

summary_path = OUT_DIR / "V13_summary.json"
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("\n=== V13 SUMMARY ===")
print(json.dumps(summary, indent=2, ensure_ascii=False))

print("\n=== V13 TIER COUNTS ===")
print(review["review_tier"].value_counts().to_string())

print("\n=== V13 TOP 100 REVIEW ===")
print(review[cols].head(100).to_string(index=False))

print("\nSaved:", review_path)
