# -*- coding: utf-8 -*-
r"""
12_v16_indomain_hard_negative_reranker.py

V16 — In-domain weak-subset supervised reranker.
DIAGNOSTIC ONLY. NO SUBMISSION CREATED.

What it does:
1) Uses V10 validation candidate bank with real Rouge labels.
2) Trains an in-domain cross-encoder regressor on question-answer pairs.
3) Evaluates on a query-level holdout split.
4) Compares:
   - V10 consensus top-1
   - V16 predicted top-1
   - V16 thresholded high-confidence replacements
   - oracle upper bound
5) Scores Test candidates from V11/V13 candidate bank and writes a review file only.

Inputs expected:
  work/v10_canonical_graph/val_candidate_bank.csv
  work/v11_known_pool_graph/v11_known_pool_candidate_bank_features.csv  OR
  work/v13_cross_encoder_rerank/V13_ALL_RERANKED_PAIRS.csv

Outputs:
  work/v16_indomain_reranker/
    V16_val_holdout_scored.csv
    V16_val_holdout_top1.csv
    V16_val_threshold_calibration.csv
    V16_test_scored_candidates.csv
    V16_test_review.csv
    V16_summary.json
    model_head/

Run:
  python -u .\scripts\12_v16_indomain_hard_negative_reranker.py

Faster debug:
  python -u .\scripts\12_v16_indomain_hard_negative_reranker.py --max_train_pairs 2000 --epochs 1
"""

from pathlib import Path
import os

# Critical on Windows: env + torch before pandas/numpy.
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_MODULE_LOADING"] = "LAZY"
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"

print("[boot] before torch import", flush=True)
import torch
print("[boot] torch imported", torch.__version__, "cuda=", torch.cuda.is_available(), flush=True)

import argparse
import json
import math
import random
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup


WEAK_SUBSETS = {"Aka_Gha", "Amh_Eth", "Eng_Gha"}
DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"


def log(*args):
    print(*args, flush=True)


def norm(x):
    if pd.isna(x):
        return ""
    return " ".join(str(x).replace("\n", " ").replace("\r", " ").split()).strip()


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class PairDataset(Dataset):
    def __init__(self, df, tokenizer, max_length=384):
        self.q = df["query_input"].astype(str).tolist()
        self.a = df["candidate_answer"].astype(str).tolist()
        self.y = df["label"].astype(float).tolist()
        self.w = df["sample_weight"].astype(float).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.q)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.q[idx],
            self.a[idx],
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        enc["labels"] = float(self.y[idx])
        enc["sample_weight"] = float(self.w[idx])
        return enc


def collate_fn(batch, tokenizer):
    labels = torch.tensor([b.pop("labels") for b in batch], dtype=torch.float32)
    weights = torch.tensor([b.pop("sample_weight") for b in batch], dtype=torch.float32)
    enc = tokenizer.pad(batch, padding=True, return_tensors="pt")
    enc["labels"] = labels
    enc["sample_weight"] = weights
    return enc


def freeze_for_head_training(model):
    for p in model.parameters():
        p.requires_grad = False

    trainable_keywords = ["classifier", "score", "regressor", "head"]
    any_trainable = False
    for name, p in model.named_parameters():
        if any(k in name.lower() for k in trainable_keywords):
            p.requires_grad = True
            any_trainable = True

    # Fallback: unfreeze last named parameters if classifier is not discoverable.
    if not any_trainable:
        log("[warn] No classifier/head params found by name. Unfreezing last 20 parameter tensors.")
        params = list(model.named_parameters())
        for name, p in params[-20:]:
            p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"Trainable params: {trainable:,}/{total:,} ({100*trainable/max(total,1):.3f}%)")


def load_val_bank(root):
    p = root / "work" / "v10_canonical_graph" / "val_candidate_bank.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}. Run V10 full first.")
    df = pd.read_csv(p)

    required = {"query_id", "subset", "query_input", "candidate_answer", "rouge1", "rougeL", "rouge_avg"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"val_candidate_bank missing columns: {missing}")

    df = df[df["subset"].astype(str).isin(WEAK_SUBSETS)].copy()
    df["query_input"] = df["query_input"].map(norm)
    df["candidate_answer"] = df["candidate_answer"].map(norm)
    df = df[df["candidate_answer"].str.len().between(20, 2200)].copy()
    df["label"] = df["rouge_avg"].astype(float).clip(0, 1)

    # Keep high-value hard negatives and positives per query.
    # We avoid drowning the head in too many easy zeros.
    df = (
        df.sort_values(["query_id", "rouge_avg", "consensus_score"], ascending=[True, False, False])
        .groupby("query_id", group_keys=False)
        .head(25)
        .reset_index(drop=True)
    )

    return df


def split_query_ids(df, valid_frac=0.20, seed=42):
    rng = np.random.default_rng(seed)
    train_ids, valid_ids = [], []
    for subset, g in df[["query_id", "subset"]].drop_duplicates().groupby("subset"):
        ids = g["query_id"].astype(str).unique().tolist()
        rng.shuffle(ids)
        n_valid = max(1, int(round(len(ids) * valid_frac)))
        valid_ids.extend(ids[:n_valid])
        train_ids.extend(ids[n_valid:])
    return set(train_ids), set(valid_ids)


def make_training_frame(df, train_ids, max_train_pairs=0):
    tr = df[df["query_id"].astype(str).isin(train_ids)].copy()

    # Sample weights: focus weak subsets and valuable positives/hard negatives.
    subset_weight = tr["subset"].map({"Amh_Eth": 2.0, "Aka_Gha": 1.7, "Eng_Gha": 1.2}).fillna(1.0)
    quality_weight = 1.0 + 3.0 * tr["label"].astype(float)
    hard_weight = 1.0 + 0.5 * (tr["consensus_score"].astype(float) > tr["consensus_score"].quantile(0.60)).astype(float)
    tr["sample_weight"] = subset_weight * quality_weight * hard_weight

    # Balance: keep per-query best positives and hard negatives.
    pieces = []
    for _, g in tr.groupby("query_id"):
        g = g.sort_values(["label", "consensus_score"], ascending=[False, False])
        positives = g[g["label"] >= max(0.22, g["label"].quantile(0.80))].head(4)
        hard_negs = g[(g["label"] <= g["label"].quantile(0.35))].sort_values("consensus_score", ascending=False).head(8)
        mid = g.iloc[4:12]
        pieces.append(pd.concat([positives, hard_negs, mid], ignore_index=True))
    tr = pd.concat(pieces, ignore_index=True).drop_duplicates(["query_id", "candidate_answer"])

    if max_train_pairs and len(tr) > max_train_pairs:
        tr = tr.sample(max_train_pairs, random_state=42).reset_index(drop=True)

    return tr


def score_df(model, tokenizer, device, df, batch_size=16, max_length=384):
    pairs_q = df["query_input"].astype(str).tolist()
    pairs_a = df["candidate_answer"].astype(str).tolist()
    scores = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(df), batch_size):
            qs = pairs_q[start:start+batch_size]
            aa = pairs_a[start:start+batch_size]
            inputs = tokenizer(
                qs, aa,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                logits = model(**inputs).logits.view(-1)
            scores.extend(logits.detach().float().cpu().numpy().tolist())
            if start % 1000 == 0:
                log(f"scored {start+len(qs):,}/{len(df):,}")
    return np.array(scores, dtype=np.float32)


def evaluate_selection(valid_scored, score_col):
    best = (
        valid_scored.sort_values(["query_id", score_col], ascending=[True, False])
        .groupby("query_id", group_keys=False)
        .head(1)
        .reset_index(drop=True)
    )
    out = {
        "n_queries": int(best["query_id"].nunique()),
        "rouge1": float(best["rouge1"].mean()),
        "rougeL": float(best["rougeL"].mean()),
        "rouge_avg": float(best["rouge_avg"].mean()),
        "by_subset": {},
    }
    for subset, g in best.groupby("subset"):
        out["by_subset"][subset] = {
            "n": int(len(g)),
            "rouge1": float(g["rouge1"].mean()),
            "rougeL": float(g["rougeL"].mean()),
            "rouge_avg": float(g["rouge_avg"].mean()),
        }
    return out, best


def threshold_calibration(valid_scored):
    # Pick top prediction per query, then calibrate confidence thresholds.
    top = (
        valid_scored.sort_values(["query_id", "v16_pred", "consensus_score"], ascending=[True, False, False])
        .groupby("query_id", group_keys=False)
        .head(1)
        .reset_index(drop=True)
    )
    thresholds = sorted(set([float(top["v16_pred"].quantile(q)) for q in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95]]), reverse=True)
    rows = []
    total = top["query_id"].nunique()
    for thr in thresholds:
        s = top[top["v16_pred"] >= thr].copy()
        if len(s) == 0:
            continue
        rows.append({
            "threshold": thr,
            "n": int(len(s)),
            "coverage": float(len(s) / max(total, 1)),
            "rouge1": float(s["rouge1"].mean()),
            "rougeL": float(s["rougeL"].mean()),
            "rouge_avg": float(s["rouge_avg"].mean()),
            "by_subset": json.dumps({
                subset: {
                    "n": int(len(g)),
                    "rouge_avg": float(g["rouge_avg"].mean()),
                    "rouge1": float(g["rouge1"].mean()),
                    "rougeL": float(g["rougeL"].mean()),
                }
                for subset, g in s.groupby("subset")
            }, ensure_ascii=False),
        })
    return pd.DataFrame(rows).sort_values(["rouge_avg", "n"], ascending=[False, False]), top


def train_model(model, tokenizer, device, train_df, args):
    ds = PairDataset(train_df, tokenizer, max_length=args.max_length)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer),
    )

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, math.ceil(len(loader) / args.grad_accum) * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    sched = get_linear_schedule_with_warmup(opt, warmup_steps, total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=(args.fp16 and device == "cuda"))

    model.train()
    global_step = 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        losses = []
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, 1):
            labels = batch.pop("labels").to(device)
            weights = batch.pop("sample_weight").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}

            with torch.cuda.amp.autocast(enabled=(args.fp16 and device == "cuda")):
                logits = model(**batch).logits.view(-1)
                pred = torch.sigmoid(logits)
                loss_vec = (pred - labels).pow(2) * weights
                loss = loss_vec.mean() / args.grad_accum

            scaler.scale(loss).backward()
            losses.append(float(loss.detach().cpu()) * args.grad_accum)

            if step % args.grad_accum == 0 or step == len(loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 20 == 0:
                    log(f"epoch={epoch} step={global_step}/{total_steps} loss={np.mean(losses[-80:]):.5f} elapsed={(time.time()-t0)/60:.1f}m")

        log(f"[epoch {epoch}] loss={np.mean(losses):.5f} time={(time.time()-t0)/60:.1f}m")


def load_test_candidates(root):
    # Prefer V11 features because it includes Train+Val memory source.
    p1 = root / "work" / "v11_known_pool_graph" / "v11_known_pool_candidate_bank_features.csv"
    p2 = root / "work" / "v13_cross_encoder_rerank" / "V13_ALL_RERANKED_PAIRS.csv"
    if p1.exists():
        df = pd.read_csv(p1)
        source = str(p1)
    elif p2.exists():
        df = pd.read_csv(p2)
        source = str(p2)
    else:
        raise FileNotFoundError("Missing V11 features or V13 reranked pairs for Test candidates.")

    required = {"query_id", "subset", "query_input", "candidate_answer", "candidate_subset"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"test candidate file missing columns: {missing}")

    df = df[df["subset"].astype(str).isin(WEAK_SUBSETS)].copy()
    df = df[df["subset"].astype(str).eq(df["candidate_subset"].astype(str))]
    if "topic_mismatch" in df.columns:
        df = df[df["topic_mismatch"].fillna(0).astype(int).eq(0)]
    if "n_views" in df.columns:
        df = df[df["n_views"].fillna(0).astype(float) >= 3]
    if "seq_ratio" in df.columns:
        df = df[df["seq_ratio"].fillna(0).astype(float) >= 0.45]
    if "char4_jaccard" in df.columns:
        df = df[df["char4_jaccard"].fillna(0).astype(float) >= 0.22]
    if "anchor_cont" in df.columns:
        df = df[df["anchor_cont"].fillna(0).astype(float) >= 0.25]
    if {"concept_n", "concept_recall_any"}.issubset(df.columns):
        df = df[
            (df["concept_n"].fillna(0).astype(float).eq(0)) |
            (df["concept_recall_any"].fillna(0).astype(float) >= 0.50)
        ]

    df["candidate_answer"] = df["candidate_answer"].map(norm)
    df = df[df["candidate_answer"].str.len().between(20, 2200)].copy()

    # top candidates per query by available heuristic.
    sort_cols = []
    asc = []
    for c in ["bge_rerank_score", "consensus_score", "seq_ratio"]:
        if c in df.columns:
            sort_cols.append(c); asc.append(False)
    if not sort_cols:
        df["fallback_score"] = 0
        sort_cols = ["fallback_score"]; asc=[False]
    df = (
        df.sort_values(["query_id"] + sort_cols, ascending=[True] + asc)
        .groupby("query_id", group_keys=False)
        .head(30)
        .reset_index(drop=True)
    )
    return df, source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default=DEFAULT_MODEL)
    ap.add_argument("--out_dir", default="work/v16_indomain_reranker")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--max_length", type=int, default=384)
    ap.add_argument("--valid_frac", type=float, default=0.20)
    ap.add_argument("--max_train_pairs", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_fp16", action="store_true")
    args = ap.parse_args()
    args.fp16 = not args.no_fp16

    seed_everything(args.seed)

    root = Path(".")
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    log("=" * 100)
    log("V16 — In-domain weak-subset supervised reranker — DIAGNOSTIC ONLY")
    log("NO SUBMISSION CREATED")
    log("ROOT:", root.resolve())
    log("OUT :", out_dir.resolve())
    log("CONFIG:", json.dumps(vars(args), indent=2, ensure_ascii=False))
    log("=" * 100)

    val_bank = load_val_bank(root)
    log("val_bank:", val_bank.shape, val_bank["subset"].value_counts().to_dict())

    train_ids, valid_ids = split_query_ids(val_bank, valid_frac=args.valid_frac, seed=args.seed)
    train_df = make_training_frame(val_bank, train_ids, max_train_pairs=args.max_train_pairs)
    valid_df = val_bank[val_bank["query_id"].astype(str).isin(valid_ids)].copy().reset_index(drop=True)

    log("train pairs:", train_df.shape, train_df["subset"].value_counts().to_dict())
    log("valid pairs:", valid_df.shape, valid_df["subset"].value_counts().to_dict())
    log("valid queries:", valid_df["query_id"].nunique())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log("device:", device)
    if device == "cuda":
        log("gpu:", torch.cuda.get_device_name(0))

    log("loading model:", args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        torch_dtype=torch.float16 if (args.fp16 and device == "cuda") else torch.float32,
    )
    model.to(device)

    freeze_for_head_training(model)
    train_model(model, tokenizer, device, train_df, args)

    model_dir = out_dir / "model_head"
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    log("saved model head:", model_dir)

    # Score valid holdout.
    log("\nScoring validation holdout...")
    valid_df["v16_logit"] = score_df(model, tokenizer, device, valid_df, batch_size=16, max_length=args.max_length)
    valid_df["v16_pred"] = sigmoid_np(valid_df["v16_logit"].values)

    valid_scored_path = out_dir / "V16_val_holdout_scored.csv"
    valid_df.to_csv(valid_scored_path, index=False, encoding="utf-8-sig")

    v16_eval, v16_top = evaluate_selection(valid_df, "v16_pred")
    consensus_eval, consensus_top = evaluate_selection(valid_df, "consensus_score")
    oracle = valid_df.groupby("query_id")["rouge_avg"].max().mean()

    # Top predicted calibration.
    cal, top_pred = threshold_calibration(valid_df)
    cal_path = out_dir / "V16_val_threshold_calibration.csv"
    cal.to_csv(cal_path, index=False, encoding="utf-8-sig")

    top_path = out_dir / "V16_val_holdout_top1.csv"
    v16_top.to_csv(top_path, index=False, encoding="utf-8-sig")

    log("\n=== V16 VALID HOLDOUT METRICS ===")
    log("Consensus top1:", json.dumps(consensus_eval, indent=2, ensure_ascii=False))
    log("V16 top1     :", json.dumps(v16_eval, indent=2, ensure_ascii=False))
    log("Oracle avg   :", float(oracle))
    log("\n=== V16 THRESHOLD CALIBRATION TOP 20 ===")
    log(cal.head(20).to_string(index=False))

    # Score Test candidates for review only.
    log("\nScoring test candidates for review only...")
    test_cand, test_source = load_test_candidates(root)
    log("test candidate source:", test_source)
    log("test candidates:", test_cand.shape, "queries:", test_cand["query_id"].nunique())

    test_cand["v16_logit"] = score_df(model, tokenizer, device, test_cand, batch_size=16, max_length=args.max_length)
    test_cand["v16_pred"] = sigmoid_np(test_cand["v16_logit"].values)

    # Use conservative threshold from validation where avg is high and n not too tiny.
    chosen_threshold = None
    if len(cal):
        eligible = cal[(cal["n"] >= 50) & (cal["rouge_avg"] >= 0.34)].copy()
        if len(eligible) == 0:
            eligible = cal[cal["n"] >= 30].copy()
        if len(eligible) == 0:
            eligible = cal.copy()
        chosen_threshold = float(eligible.sort_values(["rouge_avg", "n"], ascending=[False, False]).iloc[0]["threshold"])
    else:
        chosen_threshold = float(test_cand["v16_pred"].quantile(0.90))

    test_best = (
        test_cand.sort_values(["query_id", "v16_pred"], ascending=[True, False])
        .groupby("query_id", group_keys=False)
        .head(1)
        .reset_index(drop=True)
    )
    test_best["v16_review_tier"] = np.where(
        test_best["v16_pred"] >= chosen_threshold,
        "V16_HIGH_CONF_REVIEW",
        "V16_MANUAL_REVIEW",
    )

    # Sort high confidence first.
    test_review = test_best.sort_values(["v16_review_tier", "v16_pred"], ascending=[True, False]).reset_index(drop=True)

    test_scored_path = out_dir / "V16_test_scored_candidates.csv"
    test_review_path = out_dir / "V16_test_review.csv"
    test_cand.to_csv(test_scored_path, index=False, encoding="utf-8-sig")

    review_cols = [
        "v16_review_tier",
        "query_id", "subset", "candidate_source", "candidate_subset",
        "v16_pred", "v16_logit",
        "consensus_score", "bge_rerank_score" if "bge_rerank_score" in test_review.columns else "v16_pred",
        "n_views", "char4_jaccard", "seq_ratio", "anchor_cont",
        "concept_n", "concept_recall_any", "topic_mismatch",
        "q_concepts", "candidate_concepts_any", "mismatch_reasons",
        "query_input", "candidate_question", "candidate_answer",
    ]
    review_cols = [c for c in review_cols if c in test_review.columns]
    test_review[review_cols].to_csv(test_review_path, index=False, encoding="utf-8-sig")

    summary = {
        "train_pairs": int(len(train_df)),
        "valid_pairs": int(len(valid_df)),
        "valid_queries": int(valid_df["query_id"].nunique()),
        "consensus_top1": consensus_eval,
        "v16_top1": v16_eval,
        "oracle_avg": float(oracle),
        "threshold_chosen": chosen_threshold,
        "test_candidate_source": test_source,
        "test_candidates": int(len(test_cand)),
        "test_queries": int(test_cand["query_id"].nunique()),
        "test_review_counts": test_review["v16_review_tier"].value_counts().to_dict(),
        "test_review_by_subset_high_conf": test_review[test_review["v16_review_tier"].eq("V16_HIGH_CONF_REVIEW")]["subset"].value_counts().to_dict(),
        "outputs": {
            "valid_scored": str(valid_scored_path),
            "valid_top1": str(top_path),
            "threshold_calibration": str(cal_path),
            "test_scored": str(test_scored_path),
            "test_review": str(test_review_path),
            "model_head": str(model_dir),
        },
        "note": "No submission created. Only diagnostic and review files.",
    }

    with open(out_dir / "V16_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    log("\n=== V16 SUMMARY ===")
    log(json.dumps(summary, indent=2, ensure_ascii=False))

    log("\n=== V16 TEST REVIEW PREVIEW TOP 80 ===")
    log(test_review[review_cols].head(80).to_string(index=False))


if __name__ == "__main__":
    main()
