# -*- coding: utf-8 -*-
"""
V8 Refiner Mini — candidate-answer refinement validation only.

Input: subset + question + candidate answer.
Target: gold answer.
No competition submission is created.
"""

# ---- Windows/PyTorch DLL safety: import torch before pandas/numpy/transformers ----
import os
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
print("[boot] before torch import", flush=True)
import torch
print("[boot] torch imported", torch.__version__, "cuda=", torch.cuda.is_available(), flush=True)
# -------------------------------------------------------------------------------

import argparse
import gc
import json
import math
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, get_linear_schedule_with_warmup

WEAK_SUBSETS = {"Aka_Gha", "Amh_Eth", "Eng_Gha"}
TARGET_SCOPES = {
    "Aka_Gha": ["Aka_Gha", "Eng_Gha"],
    "Amh_Eth": ["Amh_Eth", "Eng_Eth"],
    "Eng_Gha": ["Eng_Gha", "Aka_Gha"],
}


def log(*args):
    print(*args, flush=True)


def normalize_text(x) -> str:
    if x is None:
        return ""
    try:
        if isinstance(x, float) and math.isnan(x):
            return ""
    except Exception:
        pass
    return " ".join(str(x).replace("\r", " ").replace("\n", " ").split()).strip()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def detect_columns(df: pd.DataFrame) -> Tuple[str, str, str, str]:
    cols = list(df.columns)
    id_col = "ID" if "ID" in cols else cols[0]
    input_col = "input" if "input" in cols else ("question" if "question" in cols else cols[1])
    output_col = "output" if "output" in cols else ("answer" if "answer" in cols else cols[2])
    subset_col = "subset" if "subset" in cols else ("language" if "language" in cols else cols[-1])
    return id_col, input_col, output_col, subset_col


def tokenize_words(x: str) -> List[str]:
    x = normalize_text(x).lower()
    return re.findall(r"[\wÀ-ÿƐɛƆɔŊŋƝɲĀ-ž]+", x, flags=re.UNICODE)


def char_ngrams(x: str, n: int = 3, max_chars: int = 260) -> List[str]:
    x = normalize_text(x).lower()
    x = re.sub(r"\s+", " ", x)[:max_chars]
    if len(x) < n:
        return []
    return [x[i:i+n] for i in range(len(x) - n + 1)]


def retrieval_features(text: str, max_feats: int = 450) -> List[str]:
    words = tokenize_words(text)
    feats = []
    for w in words:
        if len(w) >= 2:
            feats.append("w:" + w)
    for g in char_ngrams(text, 3):
        feats.append("c:" + g)
    seen = set()
    out = []
    for f in feats:
        if f not in seen:
            seen.add(f)
            out.append(f)
            if len(out) >= max_feats:
                break
    return out


def lcs_len(a: List[str], b: List[str]) -> int:
    if not a or not b:
        return 0
    if len(a) > 260:
        a = a[:260]
    if len(b) > 260:
        b = b[:260]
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


def rouge_pair(pred: str, ref: str) -> Tuple[float, float, float]:
    p = tokenize_words(pred)
    r = tokenize_words(ref)
    if not p or not r:
        return 0.0, 0.0, 0.0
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


@dataclass
class CFG:
    root: str = "."
    out_dir: str = "work/v8_refiner_mini"
    model_name: str = "google/mt5-small"
    prompt_format: str = "R1"
    epochs: int = 1
    batch_size: int = 1
    grad_accum: int = 16
    lr: float = 5e-5
    weight_decay: float = 0.0
    warmup_ratio: float = 0.06
    max_input_len: int = 256
    max_output_len: int = 160
    gen_max_new_tokens: int = 160
    num_beams: int = 1
    length_penalty: float = 0.9
    max_train_rows: int = 2000
    max_valid_rows: int = 150
    seed: int = 42
    fp16: bool = False
    gradient_checkpointing: bool = True
    train_weak_only: bool = True
    valid_weak_only: bool = True


def make_prompt(row, cfg: CFG) -> str:
    subset = normalize_text(row["subset"])
    question = normalize_text(row["input"])
    cand_subset = normalize_text(row.get("candidate_subset", ""))
    cand = normalize_text(row.get("candidate_answer", ""))
    if cfg.prompt_format == "R2":
        return (
            f"Task: rewrite the candidate into the correct final health answer.\n"
            f"Target subset: {subset}\n"
            f"Question: {question}\n"
            f"Candidate subset: {cand_subset}\n"
            f"Candidate answer: {cand}\n"
            f"Final answer:"
        )
    return (
        f"subset: {subset}\n"
        f"question: {question}\n"
        f"candidate_subset: {cand_subset}\n"
        f"candidate_answer: {cand}\n"
        f"rewrite:"
    )


class RefinerDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, cfg: CFG):
        self.df = df.reset_index(drop=True)
        self.tok = tokenizer
        self.cfg = cfg

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        src = make_prompt(row, self.cfg)
        tgt = normalize_text(row["output"])
        x = self.tok(src, max_length=self.cfg.max_input_len, truncation=True, padding=False, return_tensors=None)
        y = self.tok(tgt, max_length=self.cfg.max_output_len, truncation=True, padding=False, return_tensors=None)
        return {"input_ids": x["input_ids"], "attention_mask": x["attention_mask"], "labels": y["input_ids"]}


def collate_fn(batch, tokenizer):
    xs = [{"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]} for b in batch]
    ys = [{"input_ids": b["labels"]} for b in batch]
    x = tokenizer.pad(xs, padding=True, return_tensors="pt")
    y = tokenizer.pad(ys, padding=True, return_tensors="pt")
    labels = y["input_ids"]
    labels[labels == tokenizer.pad_token_id] = -100
    x["labels"] = labels
    return x


class LexicalCandidateBuilder:
    def __init__(self, corpus: pd.DataFrame):
        self.corpus = corpus.reset_index(drop=True)
        self.indices = {}

    def build_scope(self, scope: str):
        if scope in self.indices:
            return
        df = self.corpus[self.corpus["subset"].eq(scope)].copy().reset_index(drop=True)
        postings = defaultdict(list)
        lengths = []
        log(f"[retrieval] build index scope={scope} docs={len(df)}")
        for i, row in enumerate(df.itertuples(index=False), 1):
            feats = retrieval_features(getattr(row, "input"))
            lengths.append(max(len(feats), 1))
            for f in feats:
                postings[f].append(i - 1)
            if i % 5000 == 0:
                log(f"  indexed {i:,}/{len(df):,}")
        self.indices[scope] = {"df": df, "postings": postings, "lengths": np.array(lengths, dtype=np.float32)}

    def retrieve_one(self, query: str, query_id: str, scopes: List[str]) -> Tuple[str, str, float]:
        best = None
        q_feats = retrieval_features(query)
        if not q_feats:
            row = self.corpus[self.corpus["ID"].astype(str).ne(str(query_id))].iloc[0]
            return normalize_text(row["output"]), normalize_text(row["subset"]), 0.0

        for scope in scopes:
            self.build_scope(scope)
            idx = self.indices[scope]
            df, postings, lengths = idx["df"], idx["postings"], idx["lengths"]
            scores = defaultdict(float)
            for f in q_feats:
                w = 1.5 if f.startswith("w:") else 1.0
                for di in postings.get(f, []):
                    scores[di] += w
            if not scores:
                continue
            for di, raw in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:80]:
                row = df.iloc[int(di)]
                if str(row["ID"]) == str(query_id):
                    continue
                score = float(raw / (math.sqrt(float(lengths[int(di)])) + 1e-6))
                if best is None or score > best[2]:
                    best = (normalize_text(row["output"]), normalize_text(row["subset"]), score)

        if best is None:
            row = self.corpus[self.corpus["ID"].astype(str).ne(str(query_id))].iloc[0]
            return normalize_text(row["output"]), normalize_text(row["subset"]), 0.0
        return best


def attach_candidates(df: pd.DataFrame, corpus: pd.DataFrame, cfg: CFG, tag: str) -> pd.DataFrame:
    out_dir = Path(cfg.out_dir)
    cache = out_dir / f"{tag}_with_candidates.csv"
    if cache.exists():
        log(f"[cache] load {cache}")
        return pd.read_csv(cache)
    builder = LexicalCandidateBuilder(corpus)
    rows = []
    t0 = time.time()
    for i, row in enumerate(df.itertuples(index=False), 1):
        subset = getattr(row, "subset")
        scopes = TARGET_SCOPES.get(str(subset), [str(subset)])
        cand_ans, cand_subset, cand_score = builder.retrieve_one(getattr(row, "input"), getattr(row, "ID"), scopes)
        d = row._asdict()
        d["candidate_answer"] = cand_ans
        d["candidate_subset"] = cand_subset
        d["candidate_score"] = cand_score
        rows.append(d)
        if i % 250 == 0:
            log(f"[candidates:{tag}] {i:,}/{len(df):,} in {(time.time()-t0)/60:.1f} min")
    ans = pd.DataFrame(rows)
    ans.to_csv(cache, index=False, encoding="utf-8-sig")
    return ans


def prepare_frames(cfg: CFG):
    root = Path(cfg.root)
    train = pd.read_csv(root / "Train.csv")
    val = pd.read_csv(root / "Val.csv")
    id_col, input_col, output_col, subset_col = detect_columns(train)
    train = train[[id_col, input_col, output_col, subset_col]].rename(columns={id_col: "ID", input_col: "input", output_col: "output", subset_col: "subset"})
    val = val[[id_col, input_col, output_col, subset_col]].rename(columns={id_col: "ID", input_col: "input", output_col: "output", subset_col: "subset"})
    for df in [train, val]:
        for c in ["ID", "input", "output", "subset"]:
            df[c] = df[c].map(normalize_text)
    train_pool = train[train["subset"].isin(WEAK_SUBSETS)].copy() if cfg.train_weak_only else train.copy()
    valid = val[val["subset"].isin(WEAK_SUBSETS)].copy() if cfg.valid_weak_only else val.copy()
    corpus = train.copy()
    if cfg.max_train_rows and len(train_pool) > cfg.max_train_rows:
        train_pool = train_pool.sample(cfg.max_train_rows, random_state=cfg.seed).reset_index(drop=True)
    else:
        train_pool = train_pool.reset_index(drop=True)
    if cfg.max_valid_rows and len(valid) > cfg.max_valid_rows:
        parts = []
        per = max(1, cfg.max_valid_rows // max(valid["subset"].nunique(), 1))
        for subset, g in valid.groupby("subset"):
            parts.append(g.sample(min(len(g), per), random_state=cfg.seed))
        valid = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=cfg.seed).reset_index(drop=True)
    else:
        valid = valid.reset_index(drop=True)
    log("Train raw:", train.shape, train["subset"].value_counts().to_dict())
    log("Train selected:", train_pool.shape, train_pool["subset"].value_counts().to_dict())
    log("Valid selected:", valid.shape, valid["subset"].value_counts().to_dict())
    train_ref = attach_candidates(train_pool, corpus, cfg, tag="train")
    valid_ref = attach_candidates(valid, corpus, cfg, tag="valid")
    return train_ref, valid_ref


def eval_candidate_baseline(df: pd.DataFrame):
    rows = [rouge_pair(p, r) for p, r in zip(df["candidate_answer"].fillna(""), df["output"].fillna(""))]
    arr = np.array(rows, dtype=np.float32)
    tmp = df.copy()
    tmp["candidate_rouge1"] = arr[:, 0]
    tmp["candidate_rougeL"] = arr[:, 1]
    tmp["candidate_rouge_avg"] = arr[:, 2]
    global_res = {"rouge1": float(arr[:, 0].mean()), "rougeL": float(arr[:, 1].mean()), "rouge_avg": float(arr[:, 2].mean())}
    by = tmp.groupby("subset")[["candidate_rouge1", "candidate_rougeL", "candidate_rouge_avg"]].mean().reset_index()
    by.insert(1, "n", tmp.groupby("subset").size().values)
    return global_res, by.sort_values("candidate_rouge_avg", ascending=False), tmp


@torch.no_grad()
def generate_predictions(model, tokenizer, df: pd.DataFrame, cfg: CFG, device):
    model.eval()
    preds = []
    t0 = time.time()
    for i, row in enumerate(df.itertuples(index=False), 1):
        prompt = make_prompt(row._asdict(), cfg)
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=cfg.max_input_len)
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model.generate(**enc, max_new_tokens=cfg.gen_max_new_tokens, num_beams=cfg.num_beams, length_penalty=cfg.length_penalty, do_sample=False, early_stopping=True)
        preds.append(normalize_text(tokenizer.decode(out[0], skip_special_tokens=True)))
        if i % 50 == 0:
            log(f"  generated {i:,}/{len(df):,} in {(time.time()-t0)/60:.1f} min")
    return preds


def compute_metrics(df: pd.DataFrame, pred_col: str = "prediction"):
    rows = [rouge_pair(p, r) for p, r in zip(df[pred_col].fillna(""), df["output"].fillna(""))]
    arr = np.array(rows, dtype=np.float32)
    df = df.copy()
    df["rouge1"] = arr[:, 0]
    df["rougeL"] = arr[:, 1]
    df["rouge_avg"] = arr[:, 2]
    metric_rows = [{"subset": "__GLOBAL__", "n": int(len(df)), "rouge1": float(df["rouge1"].mean()), "rougeL": float(df["rougeL"].mean()), "rouge_avg": float(df["rouge_avg"].mean())}]
    for subset, g in df.groupby("subset"):
        metric_rows.append({"subset": subset, "n": int(len(g)), "rouge1": float(g["rouge1"].mean()), "rougeL": float(g["rougeL"].mean()), "rouge_avg": float(g["rouge_avg"].mean())})
    metrics = pd.DataFrame(metric_rows)
    weak = metrics[metrics["subset"].isin(WEAK_SUBSETS)]["rouge_avg"]
    weak_macro = float(weak.mean()) if len(weak) else 0.0
    return df, metrics, weak_macro


def save_checkpoint(model, tokenizer, out_dir: Path, name: str):
    p = out_dir / name
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(p)
    tokenizer.save_pretrained(p)


def train(cfg: CFG):
    set_seed(cfg.seed)
    root = Path(cfg.root)
    out_dir = root / cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.out_dir = str(out_dir)
    log("=" * 80)
    log("V8 Refiner Mini — candidate-answer refinement — NO SUBMISSION")
    log("ROOT:", root.resolve())
    log("OUT :", out_dir.resolve())
    log("CONFIG:", json.dumps(asdict(cfg), indent=2))
    log("=" * 80)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("Device:", device)
    if device.type == "cuda":
        log("GPU:", torch.cuda.get_device_name(0))
        log("VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
    train_df, valid_df = prepare_frames(cfg)
    cand_global, cand_by_subset, valid_cand = eval_candidate_baseline(valid_df)
    log("\n=== CANDIDATE BASELINE ===")
    log(json.dumps(cand_global, indent=2))
    log(cand_by_subset.to_string(index=False))
    valid_cand.to_csv(out_dir / "valid_candidates_scored.csv", index=False, encoding="utf-8-sig")
    log("[model] load", cfg.model_name)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model_name)
    model.to(device)
    if cfg.gradient_checkpointing:
        try:
            model.gradient_checkpointing_enable()
            model.config.use_cache = False
            log("Gradient checkpointing: ON")
        except Exception as e:
            log("[warn] gradient checkpointing failed:", e)
    train_ds = RefinerDataset(train_df, tokenizer, cfg)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=lambda b: collate_fn(b, tokenizer))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_loader) / max(cfg.grad_accum, 1))
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.fp16 and device.type == "cuda"))
    log("steps_per_epoch:", steps_per_epoch, "total_steps:", total_steps, "warmup_steps:", warmup_steps)
    best_metric = -1.0
    history = []
    global_step = 0
    for epoch in range(1, cfg.epochs + 1):
        log("\n" + "=" * 80)
        log(f"EPOCH {epoch}/{cfg.epochs}")
        log("=" * 80)
        model.train()
        running = 0.0
        seen_steps = 0
        optimizer.zero_grad(set_to_none=True)
        t0 = time.time()
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.cuda.amp.autocast(enabled=(cfg.fp16 and device.type == "cuda")):
                out = model(**batch)
                loss = out.loss / max(cfg.grad_accum, 1)
            if not torch.isfinite(loss):
                log("[ERROR] non-finite loss:", loss)
                raise RuntimeError("Non-finite loss encountered.")
            scaler.scale(loss).backward()
            running += float(loss.detach().cpu()) * max(cfg.grad_accum, 1)
            seen_steps += 1
            if step % cfg.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 20 == 0:
                    avg_loss = running / max(seen_steps, 1)
                    lr_now = scheduler.get_last_lr()[0]
                    log(f"step={global_step} epoch_step={step}/{len(train_loader)} loss={avg_loss:.4f} lr={lr_now:.2e} elapsed={(time.time()-t0)/60:.1f}m")
        train_loss = running / max(seen_steps, 1)
        log(f"[epoch {epoch}] train_loss={train_loss:.5f} time={(time.time()-t0)/60:.1f} min")
        preds = generate_predictions(model, tokenizer, valid_df, cfg, device)
        pred_df = valid_df.copy()
        pred_df["prediction"] = preds
        pred_df, metrics, weak_macro = compute_metrics(pred_df, "prediction")
        log(f"\n=== METRICS epoch{epoch} ===")
        log(metrics.to_string(index=False))
        log("weak_macro_avg:", weak_macro)
        pred_df.to_csv(out_dir / f"val_predictions_epoch{epoch}.csv", index=False, encoding="utf-8-sig")
        metrics.to_csv(out_dir / f"val_metrics_epoch{epoch}.csv", index=False, encoding="utf-8-sig")
        history.append({"epoch": epoch, "train_loss": float(train_loss), "weak_macro_avg": float(weak_macro), "candidate_baseline_avg": float(cand_global["rouge_avg"])})
        pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
        if weak_macro > best_metric:
            best_metric = weak_macro
            save_checkpoint(model, tokenizer, out_dir, "best_model")
            metrics.to_csv(out_dir / "val_metrics_best.csv", index=False, encoding="utf-8-sig")
            pred_df.to_csv(out_dir / "val_predictions_best.csv", index=False, encoding="utf-8-sig")
            with open(out_dir / "best_metrics.json", "w", encoding="utf-8") as f:
                json.dump({"best_epoch": epoch, "best_weak_macro_avg": float(best_metric), "candidate_baseline": cand_global}, f, ensure_ascii=False, indent=2)
            log("[BEST] improved to", best_metric)
    log("\nTraining finished.")
    log("Best weak_macro_avg:", best_metric)
    log("Candidate baseline avg:", cand_global["rouge_avg"])
    log("Outputs saved in:", out_dir)
    log("NO SUBMISSION CREATED.")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--model_name", default="google/mt5-small")
    p.add_argument("--prompt_format", default="R1", choices=["R1", "R2"])
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--max_input_len", type=int, default=256)
    p.add_argument("--max_output_len", type=int, default=160)
    p.add_argument("--gen_max_new_tokens", type=int, default=160)
    p.add_argument("--num_beams", type=int, default=1)
    p.add_argument("--length_penalty", type=float, default=0.9)
    p.add_argument("--max_train_rows", type=int, default=2000)
    p.add_argument("--max_valid_rows", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--no_gradient_checkpointing", action="store_true")
    p.add_argument("--train_all_subsets", action="store_true")
    p.add_argument("--valid_all_subsets", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = CFG(
        root=args.root,
        model_name=args.model_name,
        prompt_format=args.prompt_format,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_input_len=args.max_input_len,
        max_output_len=args.max_output_len,
        gen_max_new_tokens=args.gen_max_new_tokens,
        num_beams=args.num_beams,
        length_penalty=args.length_penalty,
        max_train_rows=args.max_train_rows,
        max_valid_rows=args.max_valid_rows,
        seed=args.seed,
        fp16=args.fp16,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        train_weak_only=not args.train_all_subsets,
        valid_weak_only=not args.valid_all_subsets,
    )
    train(cfg)


if __name__ == "__main__":
    main()
