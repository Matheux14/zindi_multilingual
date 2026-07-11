# -*- coding: utf-8 -*-
r"""
V7 â€” mT5-small generative validation for Zindi Multilingual Health QA

Purpose:
- Fine-tune an open-source seq2seq model (default: google/mt5-small).
- Validate on Val.csv, especially weak subsets: Aka_Gha, Amh_Eth, Eng_Gha.
- DO NOT create a competition submission.
- Produce validation predictions + ROUGE metrics so we can decide GO / NO-GO.

Run from project root:
    cd C:\Users\othni\Documents\zindi_multilingual
    .\.venv\Scripts\activate
    python -u .\scripts\04_train_mt5_small_v7.py

Recommended first run on RTX 4060 Laptop 8GB:
    python -u .\scripts\04_train_mt5_small_v7.py --epochs 3 --batch_size 1 --grad_accum 16 --valid_mode weak --prompt_format B

If VRAM is fine, later:
    python -u .\scripts\04_train_mt5_small_v7.py --epochs 5 --batch_size 2 --grad_accum 8 --valid_mode weak --prompt_format B
r"""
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
import os
import random
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    get_linear_schedule_with_warmup,
)


WEAK_SUBSETS = {"Aka_Gha", "Amh_Eth", "Eng_Gha"}


def log(*args):
    print(*args, flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_text(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and math.isnan(x):
        return ""
    return " ".join(str(x).replace("\r", " ").replace("\n", " ").split()).strip()


def detect_columns(df: pd.DataFrame) -> Tuple[str, str, str, str]:
    cols = list(df.columns)
    id_col = "ID" if "ID" in cols else cols[0]
    input_col = "input" if "input" in cols else "question"
    output_col = "output" if "output" in cols else "answer"
    subset_col = "subset" if "subset" in cols else "language"
    return id_col, input_col, output_col, subset_col


def make_prompt(question: str, subset: str, fmt: str = "B") -> str:
    question = normalize_text(question)
    subset = normalize_text(subset)

    if fmt.upper() == "A":
        return f"answer health question in {subset}: {question}"
    if fmt.upper() == "C":
        return f"health QA | subset={subset} | question={question} | answer:"
    # Default B: usually clear and stable for T5/mT5.
    return f"subset: {subset}\nquestion: {question}\nanswer:"


def tokenize_words(x: str) -> List[str]:
    return normalize_text(x).lower().split()


def lcs_len(a: List[str], b: List[str]) -> int:
    if not a or not b:
        return 0

    # Cap very long answers to avoid pathological DP time.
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
            val = up if up > left else left
            if diag > val:
                val = diag
            cur.append(val)
            left = val
        prev = cur
    return prev[-1]


def rouge_pair(pred: str, ref: str) -> Tuple[float, float, float]:
    p = tokenize_words(pred)
    r = tokenize_words(ref)
    if not p or not r:
        return 0.0, 0.0, 0.0

    cp = Counter(p)
    cr = Counter(r)
    overlap = sum(min(cp[k], cr[k]) for k in cp.keys() & cr.keys())

    prec1 = overlap / max(len(p), 1)
    rec1 = overlap / max(len(r), 1)
    r1 = 2 * prec1 * rec1 / max(prec1 + rec1, 1e-12)

    lcs = lcs_len(p, r)
    precl = lcs / max(len(p), 1)
    recl = lcs / max(len(r), 1)
    rl = 2 * precl * recl / max(precl + recl, 1e-12)

    return float(r1), float(rl), float((r1 + rl) / 2.0)


def score_dataframe(df: pd.DataFrame, pred_col: str = "prediction", ref_col: str = "output") -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for pred, ref in zip(df[pred_col].fillna("").astype(str), df[ref_col].fillna("").astype(str)):
        r1, rl, avg = rouge_pair(pred, ref)
        rows.append((r1, rl, avg))

    scores = pd.DataFrame(rows, columns=["rouge1", "rougeL", "rouge_avg"])
    out = pd.concat([df.reset_index(drop=True), scores], axis=1)

    global_summary = pd.DataFrame([{
        "subset": "__GLOBAL__",
        "n": len(out),
        "rouge1": out["rouge1"].mean(),
        "rougeL": out["rougeL"].mean(),
        "rouge_avg": out["rouge_avg"].mean(),
    }])

    by_subset = (
        out.groupby("subset", as_index=False)
        .agg(
            n=("ID", "count"),
            rouge1=("rouge1", "mean"),
            rougeL=("rougeL", "mean"),
            rouge_avg=("rouge_avg", "mean"),
        )
        .sort_values("rouge_avg", ascending=False)
    )

    return out, pd.concat([global_summary, by_subset], ignore_index=True)


class Seq2SeqQADataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        prompt_format: str,
        max_input_len: int,
        max_output_len: int,
        id_col: str,
        input_col: str,
        output_col: str,
        subset_col: str,
    ):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.prompt_format = prompt_format
        self.max_input_len = max_input_len
        self.max_output_len = max_output_len
        self.id_col = id_col
        self.input_col = input_col
        self.output_col = output_col
        self.subset_col = subset_col

        self.prompts = [
            make_prompt(q, s, prompt_format)
            for q, s in zip(self.df[input_col].astype(str), self.df[subset_col].astype(str))
        ]
        self.targets = [normalize_text(x) for x in self.df[output_col].astype(str)]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.prompts[idx],
            max_length=self.max_input_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        dec = self.tokenizer(
            self.targets[idx],
            max_length=self.max_output_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        labels = dec["input_ids"].squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": labels,
        }


@dataclass
class Config:
    root: str
    model_name: str
    prompt_format: str
    epochs: int
    batch_size: int
    grad_accum: int
    lr: float
    weight_decay: float
    warmup_ratio: float
    max_input_len: int
    max_output_len: int
    gen_max_new_tokens: int
    num_beams: int
    length_penalty: float
    weak_repeat: int
    valid_mode: str
    seed: int
    fp16: bool
    gradient_checkpointing: bool
    resume: bool
    eval_every_epoch: bool
    max_train_rows: int
    max_valid_rows: int


def parse_args() -> Config:
    parser = argparse.ArgumentParser()

    parser.add_argument("--root", type=str, default=".", help="Project root containing Train.csv, Val.csv, etc.")
    parser.add_argument("--model_name", type=str, default="google/mt5-small")
    parser.add_argument("--prompt_format", type=str, default="B", choices=["A", "B", "C"])

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)

    parser.add_argument("--max_input_len", type=int, default=192)
    parser.add_argument("--max_output_len", type=int, default=192)
    parser.add_argument("--gen_max_new_tokens", type=int, default=192)
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--length_penalty", type=float, default=0.9)

    parser.add_argument("--weak_repeat", type=int, default=2, help="Duplicate weak subsets in training N times.")
    parser.add_argument("--valid_mode", type=str, default="weak", choices=["weak", "all"])
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--no_fp16", action="store_false", dest="fp16")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--no_gradient_checkpointing", action="store_false", dest="gradient_checkpointing")

    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no_resume", action="store_false", dest="resume")
    parser.add_argument("--eval_every_epoch", action="store_true", default=True)
    parser.add_argument("--no_eval_every_epoch", action="store_false", dest="eval_every_epoch")

    parser.add_argument("--max_train_rows", type=int, default=0, help="Debug only. 0 = all.")
    parser.add_argument("--max_valid_rows", type=int, default=0, help="Debug only. 0 = all selected validation.")

    args = parser.parse_args()
    return Config(**vars(args))


def prepare_train_df(train: pd.DataFrame, id_col: str, input_col: str, output_col: str, subset_col: str, weak_repeat: int, seed: int) -> pd.DataFrame:
    base = train[[id_col, input_col, output_col, subset_col]].copy()
    base.columns = ["ID", "input", "output", "subset"]
    base["input"] = base["input"].map(normalize_text)
    base["output"] = base["output"].map(normalize_text)
    base["subset"] = base["subset"].astype(str)

    parts = [base]
    if weak_repeat > 1:
        weak = base[base["subset"].isin(WEAK_SUBSETS)].copy()
        for i in range(weak_repeat - 1):
            parts.append(weak.sample(frac=1.0, random_state=seed + i).copy())

    out = pd.concat(parts, ignore_index=True)
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out


def prepare_valid_df(val: pd.DataFrame, id_col: str, input_col: str, output_col: str, subset_col: str, valid_mode: str) -> pd.DataFrame:
    out = val[[id_col, input_col, output_col, subset_col]].copy()
    out.columns = ["ID", "input", "output", "subset"]
    out["input"] = out["input"].map(normalize_text)
    out["output"] = out["output"].map(normalize_text)
    out["subset"] = out["subset"].astype(str)

    if valid_mode == "weak":
        out = out[out["subset"].isin(WEAK_SUBSETS)].copy()

    return out.reset_index(drop=True)


@torch.no_grad()
def generate_predictions(
    model,
    tokenizer,
    valid_df: pd.DataFrame,
    cfg: Config,
    device: torch.device,
    out_path: Path,
) -> pd.DataFrame:
    model.eval()
    preds = []
    ids = valid_df["ID"].astype(str).tolist()
    subsets = valid_df["subset"].astype(str).tolist()
    inputs = valid_df["input"].astype(str).tolist()
    refs = valid_df["output"].astype(str).tolist()

    bs = max(1, cfg.batch_size)

    t0 = time.time()
    for start in range(0, len(valid_df), bs):
        end = min(len(valid_df), start + bs)
        prompts = [
            make_prompt(q, s, cfg.prompt_format)
            for q, s in zip(inputs[start:end], subsets[start:end])
        ]

        enc = tokenizer(
            prompts,
            max_length=cfg.max_input_len,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        gen = model.generate(
            **enc,
            max_new_tokens=cfg.gen_max_new_tokens,
            num_beams=cfg.num_beams,
            length_penalty=cfg.length_penalty,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )

        txt = tokenizer.batch_decode(gen, skip_special_tokens=True)
        preds.extend([normalize_text(x) for x in txt])

        if (start // bs + 1) % 100 == 0:
            log(f"  generated {end:,}/{len(valid_df):,} in {(time.time()-t0)/60:.1f} min")

    out = pd.DataFrame({
        "ID": ids,
        "subset": subsets,
        "input": inputs,
        "output": refs,
        "prediction": preds,
    })
    out.to_csv(out_path, index=False, encoding="utf-8")
    return out


def evaluate_and_save(pred_df: pd.DataFrame, out_dir: Path, tag: str) -> Dict:
    scored, summary = score_dataframe(pred_df, pred_col="prediction", ref_col="output")
    scored_path = out_dir / f"val_predictions_{tag}_scored.csv"
    summary_path = out_dir / f"val_metrics_{tag}.csv"
    json_path = out_dir / f"val_metrics_{tag}.json"

    scored.to_csv(scored_path, index=False, encoding="utf-8")
    summary.to_csv(summary_path, index=False, encoding="utf-8")

    global_row = summary[summary["subset"].eq("__GLOBAL__")].iloc[0].to_dict()
    weak_rows = summary[summary["subset"].isin(WEAK_SUBSETS)].copy()

    metrics = {
        "tag": tag,
        "global": {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v) for k, v in global_row.items()},
        "by_subset": summary.to_dict(orient="records"),
        "weak_macro_avg": float(weak_rows["rouge_avg"].mean()) if len(weak_rows) else float(global_row["rouge_avg"]),
        "weak_macro_r1": float(weak_rows["rouge1"].mean()) if len(weak_rows) else float(global_row["rouge1"]),
        "weak_macro_rl": float(weak_rows["rougeL"].mean()) if len(weak_rows) else float(global_row["rougeL"]),
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    log("\n=== METRICS", tag, "===")
    log(summary.to_string(index=False))
    log("weak_macro_avg:", metrics["weak_macro_avg"])
    return metrics


def save_checkpoint(
    out_dir: Path,
    model,
    tokenizer,
    optimizer,
    scheduler,
    epoch: int,
    global_step: int,
    best_metric: float,
    cfg: Config,
    name: str = "latest",
) -> None:
    ckpt_dir = out_dir / f"{name}_model"
    tmp_dir = out_dir / f"{name}_model_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(tmp_dir, safe_serialization=True)
    tokenizer.save_pretrained(tmp_dir)

    state = {
        "epoch": epoch,
        "global_step": global_step,
        "best_metric": best_metric,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "cfg": asdict(cfg),
    }
    torch.save(state, out_dir / f"{name}_state.pt")

    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    tmp_dir.rename(ckpt_dir)


def load_resume(out_dir: Path, model, optimizer, scheduler) -> Tuple[int, int, float]:
    state_path = out_dir / "latest_state.pt"
    if not state_path.exists():
        return 0, 0, -1.0

    log("[resume] loading", state_path)
    state = torch.load(state_path, map_location="cpu")
    try:
        optimizer.load_state_dict(state["optimizer"])
    except Exception as e:
        log("[resume][WARN] optimizer state not loaded:", repr(e))
    try:
        if scheduler is not None and state.get("scheduler") is not None:
            scheduler.load_state_dict(state["scheduler"])
    except Exception as e:
        log("[resume][WARN] scheduler state not loaded:", repr(e))

    return int(state.get("epoch", 0)), int(state.get("global_step", 0)), float(state.get("best_metric", -1.0))


def main() -> None:
    cfg = parse_args()
    root = Path(cfg.root).resolve()
    data_dir = root
    out_dir = root / "work" / "v7_mt5_small"
    out_dir.mkdir(parents=True, exist_ok=True)

    log("=" * 80)
    log("V7 mT5-small generative validation â€” NO SUBMISSION")
    log("ROOT:", root)
    log("OUT :", out_dir)
    log("CONFIG:", json.dumps(asdict(cfg), indent=2, ensure_ascii=False))
    log("=" * 80)

    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    set_seed(cfg.seed)

    train_path = data_dir / "Train.csv"
    val_path = data_dir / "Val.csv"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(f"Missing Train.csv or Val.csv in {data_dir}")

    train_raw = pd.read_csv(train_path)
    val_raw = pd.read_csv(val_path)
    id_col, input_col, output_col, subset_col = detect_columns(train_raw)

    log("Train:", train_raw.shape, train_raw.columns.tolist())
    log("Val  :", val_raw.shape, val_raw.columns.tolist())
    log("Columns:", id_col, input_col, output_col, subset_col)

    train_df = prepare_train_df(train_raw, id_col, input_col, output_col, subset_col, cfg.weak_repeat, cfg.seed)
    valid_df = prepare_valid_df(val_raw, id_col, input_col, output_col, subset_col, cfg.valid_mode)

    if cfg.max_train_rows and cfg.max_train_rows > 0:
        train_df = train_df.head(cfg.max_train_rows).copy()
    if cfg.max_valid_rows and cfg.max_valid_rows > 0:
        valid_df = valid_df.head(cfg.max_valid_rows).copy()

    log("Prepared train:", train_df.shape, train_df["subset"].value_counts().to_dict())
    log("Prepared valid:", valid_df.shape, valid_df["subset"].value_counts().to_dict())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("Device:", device)
    if device.type == "cuda":
        log("GPU:", torch.cuda.get_device_name(0))
        log("VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2))

    latest_model_dir = out_dir / "latest_model"
    if cfg.resume and latest_model_dir.exists():
        log("[model] resume from", latest_model_dir)
        tokenizer = AutoTokenizer.from_pretrained(latest_model_dir)
        model = AutoModelForSeq2SeqLM.from_pretrained(latest_model_dir)
    else:
        log("[model] load base", cfg.model_name)
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model_name)

    # mT5 usually has pad token, but keep this safe.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if cfg.gradient_checkpointing:
        try:
            model.gradient_checkpointing_enable()
            model.config.use_cache = False
            log("Gradient checkpointing: ON")
        except Exception as e:
            log("[WARN] gradient checkpointing failed:", repr(e))

    model.to(device)

    train_ds = Seq2SeqQADataset(
        train_df,
        tokenizer,
        cfg.prompt_format,
        cfg.max_input_len,
        cfg.max_output_len,
        "ID",
        "input",
        "output",
        "subset",
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    steps_per_epoch = math.ceil(len(train_loader) / max(cfg.grad_accum, 1))
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = int(total_steps * cfg.warmup_ratio)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    start_epoch, global_step, best_metric = (0, 0, -1.0)
    if cfg.resume:
        start_epoch, global_step, best_metric = load_resume(out_dir, model, optimizer, scheduler)
        log("[resume] start_epoch:", start_epoch, "global_step:", global_step, "best_metric:", best_metric)

    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.fp16 and device.type == "cuda"))

    log("steps_per_epoch:", steps_per_epoch, "total_steps:", total_steps, "warmup_steps:", warmup_steps)

    history = []
    best_metric_path = out_dir / "best_metrics.json"

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)

        log("\n" + "=" * 80)
        log(f"EPOCH {epoch + 1}/{cfg.epochs}")
        log("=" * 80)

        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            with torch.cuda.amp.autocast(enabled=(cfg.fp16 and device.type == "cuda")):
                out = model(**batch)
                loss = out.loss / max(cfg.grad_accum, 1)

            scaler.scale(loss).backward()
            epoch_loss += float(loss.detach().cpu()) * max(cfg.grad_accum, 1)

            if step % cfg.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                scheduler.step()
                global_step += 1

                if global_step % 50 == 0:
                    elapsed = (time.time() - t0) / 60
                    lr_now = scheduler.get_last_lr()[0]
                    log(f"step={global_step} epoch_step={step}/{len(train_loader)} loss={epoch_loss/step:.4f} lr={lr_now:.2e} elapsed={elapsed:.1f}m")

        avg_loss = epoch_loss / max(len(train_loader), 1)
        log(f"[epoch {epoch+1}] train_loss={avg_loss:.5f} time={(time.time()-t0)/60:.1f} min")

        # Save latest before evaluation, so progress is not lost.
        save_checkpoint(out_dir, model, tokenizer, optimizer, scheduler, epoch + 1, global_step, best_metric, cfg, name="latest")
        log("[checkpoint] saved latest")

        metrics = {
            "epoch": epoch + 1,
            "train_loss": avg_loss,
            "global_step": global_step,
            "best_metric_before_eval": best_metric,
        }

        if cfg.eval_every_epoch:
            pred_path = out_dir / f"val_predictions_epoch{epoch+1}.csv"
            pred_df = generate_predictions(model, tokenizer, valid_df, cfg, device, pred_path)
            eval_metrics = evaluate_and_save(pred_df, out_dir, tag=f"epoch{epoch+1}")

            current = float(eval_metrics["weak_macro_avg"])
            metrics.update({
                "weak_macro_avg": current,
                "weak_macro_r1": float(eval_metrics["weak_macro_r1"]),
                "weak_macro_rl": float(eval_metrics["weak_macro_rl"]),
            })

            if current > best_metric:
                best_metric = current
                log(f"[BEST] weak_macro_avg improved to {best_metric:.6f}")
                save_checkpoint(out_dir, model, tokenizer, optimizer, scheduler, epoch + 1, global_step, best_metric, cfg, name="best")
                with open(best_metric_path, "w", encoding="utf-8") as f:
                    json.dump(eval_metrics, f, ensure_ascii=False, indent=2)

        history.append(metrics)
        pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    log("\nTraining finished.")
    log("Best weak_macro_avg:", best_metric)
    log("Outputs saved in:", out_dir)

    # Final evaluation on best model if available.
    best_dir = out_dir / "best_model"
    if best_dir.exists():
        log("\nEvaluating best_model one final time...")
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        tokenizer = AutoTokenizer.from_pretrained(best_dir)
        model = AutoModelForSeq2SeqLM.from_pretrained(best_dir).to(device)
        pred_df = generate_predictions(model, tokenizer, valid_df, cfg, device, out_dir / "val_predictions_best.csv")
        evaluate_and_save(pred_df, out_dir, tag="best")

    log("\nNO SUBMISSION CREATED.")
    log("Send me:")
    log("  work/v7_mt5_small/val_metrics_best.csv")
    log("  work/v7_mt5_small/training_history.csv")


if __name__ == "__main__":
    main()



