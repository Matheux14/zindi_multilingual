# -*- coding: utf-8 -*-
r"""
25_v40_seq2seq_all_data.py

V40 — supervised generative QA using Train + Validation.

Modes:
  probe      Train on Train, evaluate on Validation.
  train_all  Train on Train + Validation.
  predict    Generate Test submission from checkpoint.
  all        Train on Train + Validation then predict.

Smoke:
  python -u .\scripts\25_v40_seq2seq_all_data.py --mode probe --model_name google/mt5-small --out_dir work/v40_mt5_small_probe --epochs 1 --train_limit 4000 --eval_max_rows 800 --batch_size 2 --grad_accum 8 --lr 5e-5

Stronger probe:
  python -u .\scripts\25_v40_seq2seq_all_data.py --mode probe --model_name google/mt5-base --out_dir work/v40_mt5_base_probe --epochs 2 --eval_max_rows 2000 --batch_size 1 --grad_accum 16 --lr 3e-5

Final:
  python -u .\scripts\25_v40_seq2seq_all_data.py --mode all --model_name google/mt5-base --out_dir work/v40_mt5_base_all --epochs 4 --batch_size 1 --grad_accum 16 --lr 3e-5 --num_beams 4
"""

from __future__ import annotations

import os
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

print("[boot V40] before torch import", flush=True)
import torch
print("[boot V40] torch imported", torch.__version__, "cuda=", torch.cuda.is_available(), flush=True)

import argparse
import json
import math
import random
import re
import time
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, get_linear_schedule_with_warmup, Adafactor


def log(*args):
    print(*args, flush=True)


def norm(x) -> str:
    if pd.isna(x):
        return ""
    return " ".join(str(x).replace("\n", " ").replace("\r", " ").split()).strip()


def subset_from_id(x: str) -> str:
    parts = str(x).split("_")
    if len(parts) >= 5 and parts[0] == "ID":
        return parts[2] + "_" + parts[3]
    return "UNK_UNK"


def lang_from_subset(s: str) -> str:
    return str(s).split("_")[0]


def find_file(root: Path, names):
    for name in names:
        p = root / name
        if p.exists():
            return p
    for name in names:
        hits = list(root.glob(f"**/{name}"))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Cannot find any of {names}")


def detect_question_col(df: pd.DataFrame) -> str:
    preferred = ["Question", "question", "query", "Query", "input", "Input", "prompt", "Prompt", "text", "Text", "QuestionText", "question_text"]
    for c in preferred:
        if c in df.columns:
            return c
    bad = {"ID", "id", "Answer", "answer", "Target", "target", "Response", "response", "TargetRLF1", "TargetR1F1", "TargetLLM", "subset", "language", "lang"}
    candidates = [c for c in df.columns if c not in bad and not str(c).lower().startswith("target")]
    scores = []
    for c in candidates:
        vals = df[c].astype(str).map(norm)
        scores.append((vals.str.len().mean(), vals.nunique(), c))
    if not scores:
        raise ValueError(f"Cannot detect question column. Columns={df.columns.tolist()}")
    return sorted(scores, reverse=True)[0][2]


def detect_answer_col(df: pd.DataFrame, q_col: str) -> str:
    preferred = ["Answer", "answer", "Target", "target", "Response", "response", "TargetRLF1", "TargetR1F1", "TargetLLM", "label", "Label"]
    for c in preferred:
        if c in df.columns and c != q_col:
            return c
    bad = {"ID", "id", q_col, "subset", "language", "lang"}
    candidates = [c for c in df.columns if c not in bad]
    scores = []
    for c in candidates:
        vals = df[c].astype(str).map(norm)
        scores.append((vals.str.len().mean(), vals.nunique(), c))
    if not scores:
        raise ValueError(f"Cannot detect answer column. Columns={df.columns.tolist()}")
    return sorted(scores, reverse=True)[0][2]


def load_inputs(root: Path):
    train_path = find_file(root, ["Train.csv", "train.csv", "train_data.csv"])
    val_path = find_file(root, ["Validation.csv", "validation.csv", "Valid.csv", "valid.csv", "Val.csv", "val.csv"])
    test_path = find_file(root, ["Test.csv", "test.csv", "Test_Set.csv", "test_set.csv"])
    sample_path = find_file(root, ["SampleSubmission.csv", "sample_submission.csv", "Sample_Submission.csv"])

    train = pd.read_csv(train_path)
    val = pd.read_csv(val_path)
    test = pd.read_csv(test_path)
    sample = pd.read_csv(sample_path)

    tq = detect_question_col(train)
    vq = detect_question_col(val)
    teq = detect_question_col(test)
    ta = detect_answer_col(train, tq)
    va = detect_answer_col(val, vq)

    log("Files:")
    log("  train :", train_path, train.shape, "q=", tq, "a=", ta)
    log("  valid :", val_path, val.shape, "q=", vq, "a=", va)
    log("  test  :", test_path, test.shape, "q=", teq)
    log("  sample:", sample_path, sample.shape)

    tr = pd.DataFrame({
        "ID": train["ID"].astype(str),
        "subset": train["ID"].astype(str).map(subset_from_id),
        "question": train[tq].map(norm),
        "answer": train[ta].map(norm),
        "source": "Train",
    })
    va_df = pd.DataFrame({
        "ID": val["ID"].astype(str),
        "subset": val["ID"].astype(str).map(subset_from_id),
        "question": val[vq].map(norm),
        "answer": val[va].map(norm),
        "source": "Valid",
    })
    te = pd.DataFrame({
        "ID": test["ID"].astype(str),
        "subset": test["ID"].astype(str).map(subset_from_id),
        "question": test[teq].map(norm),
        "source": "Test",
    })
    for d in [tr, va_df, te]:
        d["lang"] = d["subset"].map(lang_from_subset)
    tr = tr[(tr["question"] != "") & (tr["answer"] != "")].reset_index(drop=True)
    va_df = va_df[(va_df["question"] != "") & (va_df["answer"] != "")].reset_index(drop=True)
    te = te[te["question"] != ""].reset_index(drop=True)
    return tr, va_df, te, sample


def build_input(row) -> str:
    return (
        "Answer the health question in the same language as the question. "
        f"Subset: {row['subset']}. Language: {row['lang']}. Question: {row['question']}"
    )


class QADataset(Dataset):
    def __init__(self, df: pd.DataFrame, has_target=True):
        self.df = df.reset_index(drop=True).copy()
        self.has_target = has_target
        self.inputs = [build_input(r) for _, r in self.df.iterrows()]
        self.targets = self.df["answer"].tolist() if has_target else None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        item = {"ID": self.df.loc[idx, "ID"], "subset": self.df.loc[idx, "subset"], "input_text": self.inputs[idx]}
        if self.has_target:
            item["target_text"] = self.targets[idx]
        return item


def make_collate(tokenizer, max_source_length, max_target_length, has_target=True):
    def collate(batch):
        inputs = [b["input_text"] for b in batch]
        enc = tokenizer(inputs, max_length=max_source_length, truncation=True, padding=True, return_tensors="pt")
        out = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "IDs": [b["ID"] for b in batch], "subsets": [b["subset"] for b in batch], "input_texts": inputs}
        if has_target:
            targets = [b["target_text"] for b in batch]
            lab = tokenizer(text_target=targets, max_length=max_target_length, truncation=True, padding=True, return_tensors="pt")["input_ids"]
            lab[lab == tokenizer.pad_token_id] = -100
            out["labels"] = lab
            out["target_texts"] = targets
        return out
    return collate


def rouge1_f1(pred: str, ref: str) -> float:
    pt = re.findall(r"\w+", norm(pred).lower(), flags=re.UNICODE)
    rt = re.findall(r"\w+", norm(ref).lower(), flags=re.UNICODE)
    if not pt or not rt:
        return 0.0
    pc, rc = Counter(pt), Counter(rt)
    overlap = sum(min(pc[k], rc[k]) for k in pc.keys() & rc.keys())
    if overlap == 0:
        return 0.0
    p = overlap / len(pt)
    r = overlap / len(rt)
    return 2 * p * r / (p + r)


def lcs_len(a, b):
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l_f1(pred: str, ref: str) -> float:
    pt = re.findall(r"\w+", norm(pred).lower(), flags=re.UNICODE)
    rt = re.findall(r"\w+", norm(ref).lower(), flags=re.UNICODE)
    if not pt or not rt:
        return 0.0
    l = lcs_len(pt, rt)
    if l == 0:
        return 0.0
    p = l / len(pt)
    r = l / len(rt)
    return 2 * p * r / (p + r)


def score_predictions(preds, refs):
    r1 = [rouge1_f1(p, r) for p, r in zip(preds, refs)]
    rl = [rouge_l_f1(p, r) for p, r in zip(preds, refs)]
    avg = [(a + b) / 2 for a, b in zip(r1, rl)]
    return {"rouge1": float(np.mean(r1)) if r1 else 0.0, "rougeL": float(np.mean(rl)) if rl else 0.0, "rouge_avg": float(np.mean(avg)) if avg else 0.0}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model_and_tokenizer(model_name_or_path, device, gradient_checkpointing=True):
    log("Loading tokenizer:", model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    log("Loading model:", model_name_or_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)
    if gradient_checkpointing:
        try:
            model.gradient_checkpointing_enable()
            model.config.use_cache = False
            log("gradient_checkpointing: enabled")
        except Exception as e:
            log("gradient_checkpointing: failed:", e)
    model.to(device)
    return tokenizer, model


def generate_answers(args, tokenizer, model, df, device=None, has_target=False):
    if device is None:
        device = next(model.parameters()).device
    ds = QADataset(df, has_target=has_target)
    dl = DataLoader(ds, batch_size=args.gen_batch_size, shuffle=False, num_workers=0, collate_fn=make_collate(tokenizer, args.max_source_length, args.max_target_length, has_target=has_target))
    model.eval()
    rows, preds, refs = [], [], []
    with torch.no_grad():
        for i, batch in enumerate(dl, 1):
            # Suppress mT5 sentinel tokens like <extra_id_0>, <extra_id_1>, ...
            suppress_ids = []
            for k in range(100):
                tok_id = tokenizer.convert_tokens_to_ids(f"<extra_id_{k}>")
                if tok_id is not None and tok_id != tokenizer.unk_token_id:
                    suppress_ids.append(tok_id)

            gen = model.generate(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
                length_penalty=args.length_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
                early_stopping=True,
                suppress_tokens=suppress_ids,
            )
            texts = [norm(x) for x in tokenizer.batch_decode(gen, skip_special_tokens=True)]
            preds.extend(texts)
            if has_target:
                refs.extend(batch["target_texts"])
            for j, pred in enumerate(texts):
                row = {"ID": batch["IDs"][j], "subset": batch["subsets"][j], "input_text": batch["input_texts"][j], "prediction": pred}
                if has_target:
                    row["target"] = batch["target_texts"][j]
                    row["rouge1"] = rouge1_f1(pred, row["target"])
                    row["rougeL"] = rouge_l_f1(pred, row["target"])
                    row["rouge_avg"] = (row["rouge1"] + row["rougeL"]) / 2
                rows.append(row)
            if i % 20 == 0:
                log(f"generated {min(i * args.gen_batch_size, len(df))}/{len(df)}")
    pred_df = pd.DataFrame(rows)
    metrics = {}
    if has_target:
        metrics = score_predictions(preds, refs)
        metrics["by_subset"] = {}
        for subset, g in pred_df.groupby("subset"):
            metrics["by_subset"][subset] = {"n": int(len(g)), "rouge1": float(g["rouge1"].mean()), "rougeL": float(g["rougeL"].mean()), "rouge_avg": float(g["rouge_avg"].mean())}
    return {"predictions": pred_df, "metrics": metrics}


def train_loop(args, train_df, valid_df=None):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    set_seed(args.seed)
    tokenizer, model = load_model_and_tokenizer(args.model_name, device, gradient_checkpointing=not args.no_gradient_checkpointing)
    if args.train_limit and args.train_limit > 0:
        train_df = train_df.sample(min(args.train_limit, len(train_df)), random_state=args.seed).reset_index(drop=True)
    log("Train rows:", len(train_df), train_df["subset"].value_counts().to_dict())
    if valid_df is not None:
        log("Valid rows:", len(valid_df), valid_df["subset"].value_counts().to_dict())
    train_ds = QADataset(train_df, has_target=True)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=make_collate(tokenizer, args.max_source_length, args.max_target_length, has_target=True))
    if args.optimizer == "adafactor":
        optimizer = Adafactor(
            model.parameters(),
            lr=args.lr,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_dl) / args.grad_accum)
    total_steps = max(1, steps_per_epoch * args.epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * args.warmup_ratio), total_steps)
    use_fp16 = (not args.no_fp16) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)
    log("device:", device, "fp16:", use_fp16, "total_steps:", total_steps)
    if device.type == "cuda":
        log("gpu:", torch.cuda.get_device_name(0))
    global_step = 0
    start_time = time.time()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for step, batch in enumerate(train_dl, 1):
            with torch.cuda.amp.autocast(enabled=use_fp16):
                out = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device), labels=batch["labels"].to(device))
                loss = out.loss / args.grad_accum
            scaler.scale(loss).backward()
            losses.append(float(loss.detach().cpu()) * args.grad_accum)
            if step % args.grad_accum == 0 or step == len(train_dl):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % args.log_every == 0:
                    log(f"epoch={epoch} global_step={global_step}/{total_steps} loss={np.mean(losses[-50:]):.5f} elapsed={(time.time()-start_time)/60:.1f}m")
        log(f"[epoch {epoch}] mean_loss={np.mean(losses):.5f}")
        epoch_ckpt = out_dir / f"checkpoint_epoch_{epoch}"
        model.save_pretrained(epoch_ckpt)
        tokenizer.save_pretrained(epoch_ckpt)
        log("saved epoch checkpoint:", epoch_ckpt)
        if valid_df is not None and args.eval_after_each_epoch:
            eval_df = valid_df.copy()
            if args.eval_max_rows and 0 < args.eval_max_rows < len(eval_df):
                eval_df = eval_df.sample(args.eval_max_rows, random_state=args.seed + epoch).reset_index(drop=True)
            res = generate_answers(args, tokenizer, model, eval_df, device=device, has_target=True)
            pred_path = out_dir / f"V40_probe_val_predictions_epoch{epoch}.csv"
            res["predictions"].to_csv(pred_path, index=False, encoding="utf-8-sig")
            log(f"[epoch {epoch}] eval:", json.dumps(res["metrics"], ensure_ascii=False, indent=2))
            log("saved val predictions:", pred_path)
    final_dir = out_dir / "model_final"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    log("saved final model:", final_dir)
    return final_dir


def write_submission(sample, pred_df, out_path):
    ans = dict(zip(pred_df["ID"].astype(str), pred_df["prediction"].astype(str)))
    out = sample.copy()
    for col in ["TargetRLF1", "TargetR1F1", "TargetLLM"]:
        out[col] = out["ID"].astype(str).map(ans).fillna(out[col].astype(str))
    out = out[["ID", "TargetRLF1", "TargetR1F1", "TargetLLM"]]
    out.to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n")
    return out


def predict_mode(args, test_df, sample):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = args.checkpoint or str(out_dir / "model_final")
    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    tokenizer, model = load_model_and_tokenizer(ckpt, device, gradient_checkpointing=False)
    res = generate_answers(args, tokenizer, model, test_df, device=device, has_target=False)
    pred_df = res["predictions"]
    pred_path = out_dir / "V40_test_generations.csv"
    pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")
    sub_path = out_dir / "SUBMISSION_V40_GENERATIVE_IDENTICAL_NO_BOM.csv"
    sub = write_submission(sample, pred_df, sub_path)
    summary = {
        "checkpoint": ckpt,
        "test_generations": str(pred_path),
        "submission": str(sub_path),
        "submission_shape": list(sub.shape),
        "by_subset": pred_df["subset"].value_counts().to_dict(),
        "technical_validation": {"ids_unique": int(sub["ID"].nunique()), "nulls": {k: int(v) for k, v in sub.isna().sum().to_dict().items()}, "first_bytes": str(sub_path.read_bytes()[:10]), "header": sub_path.read_text(encoding="utf-8").splitlines()[0]},
    }
    with open(out_dir / "V40_predict_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log("\n=== V40 PREDICT SUMMARY ===")
    log(json.dumps(summary, ensure_ascii=False, indent=2))
    log("\n=== V40 TEST GENERATION PREVIEW ===")
    log(pred_df[["ID", "subset", "prediction"]].head(80).to_string(index=False))
    return sub_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["probe", "train_all", "predict", "all"], default="probe")
    parser.add_argument("--root", default=".")
    parser.add_argument("--out_dir", default="work/v40_mt5_base")
    parser.add_argument("--model_name", default="google/mt5-base")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gen_batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--optimizer", choices=["adamw", "adafactor"], default="adamw")
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--max_source_length", type=int, default=192)
    parser.add_argument("--max_target_length", type=int, default=256)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--length_penalty", type=float, default=1.0)
    parser.add_argument("--no_repeat_ngram_size", type=int, default=3)
    parser.add_argument("--train_limit", type=int, default=0)
    parser.add_argument("--eval_max_rows", type=int, default=1500)
    parser.add_argument("--eval_after_each_epoch", action="store_true", default=True)
    parser.add_argument("--no_eval_after_each_epoch", dest="eval_after_each_epoch", action="store_false")
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no_fp16", action="store_true")
    parser.add_argument("--no_gradient_checkpointing", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    log("=" * 100)
    log("V40 — Supervised Generative QA with all available labeled data")
    log("CONFIG:", json.dumps(vars(args), indent=2, ensure_ascii=False))
    log("=" * 100)
    train_df, valid_df, test_df, sample = load_inputs(root)
    if args.mode == "probe":
        final_dir = train_loop(args, train_df, valid_df=valid_df)
        summary = {"mode": "probe", "model_final": str(final_dir), "train_rows": int(len(train_df)), "valid_rows": int(len(valid_df)), "note": "Probe trained on Train and evaluated on Validation."}
        with open(Path(args.out_dir) / "V40_probe_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        log("\n=== V40 PROBE SUMMARY ===")
        log(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.mode == "train_all":
        all_train = pd.concat([train_df, valid_df], ignore_index=True)
        final_dir = train_loop(args, all_train, valid_df=None)
        summary = {"mode": "train_all", "model_final": str(final_dir), "train_all_rows": int(len(all_train)), "by_subset": all_train["subset"].value_counts().to_dict(), "note": "Final model trained on Train + Validation."}
        with open(Path(args.out_dir) / "V40_train_all_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        log("\n=== V40 TRAIN_ALL SUMMARY ===")
        log(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.mode == "predict":
        predict_mode(args, test_df, sample)
    elif args.mode == "all":
        all_train = pd.concat([train_df, valid_df], ignore_index=True)
        final_dir = train_loop(args, all_train, valid_df=None)
        args.checkpoint = str(final_dir)
        predict_mode(args, test_df, sample)


if __name__ == "__main__":
    main()
