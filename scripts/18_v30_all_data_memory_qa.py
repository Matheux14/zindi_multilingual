# -*- coding: utf-8 -*-
r"""
18_v30_all_data_memory_qa.py

V30 — All-Data Memory QA with identical submission columns.

Run quick TF-IDF only:
  python -u .\scripts\18_v30_all_data_memory_qa.py --no_embed --grid

Run GPU embeddings:
  python -u .\scripts\18_v30_all_data_memory_qa.py --model_name sentence-transformers/paraphrase-multilingual-mpnet-base-v2 --batch_size 32 --grid

Run stronger GPU model if VRAM OK:
  python -u .\scripts\18_v30_all_data_memory_qa.py --model_name BAAI/bge-m3 --batch_size 16 --grid
"""

from __future__ import annotations

# ---- Windows/PyTorch DLL safety: import torch before numpy/pandas/sklearn/transformers ----
import os
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
print("[boot] before torch import", flush=True)
import torch
print("[boot] torch imported", torch.__version__, "cuda=", torch.cuda.is_available(), flush=True)
# -----------------------------------------------------------------------------------------

from pathlib import Path
import argparse
import json
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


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
    for i in range(len(parts) - 1):
        if parts[i] in {"Eng", "Aka", "Amh", "Lug", "Swa"}:
            return parts[i] + "_" + parts[i+1]
    return "UNK_UNK"


def lang_from_subset(s: str) -> str:
    return str(s).split("_")[0]


def find_file(root: Path, names: List[str]) -> Path:
    for name in names:
        p = root / name
        if p.exists():
            return p
    for name in names:
        hits = list(root.glob(f"**/{name}"))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Could not find any of: {names}")


def detect_question_col(df: pd.DataFrame, role: str) -> str:
    preferred = ["Question", "question", "query", "Query", "input", "Input", "prompt", "Prompt", "text", "Text", "QuestionText", "question_text"]
    for c in preferred:
        if c in df.columns:
            return c

    bad = {"ID", "id", "Answer", "answer", "Target", "target", "Response", "response", "TargetRLF1", "TargetR1F1", "TargetLLM", "subset", "language", "lang"}
    candidates = [c for c in df.columns if c not in bad and not str(c).lower().startswith("target")]
    if not candidates:
        raise ValueError(f"Cannot detect question column for {role}. Columns={df.columns.tolist()}")
    scores = []
    for c in candidates:
        vals = df[c].astype(str).map(norm)
        scores.append((vals.str.len().mean(), vals.nunique(), c))
    scores.sort(reverse=True)
    return scores[0][2]


def detect_answer_col(df: pd.DataFrame, role: str, question_col: str) -> str:
    preferred = ["Answer", "answer", "Target", "target", "Response", "response", "TargetRLF1", "TargetR1F1", "TargetLLM", "label", "Label"]
    for c in preferred:
        if c in df.columns and c != question_col:
            return c

    bad = {"ID", "id", question_col, "subset", "language", "lang"}
    candidates = [c for c in df.columns if c not in bad]
    if not candidates:
        raise ValueError(f"Cannot detect answer column for {role}. Columns={df.columns.tolist()}")
    scores = []
    for c in candidates:
        vals = df[c].astype(str).map(norm)
        scores.append((vals.str.len().mean(), vals.nunique(), c))
    scores.sort(reverse=True)
    return scores[0][2]


def load_inputs(root: Path):
    train_path = find_file(root, ["Train.csv", "train.csv", "train_data.csv"])
    val_path = find_file(root, ["Validation.csv", "validation.csv", "Valid.csv", "valid.csv", "Val.csv", "val.csv"])
    test_path = find_file(root, ["Test.csv", "test.csv", "Test_Set.csv", "test_set.csv"])
    sample_path = find_file(root, ["SampleSubmission.csv", "sample_submission.csv", "Sample_Submission.csv"])

    train = pd.read_csv(train_path)
    val = pd.read_csv(val_path)
    test = pd.read_csv(test_path)
    sample = pd.read_csv(sample_path)

    if "ID" not in train.columns or "ID" not in val.columns or "ID" not in test.columns:
        raise ValueError("Train/Validation/Test must contain ID column.")

    tq = detect_question_col(train, "Train")
    vq = detect_question_col(val, "Validation")
    teq = detect_question_col(test, "Test")
    ta = detect_answer_col(train, "Train", tq)
    va = detect_answer_col(val, "Validation", vq)

    log("Files:")
    log("  train :", train_path, train.shape, "q=", tq, "a=", ta)
    log("  valid :", val_path, val.shape, "q=", vq, "a=", va)
    log("  test  :", test_path, test.shape, "q=", teq)
    log("  sample:", sample_path, sample.shape)

    train_std = pd.DataFrame({
        "ID": train["ID"].astype(str),
        "subset": train["ID"].astype(str).map(subset_from_id),
        "question": train[tq].map(norm),
        "answer": train[ta].map(norm),
        "source": "Train",
    })
    val_std = pd.DataFrame({
        "ID": val["ID"].astype(str),
        "subset": val["ID"].astype(str).map(subset_from_id),
        "question": val[vq].map(norm),
        "answer": val[va].map(norm),
        "source": "Valid",
    })
    test_std = pd.DataFrame({
        "ID": test["ID"].astype(str),
        "subset": test["ID"].astype(str).map(subset_from_id),
        "question": test[teq].map(norm),
        "source": "Test",
    })

    for d in [train_std, val_std, test_std]:
        d["lang"] = d["subset"].map(lang_from_subset)

    train_std = train_std[(train_std["question"] != "") & (train_std["answer"] != "")].reset_index(drop=True)
    val_std = val_std[(val_std["question"] != "") & (val_std["answer"] != "")].reset_index(drop=True)
    test_std = test_std[test_std["question"] != ""].reset_index(drop=True)

    return train_std, val_std, test_std, sample


def rouge1_f1(pred: str, ref: str) -> float:
    pt = re.findall(r"\w+", norm(pred).lower(), flags=re.UNICODE)
    rt = re.findall(r"\w+", norm(ref).lower(), flags=re.UNICODE)
    if not pt or not rt:
        return 0.0
    from collections import Counter
    pc, rc = Counter(pt), Counter(rt)
    overlap = sum(min(pc[k], rc[k]) for k in pc.keys() & rc.keys())
    if overlap == 0:
        return 0.0
    prec = overlap / len(pt)
    rec = overlap / len(rt)
    return 2 * prec * rec / (prec + rec)


def lcs_len(a: List[str], b: List[str]) -> int:
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            if x == y:
                cur.append(prev[j-1] + 1)
            else:
                cur.append(max(prev[j], cur[-1]))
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
    prec = l / len(pt)
    rec = l / len(rt)
    return 2 * prec * rec / (prec + rec)


def score_predictions(preds: List[str], refs: List[str]) -> Dict[str, float]:
    r1 = [rouge1_f1(p, r) for p, r in zip(preds, refs)]
    rl = [rouge_l_f1(p, r) for p, r in zip(preds, refs)]
    avg = [(a + b) / 2 for a, b in zip(r1, rl)]
    return {"rouge1": float(np.mean(r1)), "rougeL": float(np.mean(rl)), "rouge_avg": float(np.mean(avg))}


def load_embedder(model_name: str, device: str):
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        raise RuntimeError(
            "Failed to import sentence-transformers/torch. This is likely a PyTorch DLL/CUDA init issue, "
            "not necessarily a missing sentence-transformers package. Try importing torch at script boot "
            "or restart the terminal."
        ) from e
    log(f"Loading embedding model: {model_name} on {device}")
    return SentenceTransformer(model_name, device=device)


def encode_texts(model, texts: List[str], batch_size: int) -> np.ndarray:
    if model is None:
        return None
    emb = model.encode(texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True, convert_to_numpy=True)
    return emb.astype(np.float32)


def fit_vectorizers(mem_q: List[str], qry_q: List[str]):
    corpus = mem_q + qry_q
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, max_df=0.95, sublinear_tf=True, norm="l2")
    word_vec = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2), min_df=1, max_df=0.98, sublinear_tf=True, norm="l2")
    char_vec.fit(corpus)
    word_vec.fit(corpus)
    return char_vec, word_vec


def scope_mask(q_subset: str, q_lang: str, mem_subset: np.ndarray, mem_lang: np.ndarray, scope: str) -> np.ndarray:
    if scope == "same_subset":
        return mem_subset == q_subset
    if scope == "same_lang":
        return mem_lang == q_lang
    if scope == "same_lang_plus_eng":
        if q_lang == "Eng":
            return mem_lang == "Eng"
        return (mem_subset == q_subset) | (mem_lang == q_lang)
    if scope == "all":
        return np.ones(len(mem_subset), dtype=bool)
    raise ValueError(f"Unknown scope: {scope}")


def predict_memory(memory, queries, weights, scope, model_name, device, batch_size, use_embed, chunk_size=192):
    w_char, w_word, w_emb = weights
    mem_q = memory["question"].tolist()
    qry_q = queries["question"].tolist()

    log(f"Vectorizing TF-IDF: memory={len(mem_q)} queries={len(qry_q)}")
    char_vec, word_vec = fit_vectorizers(mem_q, qry_q)
    mem_char = char_vec.transform(mem_q)
    qry_char = char_vec.transform(qry_q)
    mem_word = word_vec.transform(mem_q)
    qry_word = word_vec.transform(qry_q)

    emb_mem = emb_qry = None
    if use_embed:
        model = load_embedder(model_name, device)
        emb_mem = encode_texts(model, mem_q, batch_size=batch_size)
        emb_qry = encode_texts(model, qry_q, batch_size=batch_size)
    else:
        w_emb = 0.0

    mem_subset = memory["subset"].astype(str).values
    mem_lang = memory["lang"].astype(str).values
    q_subset = queries["subset"].astype(str).values
    q_lang = queries["lang"].astype(str).values
    mem_ids = memory["ID"].astype(str).values

    best_idx = np.full(len(queries), -1, dtype=int)
    best_score = np.full(len(queries), -1e9, dtype=np.float32)
    best_char = np.zeros(len(queries), dtype=np.float32)
    best_word = np.zeros(len(queries), dtype=np.float32)
    best_emb = np.zeros(len(queries), dtype=np.float32)

    for start in range(0, len(queries), chunk_size):
        end = min(start + chunk_size, len(queries))
        log(f"Retrieval chunk {start}:{end}/{len(queries)}")

        sc_char = (qry_char[start:end] @ mem_char.T).toarray().astype(np.float32)
        sc_word = (qry_word[start:end] @ mem_word.T).toarray().astype(np.float32)
        sc_emb = emb_qry[start:end] @ emb_mem.T if use_embed else np.zeros_like(sc_char)
        score = w_char * sc_char + w_word * sc_word + w_emb * sc_emb

        for i in range(end - start):
            qi = start + i
            mask = scope_mask(q_subset[qi], q_lang[qi], mem_subset, mem_lang, scope)
            if not mask.any():
                mask = np.ones(len(memory), dtype=bool)
            row = score[i].copy()
            row[~mask] = -1e9
            same_id = mem_ids == str(queries.iloc[qi]["ID"])
            row[same_id] = -1e9
            j = int(np.argmax(row))
            best_idx[qi] = j
            best_score[qi] = row[j]
            best_char[qi] = sc_char[i, j]
            best_word[qi] = sc_word[i, j]
            best_emb[qi] = sc_emb[i, j] if use_embed else 0.0

    pred = queries[["ID", "subset", "lang", "question"]].copy()
    pred["retrieved_index"] = best_idx
    pred["retrieval_score"] = best_score
    pred["score_char"] = best_char
    pred["score_word"] = best_word
    pred["score_emb"] = best_emb
    pred["retrieved_ID"] = memory.iloc[best_idx]["ID"].values
    pred["retrieved_subset"] = memory.iloc[best_idx]["subset"].values
    pred["retrieved_source"] = memory.iloc[best_idx]["source"].values
    pred["retrieved_question"] = memory.iloc[best_idx]["question"].values
    pred["pred_answer"] = memory.iloc[best_idx]["answer"].values
    return pred


def evaluate_setting(memory, queries, weights, scope, args, tag: str):
    pred = predict_memory(memory, queries, weights, scope, args.model_name, args.device, args.batch_size, not args.no_embed, args.chunk_size)
    metrics = score_predictions(pred["pred_answer"].tolist(), queries["answer"].tolist())
    metrics.update({"tag": tag, "scope": scope, "weights": list(weights), "n_queries": int(len(queries))})
    by = {}
    merged = pred.merge(queries[["ID", "answer"]], on="ID", how="left")
    for subset, g in merged.groupby("subset"):
        by[subset] = score_predictions(g["pred_answer"].tolist(), g["answer"].tolist())
        by[subset]["n"] = int(len(g))
    metrics["by_subset"] = by
    return pred, metrics


def write_submission(sample, test_pred, out_path: Path):
    ans = dict(zip(test_pred["ID"].astype(str), test_pred["pred_answer"].astype(str)))
    out = sample.copy()
    for col in ["TargetRLF1", "TargetR1F1", "TargetLLM"]:
        if col not in out.columns:
            raise ValueError(f"SampleSubmission missing {col}")
        out[col] = out["ID"].astype(str).map(ans).fillna(out[col].astype(str))
    out = out[["ID", "TargetRLF1", "TargetR1F1", "TargetLLM"]]
    out.to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out_dir", default="work/v30_all_data_memory_qa")
    ap.add_argument("--model_name", default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--chunk_size", type=int, default=192)
    ap.add_argument("--no_embed", action="store_true")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--final_scope", default=None, choices=["same_subset", "same_lang", "same_lang_plus_eng", "all"])
    ap.add_argument("--final_weights", default=None, help="comma-separated char,word,emb e.g. 0.45,0.25,0.30")
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    log("=" * 100)
    log("V30 — All-Data Memory QA — identical columns")
    log("OUT:", out_dir.resolve())
    log("CONFIG:", json.dumps(vars(args), indent=2, ensure_ascii=False))
    log("=" * 100)

    train, valid, test, sample = load_inputs(root)
    log("\nData summary:")
    log("Train:", train.shape, train["subset"].value_counts().to_dict())
    log("Valid:", valid.shape, valid["subset"].value_counts().to_dict())
    log("Test :", test.shape, test["subset"].value_counts().to_dict())

    if args.grid:
        weight_grid = [
            (0.70, 0.30, 0.00) if args.no_embed else (0.45, 0.25, 0.30),
            (0.60, 0.30, 0.10) if not args.no_embed else (0.60, 0.40, 0.00),
            (0.50, 0.40, 0.10) if not args.no_embed else (0.50, 0.50, 0.00),
            (0.35, 0.25, 0.40) if not args.no_embed else (0.80, 0.20, 0.00),
            (0.25, 0.25, 0.50) if not args.no_embed else (0.40, 0.60, 0.00),
        ]
        scopes = ["same_subset", "same_lang", "same_lang_plus_eng"]
    else:
        weight_grid = [(0.45, 0.25, 0.30)] if not args.no_embed else [(0.70, 0.30, 0.00)]
        scopes = ["same_lang_plus_eng"]

    results = []
    pred_files = []

    for scope in scopes:
        for weights in weight_grid:
            if args.no_embed and weights[2] > 0:
                continue
            tag = f"scope={scope}__w={weights[0]:.2f}_{weights[1]:.2f}_{weights[2]:.2f}"
            log("\n" + "-" * 100)
            log("VALIDATION SETTING:", tag)
            pred, metrics = evaluate_setting(train, valid, weights, scope, args, tag=tag)
            results.append(metrics)
            safe_tag = re.sub(r"[^A-Za-z0-9_.=-]+", "_", tag)
            pred_path = out_dir / f"V30_valid_predictions__{safe_tag}.csv"
            pred.to_csv(pred_path, index=False, encoding="utf-8-sig")
            pred_files.append(str(pred_path))
            log("Metrics:", json.dumps(metrics, indent=2, ensure_ascii=False))

    res_df = pd.DataFrame([{
        "tag": r["tag"], "scope": r["scope"], "weights": json.dumps(r["weights"]),
        "n_queries": r["n_queries"], "rouge1": r["rouge1"], "rougeL": r["rougeL"], "rouge_avg": r["rouge_avg"]
    } for r in results]).sort_values("rouge_avg", ascending=False)

    res_path = out_dir / "V30_validation_grid_results.csv"
    res_df.to_csv(res_path, index=False, encoding="utf-8-sig")

    best = res_df.iloc[0].to_dict()
    best_scope = args.final_scope or best["scope"]
    best_weights = tuple(float(x.strip()) for x in args.final_weights.split(",")) if args.final_weights else tuple(json.loads(best["weights"]))

    log("\n" + "=" * 100)
    log("BEST VALIDATION SETTING")
    log(json.dumps(best, indent=2, ensure_ascii=False))
    log("FINAL scope:", best_scope, "weights:", best_weights)

    memory_all = pd.concat([train, valid], ignore_index=True)
    log("\nFINAL RETRIEVAL ON TEST with memory Train+Valid:", memory_all.shape)
    test_pred = predict_memory(memory_all, test, best_weights, best_scope, args.model_name, args.device, args.batch_size, not args.no_embed, args.chunk_size)

    review_path = out_dir / "V30_test_retrieval_review.csv"
    test_pred.to_csv(review_path, index=False, encoding="utf-8-sig")

    sub_path = out_dir / "SUBMISSION_V30_ALLDATA_MEMORY_IDENTICAL_NO_BOM.csv"
    sub = write_submission(sample, test_pred, sub_path)

    summary = {
        "validation_results": str(res_path),
        "valid_prediction_files": pred_files,
        "best_validation": best,
        "final_scope": best_scope,
        "final_weights": list(best_weights),
        "test_review": str(review_path),
        "submission": str(sub_path),
        "submission_shape": list(sub.shape),
        "test_retrieved_by_source": test_pred["retrieved_source"].value_counts().to_dict(),
        "test_retrieved_by_subset": test_pred["retrieved_subset"].value_counts().to_dict(),
        "note": "All final answers copied identically into TargetRLF1, TargetR1F1, TargetLLM.",
    }

    summary_path = out_dir / "V30_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    log("\n=== V30 SUMMARY ===")
    log(json.dumps(summary, indent=2, ensure_ascii=False))
    log("\nTechnical validation:")
    log("submission:", sub_path)
    log("shape:", sub.shape)
    log("columns:", sub.columns.tolist())
    log("IDs unique:", sub["ID"].nunique())
    log("nulls:", sub.isna().sum().to_dict())
    log("first bytes:", sub_path.read_bytes()[:10])
    log("header:", sub_path.read_text(encoding="utf-8").splitlines()[0])


if __name__ == "__main__":
    main()
