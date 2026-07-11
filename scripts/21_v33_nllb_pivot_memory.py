# -*- coding: utf-8 -*-
r"""
21_v33_nllb_pivot_memory.py

V33 — NLLB English-pivot Memory QA for weak subsets.

Use only if external pretrained translation models are allowed by the competition rules.

Run CV:
  python -u .\scripts\21_v33_nllb_pivot_memory.py --mode cv

Run final after CV is good:
  python -u .\scripts\21_v33_nllb_pivot_memory.py --mode final
"""

import os
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


def main():
    import multiprocessing as mp
    mp.freeze_support()

    import argparse
    import importlib.util
    import json
    from pathlib import Path

    print("[boot V33] before torch import", flush=True)
    import torch
    print("[boot V33] torch imported", torch.__version__, "cuda=", torch.cuda.is_available(), flush=True)

    import pandas as pd
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    ROOT = Path(".")
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cv", "final", "both"], default="cv")
    ap.add_argument("--out_dir", default="work/v33_nllb_pivot_memory")
    ap.add_argument("--nllb_model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--embed_model", default="BAAI/bge-m3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--trans_batch_size", type=int, default=8)
    ap.add_argument("--embed_batch_size", type=int, default=8)
    ap.add_argument("--chunk_size", type=int, default=64)
    ap.add_argument("--max_length", type=int, default=160)
    ap.add_argument("--weights", default="0.25,0.25,0.50")
    args = ap.parse_args()

    OUT = ROOT / args.out_dir
    OUT.mkdir(parents=True, exist_ok=True)

    spec = importlib.util.spec_from_file_location("v30", ROOT / "scripts/18_v30_all_data_memory_qa.py")
    v30 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v30)

    print("=" * 100, flush=True)
    print("V33 — NLLB English-pivot Memory QA", flush=True)
    print("External pretrained translation model. Use only if rules allow.", flush=True)
    print("=" * 100, flush=True)

    train, valid, test, sample = v30.load_inputs(ROOT)
    all_data = pd.concat([train, valid], ignore_index=True)

    weak_subsets = {"Aka_Gha", "Amh_Eth", "Eng_Gha"}
    src_lang = {"Aka": "aka_Latn", "Amh": "amh_Ethi", "Eng": "eng_Latn", "Lug": "lug_Latn", "Swa": "swh_Latn"}
    tgt_lang = "eng_Latn"

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")

    print("Loading NLLB:", args.nllb_model, "device=", device, flush=True)
    tok = AutoTokenizer.from_pretrained(args.nllb_model)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    mt = AutoModelForSeq2SeqLM.from_pretrained(args.nllb_model, torch_dtype=dtype).to(device)
    mt.eval()

    def translate_batch(texts, src_code):
        if not texts:
            return []
        tok.src_lang = src_code
        forced_bos = tok.convert_tokens_to_ids(tgt_lang)
        outs = []
        for start in range(0, len(texts), args.trans_batch_size):
            end = min(start + args.trans_batch_size, len(texts))
            batch = [v30.norm(t) for t in texts[start:end]]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=args.max_length).to(device)
            with torch.no_grad():
                gen = mt.generate(**enc, forced_bos_token_id=forced_bos, max_new_tokens=args.max_length, num_beams=2)
            outs.extend([v30.norm(x) for x in tok.batch_decode(gen, skip_special_tokens=True)])
            print(f"translated {end}/{len(texts)} src={src_code}", flush=True)
        return outs

    def add_pivot(df, name):
        cache = OUT / f"V33_{name}_pivot_questions.csv"
        if cache.exists():
            print("Loading pivot cache:", cache, flush=True)
            return pd.read_csv(cache)

        x = df.copy().reset_index(drop=True)
        x["pivot_question"] = x["question"].astype(str)
        for lang, code in src_lang.items():
            if lang == "Eng":
                continue
            mask = x["lang"].astype(str).eq(lang)
            if not mask.any():
                continue
            texts = x.loc[mask, "question"].tolist()
            print(f"Translating {name}: lang={lang} rows={len(texts)}", flush=True)
            x.loc[mask, "pivot_question"] = translate_batch(texts, code)

        x.to_csv(cache, index=False, encoding="utf-8-sig")
        print("Saved pivot cache:", cache, flush=True)
        return x

    all_pivot = add_pivot(all_data, "all_data")
    test_pivot = add_pivot(test, "test")

    bridge_memory = all_pivot[
        all_pivot["lang"].astype(str).eq("Eng") |
        all_pivot["subset"].astype(str).isin({"Aka_Gha", "Amh_Eth"})
    ].copy().reset_index(drop=True)
    bridge_memory["question_original"] = bridge_memory["question"]
    bridge_memory["question"] = bridge_memory["pivot_question"]

    weak_queries = all_pivot[all_pivot["subset"].astype(str).isin(weak_subsets)].copy().reset_index(drop=True)
    weak_queries["question_original"] = weak_queries["question"]
    weak_queries["question"] = weak_queries["pivot_question"]

    weights = tuple(float(x.strip()) for x in args.weights.split(","))

    summary = {
        "nllb_model": args.nllb_model,
        "embed_model": args.embed_model,
        "weights": list(weights),
        "bridge_memory_rows": int(len(bridge_memory)),
        "weak_cv_query_rows": int(len(weak_queries)),
        "note": "Aka/Amh questions pivoted to English; memory = English rows + translated weak rows."
    }

    if args.mode in {"cv", "both"}:
        print("\n" + "=" * 100, flush=True)
        print("V33 CV: weak all-data LOO on English pivot", flush=True)
        print("bridge_memory:", bridge_memory.shape, bridge_memory["subset"].value_counts().to_dict(), flush=True)
        print("weak_queries :", weak_queries.shape, weak_queries["subset"].value_counts().to_dict(), flush=True)

        pred = v30.predict_memory(
            memory=bridge_memory,
            queries=weak_queries,
            weights=weights,
            scope="all",
            model_name=args.embed_model,
            device=args.device,
            batch_size=args.embed_batch_size,
            use_embed=True,
            chunk_size=args.chunk_size,
        )

        pred_path = OUT / "V33_cv_weak_pivot_predictions.csv"
        pred.to_csv(pred_path, index=False, encoding="utf-8-sig")

        metrics = v30.score_predictions(pred["pred_answer"].tolist(), weak_queries["answer"].tolist())
        merged = pred.merge(weak_queries[["ID", "answer", "question_original", "pivot_question"]], on="ID", how="left")
        by_subset = {}
        for subset, g in merged.groupby("subset"):
            by_subset[subset] = v30.score_predictions(g["pred_answer"].tolist(), g["answer"].tolist())
            by_subset["n"] = int(len(g)) if isinstance(by_subset.get(subset), dict) else None
            by_subset[subset]["n"] = int(len(g))

        summary["cv"] = {"predictions": str(pred_path), "metrics": metrics, "by_subset": by_subset}
        print("\n=== V33 CV SUMMARY ===", flush=True)
        print(json.dumps(summary["cv"], ensure_ascii=False, indent=2), flush=True)

    if args.mode in {"final", "both"}:
        print("\n" + "=" * 100, flush=True)
        print("V33 FINAL: test retrieval on English pivot", flush=True)

        test_all = test_pivot.copy()
        test_all["question_original"] = test_all["question"]
        test_all["question"] = test_all["pivot_question"]

        pred_test = v30.predict_memory(
            memory=bridge_memory,
            queries=test_all,
            weights=weights,
            scope="all",
            model_name=args.embed_model,
            device=args.device,
            batch_size=args.embed_batch_size,
            use_embed=True,
            chunk_size=args.chunk_size,
        )

        review_path = OUT / "V33_test_pivot_retrieval_review.csv"
        pred_test.to_csv(review_path, index=False, encoding="utf-8-sig")

        sub_path = OUT / "SUBMISSION_V33_NLLB_PIVOT_MEMORY_IDENTICAL_NO_BOM.csv"
        sub = v30.write_submission(sample, pred_test, sub_path)

        summary["final"] = {
            "test_review": str(review_path),
            "submission": str(sub_path),
            "submission_shape": list(sub.shape),
            "retrieved_by_source": pred_test["retrieved_source"].value_counts().to_dict(),
            "retrieved_by_subset": pred_test["retrieved_subset"].value_counts().to_dict(),
        }
        print("\n=== V33 FINAL SUMMARY ===", flush=True)
        print(json.dumps(summary["final"], ensure_ascii=False, indent=2), flush=True)

    summary_path = OUT / "V33_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== V33 GLOBAL SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
