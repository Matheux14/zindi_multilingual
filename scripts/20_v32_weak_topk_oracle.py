# -*- coding: utf-8 -*-
r"""
20_v32_weak_topk_oracle.py

V32 — Weak-subset Top-K Oracle Diagnostic.
Goal:
  Check if the right/good answer exists in the retrieval top-k for weak subsets:
  Aka_Gha, Amh_Eth, Eng_Gha.

Run:
  python -u .\scripts\20_v32_weak_topk_oracle.py

If VRAM/memory issue:
  python -u .\scripts\20_v32_weak_topk_oracle.py --batch_size 6 --chunk_size 48 --topk 30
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

    print("[boot V32] before torch import", flush=True)
    import torch
    print("[boot V32] torch imported", torch.__version__, "cuda=", torch.cuda.is_available(), flush=True)

    import argparse
    import importlib.util
    import json
    from pathlib import Path
    import numpy as np
    import pandas as pd

    ROOT = Path(".")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="work/v32_weak_topk_oracle")
    ap.add_argument("--model_name", default="BAAI/bge-m3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--chunk_size", type=int, default=64)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--weights", default="0.25,0.25,0.50", help="char,word,emb")
    args = ap.parse_args()

    OUT = ROOT / args.out_dir
    OUT.mkdir(parents=True, exist_ok=True)

    spec = importlib.util.spec_from_file_location("v30", ROOT / "scripts/18_v30_all_data_memory_qa.py")
    v30 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v30)

    print("=" * 100, flush=True)
    print("V32 — Weak-subset Top-K Oracle Diagnostic", flush=True)
    print("Memory = Train + Valid ; Queries = weak Train + Valid ; exclude same ID", flush=True)
    print("=" * 100, flush=True)

    train, valid, test, sample = v30.load_inputs(ROOT)
    all_data = pd.concat([train, valid], ignore_index=True)

    weak_subsets = {"Aka_Gha", "Amh_Eth", "Eng_Gha"}
    queries = all_data[all_data["subset"].astype(str).isin(weak_subsets)].reset_index(drop=True)
    memory = all_data.reset_index(drop=True)

    print("memory:", memory.shape, memory["subset"].value_counts().to_dict(), flush=True)
    print("queries:", queries.shape, queries["subset"].value_counts().to_dict(), flush=True)

    weights = tuple(float(x.strip()) for x in args.weights.split(","))
    w_char, w_word, w_emb = weights
    scopes = ["same_subset", "same_lang", "all"]

    mem_q = memory["question"].tolist()
    qry_q = queries["question"].tolist()
    print("Vectorizing TF-IDF...", flush=True)
    char_vec, word_vec = v30.fit_vectorizers(mem_q, qry_q)
    mem_char = char_vec.transform(mem_q)
    qry_char = char_vec.transform(qry_q)
    mem_word = word_vec.transform(mem_q)
    qry_word = word_vec.transform(qry_q)

    model = v30.load_embedder(args.model_name, args.device)
    print("Encoding memory embeddings...", flush=True)
    emb_mem = v30.encode_texts(model, mem_q, batch_size=args.batch_size)
    print("Encoding query embeddings...", flush=True)
    emb_qry = v30.encode_texts(model, qry_q, batch_size=args.batch_size)

    mem_subset = memory["subset"].astype(str).values
    mem_lang = memory["lang"].astype(str).values
    mem_ids = memory["ID"].astype(str).values
    q_subset = queries["subset"].astype(str).values
    q_lang = queries["lang"].astype(str).values
    q_ids = queries["ID"].astype(str).values
    q_answers = queries["answer"].astype(str).values

    all_rows = []

    def make_mask(scope, qi):
        if scope == "same_subset":
            return mem_subset == q_subset[qi]
        if scope == "same_lang":
            return mem_lang == q_lang[qi]
        if scope == "all":
            return np.ones(len(memory), dtype=bool)
        raise ValueError(scope)

    for start in range(0, len(queries), args.chunk_size):
        end = min(start + args.chunk_size, len(queries))
        print(f"Scoring chunk {start}:{end}/{len(queries)}", flush=True)

        sc_char = (qry_char[start:end] @ mem_char.T).toarray().astype(np.float32)
        sc_word = (qry_word[start:end] @ mem_word.T).toarray().astype(np.float32)
        sc_emb = emb_qry[start:end] @ emb_mem.T
        score_base = w_char * sc_char + w_word * sc_word + w_emb * sc_emb

        for ii in range(end - start):
            qi = start + ii
            for scope in scopes:
                row = score_base[ii].copy()
                mask = make_mask(scope, qi)
                row[~mask] = -1e9
                row[mem_ids == q_ids[qi]] = -1e9

                k = min(args.topk, len(row))
                idx = np.argpartition(-row, k-1)[:k]
                idx = idx[np.argsort(-row[idx])]

                for rank, j in enumerate(idx, 1):
                    pred_ans = memory.iloc[j]["answer"]
                    ref_ans = q_answers[qi]
                    r1 = v30.rouge1_f1(pred_ans, ref_ans)
                    rl = v30.rouge_l_f1(pred_ans, ref_ans)
                    all_rows.append({
                        "scope": scope,
                        "query_id": q_ids[qi],
                        "query_subset": q_subset[qi],
                        "query_lang": q_lang[qi],
                        "query": queries.iloc[qi]["question"],
                        "gold_answer": ref_ans,
                        "rank": rank,
                        "score": float(row[j]),
                        "score_char": float(sc_char[ii, j]),
                        "score_word": float(sc_word[ii, j]),
                        "score_emb": float(sc_emb[ii, j]),
                        "retrieved_id": mem_ids[j],
                        "retrieved_subset": mem_subset[j],
                        "retrieved_source": memory.iloc[j]["source"],
                        "retrieved_question": memory.iloc[j]["question"],
                        "pred_answer": pred_ans,
                        "rouge1": r1,
                        "rougeL": rl,
                        "rouge_avg": (r1 + rl) / 2,
                    })

    topk = pd.DataFrame(all_rows)
    topk_path = OUT / "V32_topk_candidates_weak.csv"
    topk.to_csv(topk_path, index=False, encoding="utf-8-sig")

    summary = {
        "weights": list(weights),
        "topk": args.topk,
        "model_name": args.model_name,
        "n_queries": int(len(queries)),
        "candidate_rows": int(len(topk)),
        "topk_file": str(topk_path),
        "by_scope": {},
        "note": "Top1 vs oracle@k on weak subsets. If oracle@k is high, build V33 supervised reranker. If low, retrieval/translation bridge is missing."
    }

    for scope, sg in topk.groupby("scope"):
        top1 = sg[sg["rank"].eq(1)].copy()
        oracle = (
            sg.sort_values(["query_id", "rouge_avg"], ascending=[True, False])
              .groupby("query_id", group_keys=False)
              .head(1)
        )
        summary["by_scope"][scope] = {
            "top1": {
                "rouge1": float(top1["rouge1"].mean()),
                "rougeL": float(top1["rougeL"].mean()),
                "rouge_avg": float(top1["rouge_avg"].mean()),
            },
            "oracle_at_k": {
                "rouge1": float(oracle["rouge1"].mean()),
                "rougeL": float(oracle["rougeL"].mean()),
                "rouge_avg": float(oracle["rouge_avg"].mean()),
            },
            "by_subset": {}
        }
        for subset, ss in sg.groupby("query_subset"):
            t1 = ss[ss["rank"].eq(1)]
            orc = (
                ss.sort_values(["query_id", "rouge_avg"], ascending=[True, False])
                  .groupby("query_id", group_keys=False)
                  .head(1)
            )
            summary["by_scope"][scope]["by_subset"][subset] = {
                "n": int(ss["query_id"].nunique()),
                "top1_rouge_avg": float(t1["rouge_avg"].mean()),
                "oracle_at_k_rouge_avg": float(orc["rouge_avg"].mean()),
                "top1_rougeL": float(t1["rougeL"].mean()),
                "oracle_at_k_rougeL": float(orc["rougeL"].mean()),
            }

    summary_path = OUT / "V32_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== V32 TOPK ORACLE SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
