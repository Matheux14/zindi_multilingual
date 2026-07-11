# -*- coding: utf-8 -*-
r"""
22_v34_pivot_guided_same_subset.py

V34 — Pivot-guided SAME-SUBSET Memory QA.

Why V33 failed:
  Translating Aka/Amh questions to English and retrieving English answers destroys ROUGE,
  because expected answers remain in the target language.

V34 uses the English pivot ONLY to improve question matching.
Final answer is ALWAYS copied from the same subset as the query.

Requires V33 pivot caches:
  work/v33_nllb_pivot_memory/V33_all_data_pivot_questions.csv
  work/v33_nllb_pivot_memory/V33_test_pivot_questions.csv

Run CV:
  python -u .\scripts\22_v34_pivot_guided_same_subset.py --mode cv

Run final only if CV improves strongly:
  python -u .\scripts\22_v34_pivot_guided_same_subset.py --mode final --final_setting mix_50_50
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

    print("[boot V34] before torch import", flush=True)
    import torch
    print("[boot V34] torch imported", torch.__version__, "cuda=", torch.cuda.is_available(), flush=True)

    import argparse
    import importlib.util
    import json
    from pathlib import Path
    import numpy as np
    import pandas as pd

    ROOT = Path(".")
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cv", "final", "both"], default="cv")
    ap.add_argument("--out_dir", default="work/v34_pivot_guided_same_subset")
    ap.add_argument("--pivot_dir", default="work/v33_nllb_pivot_memory")
    ap.add_argument("--model_name", default="BAAI/bge-m3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--chunk_size", type=int, default=64)
    ap.add_argument("--final_setting", default=None)
    args = ap.parse_args()

    OUT = ROOT / args.out_dir
    OUT.mkdir(parents=True, exist_ok=True)

    spec = importlib.util.spec_from_file_location("v30", ROOT / "scripts/18_v30_all_data_memory_qa.py")
    v30 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v30)

    print("=" * 100, flush=True)
    print("V34 — Pivot-guided SAME-SUBSET Memory QA", flush=True)
    print("Pivot helps matching; answer stays in target subset/language.", flush=True)
    print("=" * 100, flush=True)

    train, valid, test, sample = v30.load_inputs(ROOT)

    pivot_dir = ROOT / args.pivot_dir
    all_pivot_path = pivot_dir / "V33_all_data_pivot_questions.csv"
    test_pivot_path = pivot_dir / "V33_test_pivot_questions.csv"

    if not all_pivot_path.exists():
        raise FileNotFoundError(f"Missing {all_pivot_path}. Run V33 CV once to create pivot cache.")
    if not test_pivot_path.exists() and args.mode in {"final", "both"}:
        raise FileNotFoundError(f"Missing {test_pivot_path}. Run V33 once to create test pivot cache.")

    all_data = pd.read_csv(all_pivot_path)
    all_data["question"] = all_data["question"].map(v30.norm)
    all_data["pivot_question"] = all_data["pivot_question"].map(v30.norm)
    all_data["answer"] = all_data["answer"].map(v30.norm)
    all_data["subset"] = all_data["subset"].astype(str)
    all_data["lang"] = all_data["lang"].astype(str)

    weak_subsets = {"Aka_Gha", "Amh_Eth", "Eng_Gha"}

    settings = {
        "orig_only":       (0.25, 0.25, 0.50, 0.00, 0.00, 0.00),
        "pivot_only":      (0.00, 0.00, 0.00, 0.25, 0.25, 0.50),
        "mix_50_50":       (0.125, 0.125, 0.25, 0.125, 0.125, 0.25),
        "pivot_heavy":     (0.075, 0.075, 0.15, 0.175, 0.175, 0.35),
        "orig_heavy":      (0.175, 0.175, 0.35, 0.075, 0.075, 0.15),
        "pivot_emb_heavy": (0.10, 0.10, 0.15, 0.10, 0.10, 0.45),
    }

    def prepare_mats(memory, queries):
        print("Fitting original TF-IDF...", flush=True)
        ocv, owv = v30.fit_vectorizers(memory["question"].tolist(), queries["question"].tolist())
        mem_oc = ocv.transform(memory["question"].tolist())
        qry_oc = ocv.transform(queries["question"].tolist())
        mem_ow = owv.transform(memory["question"].tolist())
        qry_ow = owv.transform(queries["question"].tolist())

        print("Fitting pivot TF-IDF...", flush=True)
        pcv, pwv = v30.fit_vectorizers(memory["pivot_question"].tolist(), queries["pivot_question"].tolist())
        mem_pc = pcv.transform(memory["pivot_question"].tolist())
        qry_pc = pcv.transform(queries["pivot_question"].tolist())
        mem_pw = pwv.transform(memory["pivot_question"].tolist())
        qry_pw = pwv.transform(queries["pivot_question"].tolist())

        print("Loading embedder:", args.model_name, flush=True)
        model = v30.load_embedder(args.model_name, args.device)

        print("Encoding original memory...", flush=True)
        mem_oe = v30.encode_texts(model, memory["question"].tolist(), batch_size=args.batch_size)
        print("Encoding original queries...", flush=True)
        qry_oe = v30.encode_texts(model, queries["question"].tolist(), batch_size=args.batch_size)
        print("Encoding pivot memory...", flush=True)
        mem_pe = v30.encode_texts(model, memory["pivot_question"].tolist(), batch_size=args.batch_size)
        print("Encoding pivot queries...", flush=True)
        qry_pe = v30.encode_texts(model, queries["pivot_question"].tolist(), batch_size=args.batch_size)

        return {
            "mem_oc": mem_oc, "qry_oc": qry_oc,
            "mem_ow": mem_ow, "qry_ow": qry_ow,
            "mem_pc": mem_pc, "qry_pc": qry_pc,
            "mem_pw": mem_pw, "qry_pw": qry_pw,
            "mem_oe": mem_oe, "qry_oe": qry_oe,
            "mem_pe": mem_pe, "qry_pe": qry_pe,
        }

    def retrieve(memory, queries, setting_names):
        mats = prepare_mats(memory, queries)

        mem_subset = memory["subset"].astype(str).values
        mem_ids = memory["ID"].astype(str).values
        q_subset = queries["subset"].astype(str).values
        q_ids = queries["ID"].astype(str).values

        best = {name: {"idx": np.full(len(queries), -1, dtype=int), "score": np.full(len(queries), -1e9, dtype=np.float32)}
                for name in setting_names}

        for start in range(0, len(queries), args.chunk_size):
            end = min(start + args.chunk_size, len(queries))
            print(f"Retrieval chunk {start}:{end}/{len(queries)}", flush=True)

            sc_oc = (mats["qry_oc"][start:end] @ mats["mem_oc"].T).toarray().astype(np.float32)
            sc_ow = (mats["qry_ow"][start:end] @ mats["mem_ow"].T).toarray().astype(np.float32)
            sc_pc = (mats["qry_pc"][start:end] @ mats["mem_pc"].T).toarray().astype(np.float32)
            sc_pw = (mats["qry_pw"][start:end] @ mats["mem_pw"].T).toarray().astype(np.float32)
            sc_oe = mats["qry_oe"][start:end] @ mats["mem_oe"].T
            sc_pe = mats["qry_pe"][start:end] @ mats["mem_pe"].T

            for ii in range(end - start):
                qi = start + ii
                mask = mem_subset == q_subset[qi]
                same_id = mem_ids == q_ids[qi]

                for name in setting_names:
                    w = settings[name]
                    row = (
                        w[0] * sc_oc[ii] + w[1] * sc_ow[ii] + w[2] * sc_oe[ii] +
                        w[3] * sc_pc[ii] + w[4] * sc_pw[ii] + w[5] * sc_pe[ii]
                    )
                    row = row.copy()
                    row[~mask] = -1e9
                    row[same_id] = -1e9
                    j = int(np.argmax(row))
                    best[name]["idx"][qi] = j
                    best[name]["score"][qi] = row[j]

        outputs = {}
        for name in setting_names:
            idx = best[name]["idx"]
            pred = queries[["ID", "subset", "lang", "question", "pivot_question"]].copy()
            pred["setting"] = name
            pred["retrieval_score"] = best[name]["score"]
            pred["retrieved_ID"] = memory.iloc[idx]["ID"].values
            pred["retrieved_subset"] = memory.iloc[idx]["subset"].values
            pred["retrieved_source"] = memory.iloc[idx]["source"].values
            pred["retrieved_question"] = memory.iloc[idx]["question"].values
            pred["retrieved_pivot_question"] = memory.iloc[idx]["pivot_question"].values
            pred["pred_answer"] = memory.iloc[idx]["answer"].values
            outputs[name] = pred

        return outputs

    summary = {
        "settings": settings,
        "source_pivot_cache": str(all_pivot_path),
        "note": "Same-subset answer selection. Pivot is used only for matching, never as answer language."
    }

    if args.mode in {"cv", "both"}:
        memory = all_data.copy().reset_index(drop=True)
        queries = all_data[all_data["subset"].isin(weak_subsets)].copy().reset_index(drop=True)

        print("CV memory:", memory.shape, memory["subset"].value_counts().to_dict(), flush=True)
        print("CV queries:", queries.shape, queries["subset"].value_counts().to_dict(), flush=True)

        outputs = retrieve(memory, queries, list(settings.keys()))

        cv_results = {}
        rows = []
        for name, pred in outputs.items():
            pred_path = OUT / f"V34_cv_predictions_{name}.csv"
            pred.to_csv(pred_path, index=False, encoding="utf-8-sig")

            metrics = v30.score_predictions(pred["pred_answer"].tolist(), queries["answer"].tolist())
            merged = pred.merge(queries[["ID", "answer"]], on="ID", how="left")

            by_subset = {}
            for subset, g in merged.groupby("subset"):
                by_subset[subset] = v30.score_predictions(g["pred_answer"].tolist(), g["answer"].tolist())
                by_subset[subset]["n"] = int(len(g))

            cv_results[name] = {"predictions": str(pred_path), "metrics": metrics, "by_subset": by_subset}
            rows.append({"setting": name, "rouge1": metrics["rouge1"], "rougeL": metrics["rougeL"], "rouge_avg": metrics["rouge_avg"]})

        cv_table = pd.DataFrame(rows).sort_values("rouge_avg", ascending=False)
        cv_table_path = OUT / "V34_cv_results.csv"
        cv_table.to_csv(cv_table_path, index=False, encoding="utf-8-sig")
        best_setting = str(cv_table.iloc[0]["setting"])

        summary["cv_results_table"] = str(cv_table_path)
        summary["best_setting"] = best_setting
        summary["cv"] = cv_results

        print("\n=== V34 CV RESULTS ===", flush=True)
        print(cv_table.to_string(index=False), flush=True)
        print("\n=== V34 BEST SETTING ===", best_setting, flush=True)
        print(json.dumps(cv_results[best_setting], ensure_ascii=False, indent=2), flush=True)

    if args.mode in {"final", "both"}:
        test_pivot_path = ROOT / args.pivot_dir / "V33_test_pivot_questions.csv"
        if not test_pivot_path.exists():
            raise FileNotFoundError(f"Missing {test_pivot_path}. Run V33 to create test pivot cache.")

        final_setting = args.final_setting
        if final_setting is None:
            summary_path_prev = OUT / "V34_summary.json"
            if summary_path_prev.exists():
                old = json.loads(summary_path_prev.read_text(encoding="utf-8"))
                final_setting = old.get("best_setting")
            final_setting = final_setting or "mix_50_50"

        if final_setting not in settings:
            raise ValueError(f"Unknown final_setting={final_setting}. Available={list(settings)}")

        test_pivot = pd.read_csv(test_pivot_path)
        test_pivot["question"] = test_pivot["question"].map(v30.norm)
        test_pivot["pivot_question"] = test_pivot["pivot_question"].map(v30.norm)
        test_pivot["subset"] = test_pivot["subset"].astype(str)
        test_pivot["lang"] = test_pivot["lang"].astype(str)

        memory = all_data.copy().reset_index(drop=True)
        queries = test_pivot.copy().reset_index(drop=True)

        print("FINAL memory:", memory.shape, memory["subset"].value_counts().to_dict(), flush=True)
        print("FINAL queries:", queries.shape, queries["subset"].value_counts().to_dict(), flush=True)
        print("FINAL setting:", final_setting, flush=True)

        outputs = retrieve(memory, queries, [final_setting])
        pred_test = outputs[final_setting]

        review_path = OUT / f"V34_test_retrieval_review_{final_setting}.csv"
        pred_test.to_csv(review_path, index=False, encoding="utf-8-sig")

        sub_path = OUT / f"SUBMISSION_V34_PIVOT_GUIDED_SAME_SUBSET_{final_setting.upper()}_IDENTICAL_NO_BOM.csv"
        sub = v30.write_submission(sample, pred_test, sub_path)

        summary["final"] = {
            "setting": final_setting,
            "test_review": str(review_path),
            "submission": str(sub_path),
            "submission_shape": list(sub.shape),
            "retrieved_by_source": pred_test["retrieved_source"].value_counts().to_dict(),
            "retrieved_by_subset": pred_test["retrieved_subset"].value_counts().to_dict(),
            "note": "Identical columns. Answers selected from same subset as test query."
        }

        print("\n=== V34 FINAL SUMMARY ===", flush=True)
        print(json.dumps(summary["final"], ensure_ascii=False, indent=2), flush=True)

    summary_path = OUT / "V34_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== V34 GLOBAL SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
