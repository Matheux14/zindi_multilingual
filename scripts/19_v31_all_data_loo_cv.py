
# -*- coding: utf-8 -*-

import os
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

def main():
    import multiprocessing as mp
    mp.freeze_support()

    print("[boot V31] before torch import", flush=True)
    import torch
    print("[boot V31] torch imported", torch.__version__, "cuda=", torch.cuda.is_available(), flush=True)

    import importlib.util
    from pathlib import Path
    import pandas as pd
    import json

    ROOT = Path(".")
    OUT = ROOT / "work/v31_all_data_loo_cv"
    OUT.mkdir(parents=True, exist_ok=True)

    spec = importlib.util.spec_from_file_location("v30", ROOT / "scripts/18_v30_all_data_memory_qa.py")
    v30 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v30)

    class Args:
        model_name = "BAAI/bge-m3"
        device = "cuda"
        batch_size = 8
        chunk_size = 64
        no_embed = False

    args = Args()

    print("=" * 100, flush=True)
    print("V31 ? All-Data Leave-One-Out CV", flush=True)
    print("Memory = Train + Valid ; Queries = Train + Valid ; exclude same ID", flush=True)
    print("=" * 100, flush=True)

    train, valid, test, sample = v30.load_inputs(ROOT)
    all_data = pd.concat([train, valid], ignore_index=True)

    print("all_data:", all_data.shape, all_data["subset"].value_counts().to_dict(), flush=True)

    weights = (0.25, 0.25, 0.50)
    scope = "same_subset"

    pred = v30.predict_memory(
        memory=all_data,
        queries=all_data,
        weights=weights,
        scope=scope,
        model_name=args.model_name,
        device=args.device,
        batch_size=args.batch_size,
        use_embed=True,
        chunk_size=args.chunk_size,
    )

    pred_path = OUT / "V31_all_data_loo_predictions.csv"
    pred.to_csv(pred_path, index=False, encoding="utf-8-sig")

    metrics = v30.score_predictions(pred["pred_answer"].tolist(), all_data["answer"].tolist())

    merged = pred.merge(all_data[["ID", "answer"]], on="ID", how="left")
    by_subset = {}
    for subset, g in merged.groupby("subset"):
        by_subset[subset] = v30.score_predictions(g["pred_answer"].tolist(), g["answer"].tolist())
        by_subset[subset]["n"] = int(len(g))

    summary = {
        "weights": list(weights),
        "scope": scope,
        "n": int(len(all_data)),
        "metrics": metrics,
        "by_subset": by_subset,
        "predictions": str(pred_path),
        "note": "All-data leave-one-out CV. Closest local check to using all available data."
    }

    summary_path = OUT / "V31_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== V31 LOO SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

if __name__ == "__main__":
    main()
