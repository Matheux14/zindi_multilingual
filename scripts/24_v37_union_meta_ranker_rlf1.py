# -*- coding: utf-8 -*-
r"""
24_v37_union_meta_ranker_rlf1.py

V37 — Union Candidate Pool + Meta-Ranker TargetRLF1-only.

Goal:
  Stop relying on one candidate source.
  Build one union of all strong candidate pools, train a CPU meta-ranker on validation
  candidates with gold ROUGE-L, then apply to test candidates and overlay only TargetRLF1.

Important:
  - CPU-only, no torch.
  - Does NOT touch TargetR1F1 or TargetLLM.
  - Designed to produce multiple threshold variants for controlled leaderboard testing.
  - Uses internal generated candidate files already present in work/.

Main training source:
  work/v21_delta_ranker_rlf1/V21_val_scored_pairs.csv

Main test sources:
  V21_test_scored_pairs.csv
  V21_test_top1_pairs.csv
  V20_test_scored_candidates.csv
  V17_test_scored_candidates.csv
  V16_test_scored_candidates.csv
  V13_ALL_RERANKED_PAIRS.csv
  v11_known_pool_candidate_bank_features.csv
  v10 test candidate banks

Run:
  python -u .\scripts\24_v37_union_meta_ranker_rlf1.py

Outputs:
  work/v37_union_meta_ranker_rlf1/
    V37_val_training_pool.csv
    V37_test_union_pool_scored.csv
    V37_test_top_by_query.csv
    SUBMISSION_V37A_ULTRA_SAFE_RLF1_ONLY_NO_BOM.csv
    SUBMISSION_V37B_SAFE_RLF1_ONLY_NO_BOM.csv
    SUBMISSION_V37C_MEDIUM_RLF1_ONLY_NO_BOM.csv
    V37_summary.json
"""

from __future__ import annotations

from pathlib import Path
import json
import re
import warnings
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")


ROOT = Path(".")
OUT = ROOT / "work/v37_union_meta_ranker_rlf1"
OUT.mkdir(parents=True, exist_ok=True)


def norm(x) -> str:
    if pd.isna(x):
        return ""
    return " ".join(str(x).replace("\n", " ").replace("\r", " ").split()).strip()


def subset_from_id(x: str) -> str:
    parts = str(x).split("_")
    if len(parts) >= 5 and parts[0] == "ID":
        return parts[2] + "_" + parts[3]
    return "UNK_UNK"


def load_csv(path: str | Path, nrows=None):
    p = ROOT / path if not isinstance(path, Path) else path
    if not p.exists():
        return None
    try:
        return pd.read_csv(p, nrows=nrows)
    except Exception as e:
        print(f"[skip] cannot read {p}: {e}", flush=True)
        return None


def find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def standardize_candidate_df(df: pd.DataFrame, source_name: str, is_val: bool) -> pd.DataFrame:
    """Map many historical formats into one candidate schema."""
    if df is None or len(df) == 0:
        return pd.DataFrame()

    qid_col = find_col(df, ["query_id", "ID", "id"])
    subset_col = find_col(df, ["subset", "query_subset"])
    q_col = find_col(df, ["query_input", "query", "question", "input", "Question"])
    cand_q_col = find_col(df, ["candidate_question", "retrieved_question"])
    cand_a_col = find_col(df, ["candidate_answer", "pred_answer", "TargetRLF1", "answer"])

    if qid_col is None or cand_a_col is None:
        return pd.DataFrame()

    out = pd.DataFrame()
    out["query_id"] = df[qid_col].astype(str)
    out["subset"] = df[subset_col].astype(str) if subset_col else out["query_id"].map(subset_from_id)
    out["query_input"] = df[q_col].map(norm) if q_col else ""
    out["candidate_question"] = df[cand_q_col].map(norm) if cand_q_col else ""
    out["candidate_answer"] = df[cand_a_col].map(norm)
    out["source_file"] = source_name

    # Gold columns for validation.
    gold_col = find_col(df, ["gold_output", "output", "gold_answer", "answer_true"])
    if is_val and gold_col:
        out["gold_output"] = df[gold_col].map(norm)

    # Preserve known numeric features.
    for c in df.columns:
        if c in {qid_col, subset_col, q_col, cand_q_col, cand_a_col, gold_col}:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            out[f"f_{c}"] = pd.to_numeric(df[c], errors="coerce")
        else:
            # Some numeric columns may be read as object.
            maybe = pd.to_numeric(df[c], errors="coerce")
            if maybe.notna().mean() > 0.80:
                out[f"f_{c}"] = maybe

    # If val target is already present.
    for target_col in ["rougeL", "candidate_rougeL", "rouge_l", "rl"]:
        if target_col in df.columns:
            out["target_rougeL"] = pd.to_numeric(df[target_col], errors="coerce")
            break

    for target_col in ["rouge1", "candidate_rouge1", "r1"]:
        if target_col in df.columns:
            out["target_rouge1"] = pd.to_numeric(df[target_col], errors="coerce")
            break

    if "target_rougeL" in out.columns and "target_rouge1" in out.columns:
        out["target_rouge_avg"] = (out["target_rougeL"] + out["target_rouge1"]) / 2

    # Text/shape features.
    out["ans_len"] = out["candidate_answer"].str.len()
    out["ans_words"] = out["candidate_answer"].str.split().str.len()
    out["q_len"] = out["query_input"].str.len()
    out["q_words"] = out["query_input"].str.split().str.len()
    out["candq_len"] = out["candidate_question"].str.len()
    out["candq_words"] = out["candidate_question"].str.split().str.len()
    out["ans_q_len_ratio"] = out["ans_len"] / (out["q_len"] + 1)
    out["same_subset_candidate"] = 0
    if "candidate_subset" in df.columns:
        out["candidate_subset"] = df["candidate_subset"].astype(str)
        out["same_subset_candidate"] = (out["candidate_subset"] == out["subset"]).astype(int)
    else:
        out["candidate_subset"] = ""

    # Dedup key helper
    out["answer_norm"] = out["candidate_answer"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    out = out[(out["query_id"] != "") & (out["candidate_answer"] != "")].copy()

    return out


def rouge1_f1(pred, ref):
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
            if x == y:
                cur.append(prev[j-1] + 1)
            else:
                cur.append(max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l_f1(pred, ref):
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


def score_rows_with_gold(df):
    if "gold_output" not in df.columns:
        return df
    mask = df["gold_output"].map(norm).ne("")
    if "target_rougeL" not in df.columns or df["target_rougeL"].isna().mean() > 0.50:
        vals_l = []
        vals_1 = []
        for p, r in zip(df.loc[mask, "candidate_answer"], df.loc[mask, "gold_output"]):
            vals_l.append(rouge_l_f1(p, r))
            vals_1.append(rouge1_f1(p, r))
        df.loc[mask, "target_rougeL"] = vals_l
        df.loc[mask, "target_rouge1"] = vals_1
        df.loc[mask, "target_rouge_avg"] = (df.loc[mask, "target_rougeL"] + df.loc[mask, "target_rouge1"]) / 2
    return df


def load_candidate_union(paths, is_val):
    parts = []
    for path in paths:
        df = load_csv(path)
        if df is None:
            continue
        std = standardize_candidate_df(df, str(path), is_val=is_val)
        if len(std):
            print(f"[load] {path}: raw={df.shape} std={std.shape}", flush=True)
            parts.append(std)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True, sort=False)

    # Deduplicate by query + answer, keep row with most numeric info / strongest obvious score.
    out["num_feature_count"] = out.filter(regex="^f_").notna().sum(axis=1)
    sort_cols = ["query_id", "answer_norm", "num_feature_count"]
    out = (
        out.sort_values(sort_cols, ascending=[True, True, False])
        .groupby(["query_id", "answer_norm"], group_keys=False)
        .head(1)
        .reset_index(drop=True)
    )

    return out


def add_current_v9_candidate(pool: pd.DataFrame, v9: pd.DataFrame, label="V9_current"):
    cur = v9[["ID", "TargetRLF1"]].copy()
    cur.columns = ["query_id", "candidate_answer"]
    cur["subset"] = cur["query_id"].map(subset_from_id)
    cur["query_input"] = ""
    cur["candidate_question"] = ""
    cur["candidate_subset"] = cur["subset"]
    cur["source_file"] = label
    cur["answer_norm"] = cur["candidate_answer"].map(norm).str.lower()
    cur["ans_len"] = cur["candidate_answer"].map(norm).str.len()
    cur["ans_words"] = cur["candidate_answer"].map(norm).str.split().str.len()
    cur["q_len"] = 0
    cur["q_words"] = 0
    cur["candq_len"] = 0
    cur["candq_words"] = 0
    cur["ans_q_len_ratio"] = cur["ans_len"]
    cur["same_subset_candidate"] = 1
    return pd.concat([pool, cur], ignore_index=True, sort=False)


def numeric_features(df):
    exclude = {
        "target_rougeL", "target_rouge1", "target_rouge_avg",
    }
    feats = []
    for c in df.columns:
        if c in exclude:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            feats.append(c)
    return feats


def train_meta_ranker(train_pool: pd.DataFrame, target="target_rougeL"):
    train_pool = train_pool.copy()
    train_pool[target] = pd.to_numeric(train_pool[target], errors="coerce")
    train_pool = train_pool[train_pool[target].notna()].copy()

    # Only weak subsets because test target is weak-heavy and previous winning signal is there.
    train_pool = train_pool[train_pool["subset"].isin(["Aka_Gha", "Amh_Eth", "Eng_Gha"])].copy()

    feats = numeric_features(train_pool)
    # Remove features that are direct leakage from target in V21 val.
    for leak in ["f_rougeL", "f_rouge1", "f_rouge_avg", "f_candidate_rougeL", "f_candidate_rouge1"]:
        if leak in feats:
            feats.remove(leak)

    X = train_pool[feats].replace([np.inf, -np.inf], np.nan).fillna(-999)
    y = train_pool[target].clip(0, 1).values
    groups = train_pool["query_id"].astype(str).values

    models = {
        "hgb": HistGradientBoostingRegressor(
            max_iter=350,
            learning_rate=0.035,
            max_leaf_nodes=31,
            l2_regularization=0.05,
            random_state=42,
        ),
        "et": ExtraTreesRegressor(
            n_estimators=350,
            min_samples_leaf=3,
            max_features=0.75,
            n_jobs=-1,
            random_state=43,
        ),
        "rf": RandomForestRegressor(
            n_estimators=250,
            min_samples_leaf=4,
            max_features=0.70,
            n_jobs=-1,
            random_state=44,
        ),
    }

    oof = np.zeros(len(train_pool), dtype=float)
    gkf = GroupKFold(n_splits=5)

    fold_rows = []
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups), 1):
        fold_pred = np.zeros(len(va), dtype=float)
        for name, model in models.items():
            m = model.__class__(**model.get_params())
            m.fit(X.iloc[tr], y[tr])
            p = m.predict(X.iloc[va])
            fold_pred += p / len(models)
        oof[va] = fold_pred

        fold_rmse = mean_squared_error(y[va], fold_pred) ** 0.5
        fold_rows.append({"fold": fold, "rmse": float(fold_rmse), "n": int(len(va))})
        print(f"[fold {fold}] rmse={fold_rmse:.5f} n={len(va)}", flush=True)

    train_pool["v37_oof_pred_rl"] = oof
    rmse = mean_squared_error(y, oof) ** 0.5

    # Top1 offline by predicted vs best available oracle in pool.
    pred_top = (
        train_pool.sort_values(["query_id", "v37_oof_pred_rl"], ascending=[True, False])
        .groupby("query_id", group_keys=False)
        .head(1)
    )
    oracle_top = (
        train_pool.sort_values(["query_id", target], ascending=[True, False])
        .groupby("query_id", group_keys=False)
        .head(1)
    )

    eval_summary = {
        "rows": int(len(train_pool)),
        "queries": int(train_pool["query_id"].nunique()),
        "features": feats,
        "rmse": float(rmse),
        "folds": fold_rows,
        "pred_top_target_mean": float(pred_top[target].mean()),
        "oracle_top_target_mean": float(oracle_top[target].mean()),
        "by_subset": {},
    }

    for subset, g in train_pool.groupby("subset"):
        pt = (
            g.sort_values(["query_id", "v37_oof_pred_rl"], ascending=[True, False])
            .groupby("query_id", group_keys=False).head(1)
        )
        ot = (
            g.sort_values(["query_id", target], ascending=[True, False])
            .groupby("query_id", group_keys=False).head(1)
        )
        eval_summary["by_subset"][subset] = {
            "queries": int(g["query_id"].nunique()),
            "pred_top_target_mean": float(pt[target].mean()),
            "oracle_top_target_mean": float(ot[target].mean()),
        }

    # Final fit all models.
    fitted = {}
    for name, model in models.items():
        model.fit(X, y)
        fitted[name] = model

    return fitted, feats, train_pool, eval_summary


def score_test_pool(test_pool, models, feats):
    X = test_pool.copy()
    for f in feats:
        if f not in X.columns:
            X[f] = np.nan
    Xf = X[feats].replace([np.inf, -np.inf], np.nan).fillna(-999)

    pred = np.zeros(len(test_pool), dtype=float)
    for name, model in models.items():
        pred += model.predict(Xf) / len(models)

    out = test_pool.copy()
    out["v37_pred_rl"] = pred
    out["v37_rank"] = out.groupby("query_id")["v37_pred_rl"].rank(method="first", ascending=False)
    return out


def make_overlay(top, v9, threshold, max_rows, name):
    sel = top[top["v37_pred_rl"] >= threshold].copy()
    sel = sel[sel["candidate_answer"].map(norm).str.len() >= 40].copy()

    # No changes if candidate same as current.
    cur = v9[["ID", "TargetRLF1"]].rename(columns={"ID": "query_id", "TargetRLF1": "current_TargetRLF1"})
    sel = sel.merge(cur, on="query_id", how="left")
    sel["cand_norm"] = sel["candidate_answer"].map(norm).str.lower()
    sel["cur_norm"] = sel["current_TargetRLF1"].map(norm).str.lower()
    sel = sel[sel["cand_norm"] != sel["cur_norm"]].copy()

    # keep only top max_rows by predicted score
    sel = sel.sort_values("v37_pred_rl", ascending=False).head(max_rows).copy()

    out = v9.copy()
    cmap = dict(zip(sel["query_id"].astype(str), sel["candidate_answer"].astype(str)))
    changed = []
    for idx, rid in enumerate(out["ID"].astype(str)):
        if rid in cmap:
            out.at[idx, "TargetRLF1"] = cmap[rid]
            changed.append(rid)

    out = out[["ID", "TargetRLF1", "TargetR1F1", "TargetLLM"]]
    path = OUT / name
    out.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")

    return path, sel, changed


def main():
    print("=" * 100, flush=True)
    print("V37 — Union Candidate Pool + Meta-Ranker TargetRLF1-only", flush=True)
    print("CPU-only. No TargetR1F1/TargetLLM changes.", flush=True)
    print("=" * 100, flush=True)

    v9_path = ROOT / "work/v9_candidate_weak/FINAL_REVIEWED_v9_manual_clean_rouge_only_NO_BOM.csv"
    sample_path = ROOT / "SampleSubmission.csv"
    if not v9_path.exists():
        raise FileNotFoundError(v9_path)

    v9 = pd.read_csv(v9_path)
    sample = pd.read_csv(sample_path)

    val_paths = [
        "work/v21_delta_ranker_rlf1/V21_val_scored_pairs.csv",
        "work/v20_rlf1_selector/V20_val_holdout_scored.csv",
        "work/v17_subset_tabular_reranker/V17_val_holdout_scored.csv",
        "work/v16_indomain_reranker/V16_val_holdout_scored.csv",
        "work/v18_intent_gate/V18_val_candidate_gate_scored.csv",
        "work/v10_canonical_graph/val_candidate_bank.csv",
        "work/v8_refiner_mini/valid_candidates_scored.csv",
        "work/v8_refiner_mini/val_predictions_best.csv",
        "work/v32_weak_topk_oracle/V32_topk_candidates_weak.csv",
    ]

    test_paths = [
        "work/v21_delta_ranker_rlf1/V21_test_scored_pairs.csv",
        "work/v21_delta_ranker_rlf1/V21_test_top1_pairs.csv",
        "work/v20_rlf1_selector/V20_test_scored_candidates.csv",
        "work/v17_subset_tabular_reranker/V17_test_scored_candidates.csv",
        "work/v16_indomain_reranker/V16_test_scored_candidates.csv",
        "work/v13_cross_encoder_rerank/V13_ALL_RERANKED_PAIRS.csv",
        "work/v11_known_pool_graph/v11_known_pool_candidate_bank_features.csv",
        "work/v11_known_pool_graph/v11_known_pool_candidate_bank.csv",
        "work/v10_canonical_graph/test_candidate_bank.csv",
        "work/v10_canonical_graph/v10_4_broad_stable_test_review.csv",
        "work/v30_all_data_memory_qa/V30_test_retrieval_review.csv",
        "work/v34_pivot_guided_same_subset/V34_cv_predictions_orig_heavy.csv",  # usually CV only; harmless if IDs not test
    ]

    print("\nLoading validation candidate union...", flush=True)
    val_pool = load_candidate_union(val_paths, is_val=True)
    val_pool = score_rows_with_gold(val_pool)
    val_pool_path = OUT / "V37_val_training_pool.csv"
    val_pool.to_csv(val_pool_path, index=False, encoding="utf-8-sig")

    print("val_pool:", val_pool.shape, val_pool["subset"].value_counts().to_dict(), flush=True)
    print("val target available:", val_pool["target_rougeL"].notna().sum() if "target_rougeL" in val_pool.columns else 0, flush=True)

    print("\nTraining meta-ranker...", flush=True)
    models, feats, val_scored, eval_summary = train_meta_ranker(val_pool, target="target_rougeL")
    val_scored_path = OUT / "V37_val_training_pool_oof.csv"
    val_scored.to_csv(val_scored_path, index=False, encoding="utf-8-sig")

    print("\n=== V37 OFFLINE SUMMARY ===", flush=True)
    print(json.dumps(eval_summary, ensure_ascii=False, indent=2), flush=True)

    print("\nLoading test candidate union...", flush=True)
    test_pool = load_candidate_union(test_paths, is_val=False)
    # Make sure only actual test IDs / submission IDs.
    test_ids = set(v9["ID"].astype(str))
    test_pool = test_pool[test_pool["query_id"].astype(str).isin(test_ids)].copy()
    test_pool = add_current_v9_candidate(test_pool, v9, label="V9_current")
    test_pool = (
        test_pool.sort_values(["query_id", "answer_norm", "source_file"], ascending=[True, True, True])
        .groupby(["query_id", "answer_norm"], group_keys=False)
        .head(1)
        .reset_index(drop=True)
    )

    print("test_pool:", test_pool.shape, test_pool["subset"].value_counts().to_dict(), flush=True)

    test_scored = score_test_pool(test_pool, models, feats)
    test_scored_path = OUT / "V37_test_union_pool_scored.csv"
    test_scored.to_csv(test_scored_path, index=False, encoding="utf-8-sig")

    top = (
        test_scored.sort_values(["query_id", "v37_pred_rl"], ascending=[True, False])
        .groupby("query_id", group_keys=False)
        .head(1)
        .reset_index(drop=True)
    )
    top_path = OUT / "V37_test_top_by_query.csv"
    top.to_csv(top_path, index=False, encoding="utf-8-sig")

    print("\nTop prediction distribution:", flush=True)
    print(top["source_file"].value_counts().head(30).to_string(), flush=True)
    print("\nTop pred by subset:", flush=True)
    print(top.groupby("subset")["v37_pred_rl"].describe().to_string(), flush=True)

    variants = {
        # threshold, max_rows
        "SUBMISSION_V37A_ULTRA_SAFE_RLF1_ONLY_NO_BOM.csv": (0.60, 50),
        "SUBMISSION_V37B_SAFE_RLF1_ONLY_NO_BOM.csv": (0.54, 120),
        "SUBMISSION_V37C_MEDIUM_RLF1_ONLY_NO_BOM.csv": (0.50, 250),
        "SUBMISSION_V37D_WIDE_RLF1_ONLY_NO_BOM.csv": (0.46, 500),
    }

    variant_summaries = {}
    selected_files = {}
    for fname, (thr, max_rows) in variants.items():
        path, sel, changed = make_overlay(top, v9, threshold=thr, max_rows=max_rows, name=fname)
        sel_path = OUT / fname.replace("SUBMISSION_", "SELECTED_").replace(".csv", "_review.csv")
        sel.to_csv(sel_path, index=False, encoding="utf-8-sig")
        selected_files[fname] = str(sel_path)

        variant_summaries[fname] = {
            "path": str(path),
            "threshold": thr,
            "max_rows": max_rows,
            "changed_rows": int(len(changed)),
            "changed_by_subset": sel["subset"].value_counts().to_dict() if len(sel) else {},
            "selected_review": str(sel_path),
        }

    # Technical validation
    tech = {}
    for fname in variants:
        path = OUT / fname
        df = pd.read_csv(path)
        tech[fname] = {
            "shape": list(df.shape),
            "ids_unique": int(df["ID"].nunique()),
            "nulls": {k: int(v) for k, v in df.isna().sum().to_dict().items()},
            "same_ids_as_sample": bool(set(df["ID"].astype(str)) == set(sample["ID"].astype(str))),
            "same_shape_as_sample": bool(df.shape == sample.shape),
            "first_bytes": str(path.read_bytes()[:10]),
            "header": path.read_text(encoding="utf-8").splitlines()[0],
        }

    summary = {
        "base_v9": str(v9_path),
        "val_pool": str(val_pool_path),
        "val_oof": str(val_scored_path),
        "test_pool_scored": str(test_scored_path),
        "test_top_by_query": str(top_path),
        "features": feats,
        "offline": eval_summary,
        "variants": variant_summaries,
        "technical_validation": tech,
        "note": "TargetRLF1-only union meta-ranker. TargetR1F1 and TargetLLM remain V9."
    }

    summary_path = OUT / "V37_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== V37 SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    print("\n=== V37 SELECTED PREVIEW SAFE ===", flush=True)
    safe_file = OUT / "SELECTED_V37B_SAFE_RLF1_ONLY_NO_BOM_review.csv"
    if safe_file.exists():
        safe = pd.read_csv(safe_file)
        cols = ["query_id", "subset", "v37_pred_rl", "source_file", "candidate_subset", "query_input", "candidate_question", "current_TargetRLF1", "candidate_answer"]
        cols = [c for c in cols if c in safe.columns]
        print(safe[cols].head(80).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
