# -*- coding: utf-8 -*-
r"""
17_v21_delta_ranker_rlf1.py

V21 — Delta Ranker for TargetRLF1 only.
INTERNAL DATA ONLY. HOLD FILES ONLY.

Why V21:
- V20 proved a huge oracle gap, but absolute RougeL prediction is too weak.
- V21 learns the decision we actually need:
    "Is this candidate better than the current/baseline answer for THIS query?"
- Validation baseline = consensus top1.
- Test baseline = current V9 TargetRLF1.
- Output changes TargetRLF1 only. TargetR1F1 and TargetLLM stay exactly V9.

Run debug:
  python -u .\scripts\17_v21_delta_ranker_rlf1.py --max_pairs_per_subset 7000

Run fuller:
  python -u .\scripts\17_v21_delta_ranker_rlf1.py
"""

from pathlib import Path
import argparse, json, re, random, warnings
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    ExtraTreesClassifier,
)
from sklearn.base import clone
import joblib

warnings.filterwarnings("ignore")

WEAK = ["Aka_Gha", "Amh_Eth", "Eng_Gha"]


def log(*args):
    print(*args, flush=True)


def norm(x):
    if pd.isna(x):
        return ""
    return " ".join(str(x).replace("\n", " ").replace("\r", " ").split()).strip()


def toks(x):
    return re.findall(r"[\wÀ-ÿƐɛƆɔŊŋƝɲĀ-ž]+", norm(x).lower(), flags=re.UNICODE)


def chargrams(x, n=4):
    s = re.sub(r"\s+", " ", norm(x).lower())
    if not s:
        return set()
    if len(s) < n:
        return {s}
    return {s[i:i+n] for i in range(len(s)-n+1)}


def jac(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def cont(a, b):
    if not a:
        return 0.0
    return len(a & b) / max(1, len(a))


def add_features(df):
    x = df.copy()

    for c in ["query_input", "candidate_question", "candidate_answer"]:
        if c not in x.columns:
            x[c] = ""
        x[c] = x[c].map(norm)

    x["query_len"] = x["query_input"].str.len()
    x["candidate_question_len"] = x["candidate_question"].str.len()
    x["candidate_answer_len"] = x["candidate_answer"].str.len()
    x["answer_query_len_ratio"] = x["candidate_answer_len"] / x["query_len"].clip(lower=1)
    x["question_query_len_ratio"] = x["candidate_question_len"] / x["query_len"].clip(lower=1)

    if "candidate_source" not in x.columns:
        x["candidate_source"] = ""
    src = x["candidate_source"].astype(str)
    x["source_is_train"] = src.eq("Train").astype(float)
    x["source_is_val"] = src.eq("Val").astype(float)
    x["source_is_v9"] = src.eq("V9").astype(float)

    if "candidate_subset" in x.columns:
        x["same_subset"] = x["subset"].astype(str).eq(x["candidate_subset"].astype(str)).astype(float)
    else:
        x["candidate_subset"] = x["subset"]
        x["same_subset"] = 1.0
    x["bridge"] = 1.0 - x["same_subset"]

    qt = x["query_input"].map(lambda s: set(toks(s)))
    cqt = x["candidate_question"].map(lambda s: set(toks(s)))
    at = x["candidate_answer"].map(lambda s: set(toks(s)))

    if "word_jaccard" not in x.columns:
        x["word_jaccard"] = [jac(a, b) for a, b in zip(qt, cqt)]
    if "word_containment" not in x.columns:
        x["word_containment"] = [max(cont(a, b), cont(b, a)) for a, b in zip(qt, cqt)]
    if "qa_word_jaccard" not in x.columns:
        x["qa_word_jaccard"] = [jac(a, b) for a, b in zip(qt, at)]
    if "qa_word_containment" not in x.columns:
        x["qa_word_containment"] = [cont(a, b) for a, b in zip(qt, at)]

    q4 = x["query_input"].map(lambda s: chargrams(s, 4))
    cq4 = x["candidate_question"].map(lambda s: chargrams(s, 4))
    a4 = x["candidate_answer"].map(lambda s: chargrams(s, 4))

    if "char4_jaccard" not in x.columns:
        x["char4_jaccard"] = [jac(a, b) for a, b in zip(q4, cq4)]
    if "qa_char4_jaccard" not in x.columns:
        x["qa_char4_jaccard"] = [jac(a, b) for a, b in zip(q4, a4)]

    # Core numeric defaults
    for c in [
        "consensus_score", "n_views", "char4_jaccard", "char3_jaccard",
        "word_jaccard", "word_containment", "seq_ratio", "anchor_cont",
        "anchor_n", "anchor_hit", "concept_n", "concept_recall_any",
        "topic_mismatch", "rrf", "mean_view_score", "max_view_score",
        "min_rank", "bge_rerank_score", "pre_score",
        "rouge1", "rougeL", "rouge_avg",
    ]:
        if c not in x.columns:
            x[c] = 0.0

    return x


BASE_FEATS = [
    "consensus_score", "n_views", "char4_jaccard", "char3_jaccard",
    "word_jaccard", "word_containment", "seq_ratio", "anchor_cont",
    "anchor_n", "anchor_hit", "concept_n", "concept_recall_any",
    "topic_mismatch", "rrf", "mean_view_score", "max_view_score",
    "min_rank", "same_subset", "bridge", "bge_rerank_score", "pre_score",
    "candidate_answer_len", "candidate_question_len", "query_len",
    "answer_query_len_ratio", "question_query_len_ratio",
    "qa_word_jaccard", "qa_word_containment", "qa_char4_jaccard",
    "source_is_train", "source_is_val", "source_is_v9",
]


def numeric_frame(df, cols):
    X = pd.DataFrame(index=df.index)
    for c in cols:
        if c not in df.columns:
            X[c] = 0.0
        else:
            X[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return X


def make_pair_rows(cand, base):
    """
    cand: candidate dataframe rows
    base: one baseline row per query_id with same feature columns.
    returns rows with cand features + delta-to-baseline features.
    Robust to duplicate columns after merge.
    """
    base_cols = ["query_id"] + BASE_FEATS
    base_cols = [c for c in dict.fromkeys(base_cols) if c in base.columns]
    b = base[base_cols].copy().drop_duplicates("query_id")

    merged = cand.merge(b, on="query_id", how="left", suffixes=("", "_base"))

    def numcol(frame, col, default=0.0):
        if col not in frame.columns:
            return pd.Series(default, index=frame.index, dtype=float)
        v = frame[col]
        if isinstance(v, pd.DataFrame):
            v = v.iloc[:, 0]
        return (
            pd.to_numeric(v, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(default)
        )

    out = merged[["query_id", "subset", "query_input", "candidate_question", "candidate_answer"]].copy()

    for c in ["candidate_source", "candidate_subset", "rougeL", "rouge1", "rouge_avg"]:
        if c in merged.columns:
            v = merged[c]
            if isinstance(v, pd.DataFrame):
                v = v.iloc[:, 0]
            out[c] = v

    for c in BASE_FEATS:
        vc = numcol(merged, c, 0.0)
        vb = numcol(merged, c + "_base", 0.0)
        out["cand_" + c] = vc
        out["base_" + c] = vb
        out["diff_" + c] = vc - vb

    cand_len = numcol(merged, "candidate_answer_len", 0.0)
    base_len = numcol(merged, "candidate_answer_len_base", 1.0).replace(0, 1)
    out["len_ratio_cand_base"] = cand_len / base_len

    return out


def feature_cols(df):
    cols = [c for c in df.columns if c.startswith(("cand_", "base_", "diff_"))]
    cols += ["len_ratio_cand_base"]
    good = []
    for c in cols:
        v = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if v.notna().sum() == 0:
            continue
        if v.fillna(v.median()).nunique() <= 1:
            continue
        good.append(c)
    return good


def prepare_X(df, cols, fills=None):
    X = numeric_frame(df, cols)
    if fills is None:
        fills = X.median(numeric_only=True).to_dict()
    X = X.fillna(fills).astype(np.float32)
    return X, fills


def split_ids(df, frac=0.2, seed=42):
    rng = np.random.default_rng(seed)
    train_ids, valid_ids = [], []
    qq = df[["query_id", "subset"]].drop_duplicates()
    for subset, g in qq.groupby("subset"):
        ids = g["query_id"].astype(str).tolist()
        rng.shuffle(ids)
        n_valid = max(1, int(round(len(ids) * frac)))
        valid_ids += ids[:n_valid]
        train_ids += ids[n_valid:]
    return set(train_ids), set(valid_ids)


def load_val(root, max_per_query):
    p = root / "work" / "v10_canonical_graph" / "val_candidate_bank.csv"
    df = pd.read_csv(p)
    df = df[df["subset"].astype(str).isin(WEAK)].copy()
    df = add_features(df)
    df = df[df["candidate_answer_len"].between(20, 2400)].copy()
    df = (
        df.sort_values(["query_id", "rougeL", "consensus_score"], ascending=[True, False, False])
        .groupby("query_id", group_keys=False)
        .head(max_per_query)
        .reset_index(drop=True)
    )
    return df


def top1(df, score_col):
    return (
        df.sort_values(["query_id", score_col], ascending=[True, False])
        .groupby("query_id", group_keys=False)
        .head(1)
        .reset_index(drop=True)
    )


def summarize_policy(base_top, selected_top, thresholds=None):
    base = base_top[["query_id", "subset", "rougeL", "rouge1", "rouge_avg"]].rename(
        columns={"rougeL": "base_rougeL", "rouge1": "base_rouge1", "rouge_avg": "base_rouge_avg"}
    )
    sel = selected_top[["query_id", "rougeL", "rouge1", "rouge_avg", "v21_score"]].rename(
        columns={"rougeL": "sel_rougeL", "rouge1": "sel_rouge1", "rouge_avg": "sel_rouge_avg"}
    )
    m = base.merge(sel, on="query_id", how="left")
    use = m["sel_rougeL"].notna()
    m["final_rougeL"] = np.where(use, m["sel_rougeL"], m["base_rougeL"])
    m["final_rouge1"] = np.where(use, m["sel_rouge1"], m["base_rouge1"])
    m["final_rouge_avg"] = np.where(use, m["sel_rouge_avg"], m["base_rouge_avg"])
    m["replaced"] = use

    res = {
        "n_queries": int(len(m)),
        "n_replaced": int(m["replaced"].sum()),
        "coverage": float(m["replaced"].mean()),
        "base_rougeL": float(m["base_rougeL"].mean()),
        "final_rougeL": float(m["final_rougeL"].mean()),
        "delta_rougeL": float(m["final_rougeL"].mean() - m["base_rougeL"].mean()),
        "base_rouge1": float(m["base_rouge1"].mean()),
        "final_rouge1": float(m["final_rouge1"].mean()),
        "delta_rouge1": float(m["final_rouge1"].mean() - m["base_rouge1"].mean()),
        "base_rouge_avg": float(m["base_rouge_avg"].mean()),
        "final_rouge_avg": float(m["final_rouge_avg"].mean()),
        "delta_rouge_avg": float(m["final_rouge_avg"].mean() - m["base_rouge_avg"].mean()),
        "by_subset": {},
    }
    for subset, g in m.groupby("subset"):
        res["by_subset"][subset] = {
            "n": int(len(g)),
            "n_replaced": int(g["replaced"].sum()),
            "delta_rougeL": float(g["final_rougeL"].mean() - g["base_rougeL"].mean()),
            "final_rougeL": float(g["final_rougeL"].mean()),
            "base_rougeL": float(g["base_rougeL"].mean()),
        }
    return res, m


def build_models(seed=42):
    return {
        "hgb_reg": HistGradientBoostingRegressor(
            max_iter=550, learning_rate=0.035, max_leaf_nodes=31,
            min_samples_leaf=18, l2_regularization=0.04, random_state=seed
        ),
        "et_reg": ExtraTreesRegressor(
            n_estimators=450, max_depth=16, min_samples_leaf=3,
            max_features=0.85, random_state=seed, n_jobs=-1
        ),
    }


def build_clfs(seed=42):
    return {
        "hgb_clf": HistGradientBoostingClassifier(
            max_iter=350, learning_rate=0.045, max_leaf_nodes=31,
            min_samples_leaf=18, l2_regularization=0.04, random_state=seed
        ),
        "et_clf": ExtraTreesClassifier(
            n_estimators=450, max_depth=16, min_samples_leaf=3,
            max_features=0.85, random_state=seed, n_jobs=-1, class_weight="balanced"
        ),
    }


def fit_subset_models(train_pairs, seed=42, max_pairs_per_subset=0):
    models, meta = {}, {}
    for subset in WEAK:
        s = train_pairs[train_pairs["subset"].astype(str).eq(subset)].copy()
        if max_pairs_per_subset and len(s) > max_pairs_per_subset:
            s = s.sample(max_pairs_per_subset, random_state=seed)
        if len(s) < 200:
            log("[warn] few rows for", subset, len(s))
        cols = feature_cols(s)
        X, fills = prepare_X(s, cols)

        y_delta = s["delta_rl"].astype(float).clip(-1, 1).values
        y_bin = (s["delta_rl"].astype(float).values > 0.003).astype(int)
        w = 1.0 + 12.0 * np.abs(y_delta) + 2.0 * (y_delta > 0.003)

        subset_models = {"reg": {}, "clf": {}}
        for name, m0 in build_models(seed).items():
            log(f"[fit-reg] subset={subset} model={name} rows={len(X)} features={len(cols)}")
            m = clone(m0)
            try:
                m.fit(X, y_delta, sample_weight=w)
            except TypeError:
                m.fit(X, y_delta)
            subset_models["reg"][name] = m

        # Classifier only if both classes exist.
        if len(np.unique(y_bin)) == 2:
            for name, m0 in build_clfs(seed).items():
                log(f"[fit-clf] subset={subset} model={name} pos={int(y_bin.sum())}/{len(y_bin)}")
                m = clone(m0)
                try:
                    m.fit(X, y_bin, sample_weight=w)
                except TypeError:
                    m.fit(X, y_bin)
                subset_models["clf"][name] = m

        models[subset] = subset_models
        meta[subset] = {"features": cols, "fills": fills}
    return models, meta


def score_pairs(models, meta, pairs):
    out = pairs.copy()
    out["v21_pred_delta"] = np.nan
    out["v21_pred_delta_std"] = np.nan
    out["v21_prob_better"] = np.nan
    out["v21_score"] = np.nan

    for subset in WEAK:
        mask = out["subset"].astype(str).eq(subset)
        if not mask.any() or subset not in models:
            continue
        cols = meta[subset]["features"]
        fills = meta[subset]["fills"]
        X, _ = prepare_X(out.loc[mask], cols, fills)

        reg_preds = []
        for m in models[subset]["reg"].values():
            reg_preds.append(m.predict(X))
        reg_arr = np.vstack(reg_preds)
        pred_delta = reg_arr.mean(axis=0)
        pred_std = reg_arr.std(axis=0)

        clf_probs = []
        for m in models[subset]["clf"].values():
            try:
                clf_probs.append(m.predict_proba(X)[:, 1])
            except Exception:
                pass
        if clf_probs:
            prob = np.vstack(clf_probs).mean(axis=0)
        else:
            prob = np.full(len(X), 0.5)

        # Score = expected delta + confidence reward - uncertainty penalty
        score = pred_delta + 0.035 * (prob - 0.5) - 0.25 * pred_std

        out.loc[mask, "v21_pred_delta"] = pred_delta
        out.loc[mask, "v21_pred_delta_std"] = pred_std
        out.loc[mask, "v21_prob_better"] = prob
        out.loc[mask, "v21_score"] = score
    return out


def calibrate(valid_scored, base_top):
    # Best candidate per query by V21 score
    best = top1(valid_scored, "v21_score")
    rows = []
    policies = {"conservative": {}, "medium": {}, "aggressive": {}}

    for subset, g in best.groupby("subset"):
        grid = sorted(set(
            list(np.quantile(g["v21_score"].dropna(), [0.99,0.97,0.95,0.92,0.90,0.85,0.80,0.75,0.70,0.60,0.50])) +
            [-0.01, 0.0, 0.003, 0.006, 0.010, 0.015, 0.020, 0.030, 0.050]
        ), reverse=True)

        sub_rows = []
        for thr in grid:
            sel = g[g["v21_score"] >= thr].copy()
            res, _ = summarize_policy(base_top[base_top["subset"].eq(subset)], sel)
            row = {
                "subset": subset,
                "threshold": float(thr),
                "n_replaced": res["n_replaced"],
                "coverage": res["coverage"],
                "delta_rougeL": res["delta_rougeL"],
                "final_rougeL": res["final_rougeL"],
                "delta_rouge1": res["delta_rouge1"],
                "delta_rouge_avg": res["delta_rouge_avg"],
            }
            rows.append(row)
            sub_rows.append(row)

        cal = pd.DataFrame(sub_rows)
        # Conservative: positive and decent but no Amh unless strong
        if subset == "Amh_Eth":
            cons = cal[(cal["n_replaced"] >= 3) & (cal["delta_rougeL"] >= 0.008)].copy()
        else:
            cons = cal[(cal["n_replaced"] >= 8) & (cal["delta_rougeL"] >= 0.004)].copy()

        med = cal[(cal["n_replaced"] >= 15) & (cal["delta_rougeL"] >= 0.003)].copy()
        agg = cal[(cal["n_replaced"] >= 25) & (cal["delta_rougeL"] >= 0.000)].copy()

        def choose(d):
            if len(d) == 0:
                return 1e9
            # maximize delta, then volume, but not pure tiny overfit
            r = d.sort_values(["delta_rougeL", "n_replaced"], ascending=[False, False]).iloc[0]
            return float(r["threshold"])

        policies["conservative"][subset] = choose(cons)
        policies["medium"][subset] = choose(med)
        policies["aggressive"][subset] = choose(agg)

    cal_all = pd.DataFrame(rows).sort_values(["subset", "delta_rougeL"], ascending=[True, False])
    return cal_all, policies, best


def detect_test_file(root):
    p1 = root / "work" / "v11_known_pool_graph" / "v11_known_pool_candidate_bank_features.csv"
    p2 = root / "work" / "v13_cross_encoder_rerank" / "V13_ALL_RERANKED_PAIRS.csv"
    if p1.exists(): return p1
    if p2.exists(): return p2
    raise FileNotFoundError("Missing test candidate bank.")


def load_test(root, max_per_query):
    p = detect_test_file(root)
    df = pd.read_csv(p)
    df = df[df["subset"].astype(str).isin(WEAK)].copy()
    if "candidate_subset" in df.columns:
        df = df[df["subset"].astype(str).eq(df["candidate_subset"].astype(str))].copy()
    if "topic_mismatch" in df.columns:
        df = df[df["topic_mismatch"].fillna(0).astype(int).eq(0)].copy()
    if "n_views" in df.columns:
        df = df[df["n_views"].fillna(0).astype(float) >= 3].copy()
    if "char4_jaccard" in df.columns:
        df = df[df["char4_jaccard"].fillna(0).astype(float) >= 0.15].copy()
    if "seq_ratio" in df.columns:
        df = df[df["seq_ratio"].fillna(0).astype(float) >= 0.35].copy()
    if "anchor_cont" in df.columns:
        df = df[df["anchor_cont"].fillna(0).astype(float) >= 0.10].copy()

    df = add_features(df)
    df = df[df["candidate_answer_len"].between(20, 2400)].copy()
    sort_cols = [c for c in ["consensus_score", "bge_rerank_score", "seq_ratio", "char4_jaccard"] if c in df.columns]
    if not sort_cols:
        df["fallback"] = 0.0
        sort_cols = ["fallback"]
    df = (
        df.sort_values(["query_id"] + sort_cols, ascending=[True] + [False]*len(sort_cols))
        .groupby("query_id", group_keys=False)
        .head(max_per_query)
        .reset_index(drop=True)
    )
    return df, p


def make_test_baseline(test, v9):
    qmeta = test[["query_id", "subset", "query_input"]].drop_duplicates("query_id").copy()
    base = qmeta.merge(
        v9[["ID", "TargetRLF1"]].rename(columns={"ID": "query_id", "TargetRLF1": "candidate_answer"}),
        on="query_id",
        how="left"
    )
    base["candidate_answer"] = base["candidate_answer"].fillna("")
    base["candidate_question"] = base["query_input"]
    base["candidate_source"] = "V9"
    base["candidate_subset"] = base["subset"]
    base = add_features(base)
    return base


def apply_submission(v9, test_best, thresholds, policy, out_dir):
    sel = test_best.copy()
    sel["threshold"] = sel["subset"].map(thresholds).fillna(1e9)
    sel = sel[sel["v21_score"] >= sel["threshold"]].copy()

    sel = sel.merge(v9[["ID", "TargetRLF1"]].rename(columns={"ID":"query_id", "TargetRLF1":"current"}), on="query_id", how="left")
    sel["cand_norm"] = sel["candidate_answer"].map(norm)
    sel["cur_norm"] = sel["current"].map(norm)
    sel = sel[sel["cand_norm"] != sel["cur_norm"]].copy()

    out = v9.copy()
    base = v9.set_index("ID")
    cmap = dict(zip(sel["query_id"].astype(str), sel["candidate_answer"].astype(str)))

    changed = []
    for idx, rid in enumerate(out["ID"].astype(str)):
        if rid in cmap:
            out.at[idx, "TargetRLF1"] = cmap[rid]
            out.at[idx, "TargetR1F1"] = base.loc[rid, "TargetR1F1"]
            out.at[idx, "TargetLLM"] = base.loc[rid, "TargetLLM"]
            changed.append(rid)

    out_path = out_dir / f"HOLD_DO_NOT_SUBMIT_V21_DELTA_RLF1_ONLY_{policy.upper()}_NO_BOM.csv"
    review_path = out_dir / f"V21_test_selected_{policy}_review.csv"
    out[["ID","TargetRLF1","TargetR1F1","TargetLLM"]].to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n")

    rcols = [
        "query_id","subset","candidate_source","candidate_subset",
        "v21_score","v21_pred_delta","v21_prob_better","v21_pred_delta_std","threshold",
        "consensus_score","bge_rerank_score","n_views","char4_jaccard","seq_ratio","anchor_cont",
        "query_input","candidate_question","current","candidate_answer"
    ]
    rcols = [c for c in rcols if c in sel.columns]
    sel[rcols].to_csv(review_path, index=False, encoding="utf-8-sig")

    return {
        "policy": policy,
        "output": str(out_path),
        "review": str(review_path),
        "changed_rows": int(len(changed)),
        "by_subset": sel["subset"].value_counts().to_dict() if len(sel) else {},
        "thresholds": thresholds,
        "changed_ids": changed,
    }


def bootstrap(base_top, pred_selected, n=300, seed=42):
    res, m = summarize_policy(base_top, pred_selected)
    rng = np.random.default_rng(seed)
    ids = m["query_id"].astype(str).tolist()
    deltas = []
    for _ in range(n):
        sids = rng.choice(ids, size=len(ids), replace=True)
        s = pd.DataFrame({"query_id": sids}).merge(m, on="query_id", how="left")
        deltas.append(float((s["final_rougeL"] - s["base_rougeL"]).mean()))
    arr = np.array(deltas)
    return {
        "summary": res,
        "boot": {
            "n": n,
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "p_positive": float((arr > 0).mean()),
            "q05": float(np.quantile(arr, 0.05)),
            "q50": float(np.quantile(arr, 0.50)),
            "q95": float(np.quantile(arr, 0.95)),
        }
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="work/v21_delta_ranker_rlf1")
    ap.add_argument("--valid_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_per_query", type=int, default=35)
    ap.add_argument("--max_test_per_query", type=int, default=45)
    ap.add_argument("--max_pairs_per_subset", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed)
    root = Path(".")
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    log("="*100)
    log("V21 — Delta Ranker TargetRLF1-only — INTERNAL DATA ONLY")
    log("OUT:", out_dir.resolve())
    log("CONFIG:", json.dumps(vars(args), indent=2, ensure_ascii=False))
    log("="*100)

    v9_path = root / "work" / "v9_candidate_weak" / "FINAL_REVIEWED_v9_manual_clean_rouge_only_NO_BOM.csv"
    v9 = pd.read_csv(v9_path)

    val = load_val(root, args.max_per_query)
    log("val:", val.shape, val["subset"].value_counts().to_dict(), "queries:", val["query_id"].nunique())

    train_ids, valid_ids = split_ids(val, args.valid_frac, args.seed)
    train_c = val[val["query_id"].astype(str).isin(train_ids)].copy()
    valid_c = val[val["query_id"].astype(str).isin(valid_ids)].copy()

    train_base = top1(train_c, "consensus_score")
    valid_base = top1(valid_c, "consensus_score")

    train_pairs = make_pair_rows(train_c, train_base)
    train_pairs = train_pairs.merge(train_base[["query_id","rougeL"]].rename(columns={"rougeL":"base_rl"}), on="query_id", how="left")
    train_pairs["delta_rl"] = train_pairs["rougeL"].astype(float) - train_pairs["base_rl"].astype(float)

    # Remove baseline-equivalent no-signal duplicates only if exactly same text? keep them for learning zero delta.
    log("train pairs:", train_pairs.shape, train_pairs["subset"].value_counts().to_dict())
    log("valid candidates:", valid_c.shape, "valid queries:", valid_c["query_id"].nunique())

    models, meta = fit_subset_models(train_pairs, seed=args.seed, max_pairs_per_subset=args.max_pairs_per_subset)
    joblib.dump({"models":models, "meta":meta, "args":vars(args)}, out_dir / "V21_models.joblib")

    valid_pairs = make_pair_rows(valid_c, valid_base)
    valid_pairs = valid_pairs.merge(valid_base[["query_id","rougeL"]].rename(columns={"rougeL":"base_rl"}), on="query_id", how="left")
    valid_pairs["delta_rl"] = valid_pairs["rougeL"].astype(float) - valid_pairs["base_rl"].astype(float)
    valid_scored = score_pairs(models, meta, valid_pairs)
    valid_scored.to_csv(out_dir / "V21_val_scored_pairs.csv", index=False, encoding="utf-8-sig")

    cal, policies, valid_best = calibrate(valid_scored, valid_base)
    cal.to_csv(out_dir / "V21_threshold_calibration.csv", index=False, encoding="utf-8-sig")
    with open(out_dir / "V21_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(policies, f, ensure_ascii=False, indent=2)

    policy_eval = {}
    for policy, thr in policies.items():
        b = valid_best.copy()
        b["threshold"] = b["subset"].map(thr).fillna(1e9)
        selected = b[b["v21_score"] >= b["threshold"]].copy()
        policy_eval[policy] = bootstrap(valid_base, selected, n=300, seed=args.seed)

    log("\n=== V21 VALID POLICY EVAL ===")
    log(json.dumps(policy_eval, indent=2, ensure_ascii=False))

    log("\n=== V21 THRESHOLD CALIBRATION TOP 60 ===")
    log(cal.head(60).to_string(index=False))

    log("\n=== V21 CHOSEN THRESHOLDS ===")
    log(json.dumps(policies, indent=2, ensure_ascii=False))

    # Test
    test, test_source = load_test(root, args.max_test_per_query)
    test_base = make_test_baseline(test, v9)
    test_pairs = make_pair_rows(test, test_base)
    test_scored = score_pairs(models, meta, test_pairs)
    test_scored.to_csv(out_dir / "V21_test_scored_pairs.csv", index=False, encoding="utf-8-sig")
    test_best = top1(test_scored, "v21_score")
    test_best.to_csv(out_dir / "V21_test_top1_pairs.csv", index=False, encoding="utf-8-sig")

    submit_summaries = {}
    for policy, thr in policies.items():
        summ = apply_submission(v9, test_best, thr, policy, out_dir)
        submit_summaries[policy] = summ
        log(f"\n=== V21 {policy.upper()} HOLD SUMMARY ===")
        log(json.dumps(summ, indent=2, ensure_ascii=False))

    global_summary = {
        "val_rows": int(len(val)),
        "val_queries": int(val["query_id"].nunique()),
        "train_pairs": int(len(train_pairs)),
        "valid_pairs": int(len(valid_pairs)),
        "test_source": str(test_source),
        "test_pairs": int(len(test_pairs)),
        "policy_eval": policy_eval,
        "thresholds": policies,
        "hold_files": submit_summaries,
        "go_no_go": {
            "recommended_policy": max(policy_eval, key=lambda k: policy_eval[k]["summary"]["delta_rougeL"]),
            "best_delta_rougeL": max(v["summary"]["delta_rougeL"] for v in policy_eval.values()),
            "best_p_positive": max(v["boot"]["p_positive"] for v in policy_eval.values()),
            "rule": "Submit only if best_delta_rougeL >= 0.006 and p_positive >= 0.80, and manual spot-check has no obvious intent failures."
        },
        "note": "HOLD only. RLF1-only. Direct delta-vs-baseline learning."
    }
    with open(out_dir / "V21_summary.json", "w", encoding="utf-8") as f:
        json.dump(global_summary, f, ensure_ascii=False, indent=2)

    log("\n=== V21 GLOBAL SUMMARY ===")
    log(json.dumps(global_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
