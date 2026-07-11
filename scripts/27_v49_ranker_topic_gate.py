# -*- coding: utf-8 -*-
"""
V49 — Groupwise LGBMRanker + Topic Gates for Multilingual Health QA.

Run from project root containing Train.csv / Val.csv / Test.csv / SampleSubmission.csv
and after V47 has produced cached checkpoints:
    python -u scripts/27_v49_ranker_topic_gate.py

Inputs reused:
    working/mhqa_v47_gpu_safe_ltr/checkpoints/v47_train_pairs_labeled.pkl
    working/mhqa_v47_gpu_safe_ltr/checkpoints/v47_val_pairs_labeled.pkl
    working/mhqa_v47_gpu_safe_ltr/checkpoints/v47_test_pairs.pkl
    work/v19_column_ablation/SUBMISSION_V19_SAFE12_RLF_ONLY_NO_BOM.csv

Outputs:
    working/mhqa_v49_ranker_topic_gate/submissions/
"""
from __future__ import annotations

# ============================================================
# TORCH FIRST PATCH — Windows CUDA DLL safe load
# ============================================================
import os as _os
import sys as _sys
from pathlib import Path as _Path

_os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
_os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
_os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")
_os.environ.setdefault("PYTHONNOUSERSITE", "1")

_torch_lib = _Path(_sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
if _torch_lib.exists():
    try:
        _os.add_dll_directory(str(_torch_lib))
    except Exception:
        pass

import gc
import re
import json
import pickle
import random
import importlib.util
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
print("[torch-first] torch:", torch.__version__, "cuda:", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    print("[torch-first] gpu:", torch.cuda.get_device_name(0), flush=True)

from lightgbm import LGBMRanker

ROOT = Path(".")
V47_SCRIPT = ROOT / "scripts" / "26_v47_gpu_safe_ltr.py"
V47_WORK = ROOT / "working" / "mhqa_v47_gpu_safe_ltr"
V49_WORK = ROOT / "working" / "mhqa_v49_ranker_topic_gate"
CKPT_DIR = V49_WORK / "checkpoints"
SUB_DIR = V49_WORK / "submissions"
for d in [V49_WORK, CKPT_DIR, SUB_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
V19_PATH = ROOT / "work" / "v19_column_ablation" / "SUBMISSION_V19_SAFE12_RLF_ONLY_NO_BOM.csv"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def log(*args):
    print(*args, flush=True)



def load_v47_module():
    import importlib.util
    import sys
    from pathlib import Path

    path = Path("scripts/26_v47_gpu_safe_ltr.py")
    spec = importlib.util.spec_from_file_location("v47_gpu_safe_ltr", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load V47 module from {path}")

    module = importlib.util.module_from_spec(spec)

    # Important for dataclass / annotations on Python 3.12
    sys.modules[spec.name] = module

    spec.loader.exec_module(module)  # type: ignore
    return module

v47 = load_v47_module()


def read_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pickle(obj, path: Path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


# --------------------------
# Topic taxonomy / hard gates
# --------------------------
TOPICS = {
    "sti_hiv": [
        r"\bsti\b", r"\bstis\b", r"\bhiv\b", r"aids", r"sexually transmitted", r"infection", r"testing", r"treatment", r"condom", r"prep", r"hpv"
    ],
    "contraception": [
        r"contracept", r"family planning", r"birth control", r"condom", r"pregnancy prevention", r"implant", r"iud"
    ],
    "pregnancy": [
        r"pregnan", r"teen pregnancy", r"prenatal", r"antenatal", r"maternal", r"childbirth", r"postpartum"
    ],
    "abortion": [
        r"abortion", r"post-abortion", r"post abortion", r"pregnancy options"
    ],
    "mental_health": [
        r"mental health", r"stress", r"anxiety", r"depression", r"coping", r"mindfulness", r"trauma", r"counsel"
    ],
    "disability": [
        r"disabilit", r"disabled", r"living with disability", r"inclusive", r"accessib"
    ],
    "gbv_violence": [
        r"gbv", r"gender-based violence", r"violence", r"abuse", r"assault", r"coercion", r"harassment", r"bystander", r"exploitation", r"intimate image"
    ],
    "legal_rights": [
        r"legal", r"rights", r"law", r"policy", r"advocacy", r"justice", r"accountability", r"protection"
    ],
    "confidentiality": [
        r"confidential", r"privacy", r"private", r"consent", r"informed consent", r"personal information", r"data"
    ],
    "lgbtq_sogi": [
        r"lgbt", r"sogi", r"sexual orientation", r"gender identity", r"same sex", r"diverse gender"
    ],
    "climate": [
        r"climate", r"weather", r"disaster", r"flood", r"drought", r"extreme weather"
    ],
    "financial": [
        r"financial", r"economic", r"money", r"fund", r"scholarship", r"fees", r"cost", r"socioeconomic"
    ],
    "media_online": [
        r"online", r"social media", r"digital", r"internet", r"cyber", r"app", r"website", r"media literacy"
    ],
    "menstruation_puberty": [
        r"menstru", r"period", r"puberty", r"pubic", r"breast development"
    ],
    "physical_activity": [
        r"physical activity", r"exercise", r"sport", r"fitness", r"workout"
    ],
    "cse_education": [
        r"sexuality education", r"sex education", r"comprehensive sexuality", r"cse", r"school", r"educational program"
    ],
    "cultural_religious": [
        r"cultural", r"culture", r"religio", r"traditional", r"community leader", r"elder", r"norms", r"values"
    ],
    "peer_support": [
        r"peer", r"support group", r"mentorship", r"youth-led", r"community engagement"
    ],
    "crisis_support": [
        r"crisis", r"intervention", r"aftercare", r"follow-up", r"hotline", r"helpline"
    ],
}

CONFLICTS = {
    ("sti_hiv", "abortion"),
    ("sti_hiv", "pregnancy"),
    ("contraception", "abortion"),
    ("mental_health", "abortion"),
    ("disability", "financial"),
    ("gbv_violence", "financial"),
    ("physical_activity", "cse_education"),
}


def norm_lower(x):
    if pd.isna(x):
        return ""
    return " ".join(str(x).replace("\n", " ").replace("\r", " ").lower().split())


def detect_topics(text: str) -> set[str]:
    low = norm_lower(text)
    out = set()
    for topic, pats in TOPICS.items():
        for p in pats:
            if re.search(p, low):
                out.add(topic)
                break
    return out


def has_conflict(q_topics: set[str], cand_topics: set[str]) -> int:
    for a, b in CONFLICTS:
        if (a in q_topics and b in cand_topics) or (b in q_topics and a in cand_topics):
            return 1
    return 0


def add_topic_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    vals = defaultdict(list)
    for q, cq, ca in tqdm(
        list(zip(out["query_text"], out["candidate_question"], out["candidate_output"])),
        desc="V49 topic features",
    ):
        qt = detect_topics(q)
        cqt = detect_topics(cq)
        at = detect_topics(ca)
        cand_all = cqt | at
        vals["v49_q_topic_count"].append(len(qt))
        vals["v49_cq_topic_count"].append(len(cqt))
        vals["v49_ans_topic_count"].append(len(at))
        vals["v49_topic_overlap_q_cq"].append(len(qt & cqt))
        vals["v49_topic_overlap_q_ans"].append(len(qt & at))
        vals["v49_topic_overlap_q_any"].append(len(qt & cand_all))
        vals["v49_topic_has_q"].append(1 if qt else 0)
        vals["v49_topic_no_match"].append(1 if qt and not (qt & cand_all) else 0)
        vals["v49_topic_conflict"].append(has_conflict(qt, cand_all))
    new_cols = []
    for k, v in vals.items():
        out[k] = np.asarray(v, dtype=np.float32)
        new_cols.append(k)
    # Hard mismatch: topic exists in query, no overlap in candidate question/answer, or explicit conflict.
    out["v49_hard_mismatch"] = ((out["v49_topic_no_match"] > 0) | (out["v49_topic_conflict"] > 0)).astype(np.float32)
    new_cols.append("v49_hard_mismatch")
    return out, new_cols


def add_all_features(pair_df: pd.DataFrame, fit=False, encoders=None):
    feat, base_cols, enc = v47.make_feature_matrix(pair_df, fit=fit, encoders=encoders)
    feat, topic_cols = add_topic_features(feat)
    for c in topic_cols:
        feat[c] = pd.to_numeric(feat[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float32)
    feature_cols = list(dict.fromkeys(base_cols + topic_cols))
    return feat, feature_cols, enc


def make_relevance(df: pd.DataFrame, label_col: str) -> np.ndarray:
    tmp = df[["qid", label_col]].copy()
    tmp["rank_desc"] = tmp.groupby("qid")[label_col].rank(method="first", ascending=False)
    tmp["gmax"] = tmp.groupby("qid")[label_col].transform("max")
    tmp["gmean"] = tmp.groupby("qid")[label_col].transform("mean")
    rel = np.zeros(len(tmp), dtype=np.int32)
    rel[tmp["rank_desc"].values <= 1] = 4
    rel[(tmp["rank_desc"].values > 1) & (tmp["rank_desc"].values <= 3)] = 3
    rel[(tmp["rank_desc"].values > 3) & (tmp["rank_desc"].values <= 8)] = 2
    rel[(rel == 0) & (tmp[label_col].values >= tmp["gmean"].values)] = 1
    return rel


def sort_for_ranker(df: pd.DataFrame, feature_cols: list[str], label_col: str):
    d = df.sort_values("qid").reset_index(drop=True).copy()
    X = d[feature_cols]
    y = make_relevance(d, label_col)
    group = d.groupby("qid", sort=False).size().to_numpy()
    return d, X, y, group


def train_ranker(feat_df: pd.DataFrame, feature_cols: list[str], label_col: str, name: str):
    d, X, y, group = sort_for_ranker(feat_df, feature_cols, label_col)
    log(f"[train ranker] {name} X={X.shape} groups={len(group)} label={label_col} rel_counts={dict(pd.Series(y).value_counts().sort_index())}")
    model = LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=900,
        learning_rate=0.035,
        num_leaves=63,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=0.25,
        min_child_samples=20,
        random_state=SEED,
        n_jobs=-1,
        force_col_wise=True,
        verbose=-1,
    )
    model.fit(X, y, group=group)
    return model


def select_by_score(pair_df: pd.DataFrame, score_col: str, use_gate=True):
    rows = []
    for qid, g in pair_df.groupby("qid", sort=False):
        gg = g
        if use_gate and "v49_hard_mismatch" in g.columns:
            gated = g[g["v49_hard_mismatch"] <= 0]
            if len(gated):
                gg = gated
        gg = gg.sort_values(score_col, ascending=False)
        top = gg.iloc[0].copy()
        top["v49_margin"] = float(gg[score_col].iloc[0] - gg[score_col].iloc[1]) if len(gg) > 1 else 999.0
        rows.append(top)
    return pd.DataFrame(rows).reset_index(drop=True)


def score_selection(sel: pd.DataFrame):
    pred = sel[["qid", "subset", "query_text", "answer_text", "candidate_output"]].rename(
        columns={"qid": "ID", "candidate_output": "prediction"}
    )
    return v47.score_predictions(pred)


def evaluate_val(val_feat: pd.DataFrame, selectors: list[str]):
    rows = []
    for sc in selectors:
        for gate in [False, True]:
            sel = select_by_score(val_feat, sc, use_gate=gate)
            _, metrics, by_subset = score_selection(sel)
            tag = f"{sc}_{'gated' if gate else 'raw'}"
            log("\n================", tag, "================")
            log(json.dumps(metrics, indent=2))
            log(by_subset.to_string())
            by_subset.to_csv(V49_WORK / f"v49_validation_by_subset_{tag}.csv")
            rows.append({"selector": tag, **metrics})
    pd.DataFrame(rows).to_csv(V49_WORK / "v49_validation_global_metrics.csv", index=False)
    return pd.DataFrame(rows)


def check_submission(path: Path, sample: pd.DataFrame):
    df = pd.read_csv(path)
    log("CHECK:", path)
    log(" shape:", df.shape)
    log(" ids unique:", df["ID"].nunique())
    log(" nulls:", df.isna().sum().to_dict())
    log(" same IDs:", set(df["ID"].astype(str)) == set(sample["ID"].astype(str)))
    log(" same shape:", df.shape == sample.shape)
    log(" first bytes:", path.read_bytes()[:10])
    log(" header:", path.read_text(encoding="utf-8").splitlines()[0])


def build_top_overlay(v19: pd.DataFrame, selected: pd.DataFrame, sample: pd.DataFrame):
    base_map = dict(zip(v19["ID"].astype(str), v19["TargetRLF1"].astype(str)))
    selected = selected.copy()
    selected["old_TargetRLF1"] = selected["qid"].astype(str).map(base_map).fillna("")
    selected["new_TargetRLF1"] = selected["candidate_output"].astype(str)
    selected["old_len"] = selected["old_TargetRLF1"].str.len()
    selected["new_len"] = selected["new_TargetRLF1"].str.len()
    selected["len_ratio"] = selected["new_len"] / (selected["old_len"] + 1)
    changed = selected[selected["old_TargetRLF1"] != selected["new_TargetRLF1"]].copy()

    # Ultra conservative safety score for test candidates.
    changed["v49_test_safety"] = (
        2.0 * changed["rank_rl"]
        + 1.2 * changed["rank_avg"]
        + 1.5 * changed.get("v49_margin", 0)
        + 0.8 * changed["v49_topic_overlap_q_any"]
        + 0.5 * changed["v47_seq_ratio"]
        + 0.4 * changed["v47_q_word_containment"]
        + 0.08 * changed["source_count"]
        - 10.0 * changed["v49_hard_mismatch"]
        - 0.35 * (changed["len_ratio"] - 1.0).abs()
        - 0.02 * changed["best_rank"].clip(lower=0, upper=50)
    )
    # basic length guard
    changed = changed[
        (changed["new_len"].between(80, 1200))
        & (changed["len_ratio"].between(0.55, 1.80))
        & (changed["v49_hard_mismatch"] <= 0)
    ].copy()
    changed = changed.sort_values("v49_test_safety", ascending=False).reset_index(drop=True)

    review_cols = [
        "qid", "subset", "v49_test_safety", "rank_rl", "rank_avg", "v49_margin", "source_count", "best_rank", "max_score",
        "v47_seq_ratio", "v47_char4_jaccard", "v47_q_word_containment", "v49_topic_overlap_q_any",
        "old_len", "new_len", "len_ratio", "query_text", "candidate_question", "old_TargetRLF1", "new_TargetRLF1",
    ]
    review_path = SUB_DIR / "V49_ranker_gated_changed_review.csv"
    changed[review_cols].to_csv(review_path, index=False, encoding="utf-8-sig")
    log("V49 changed candidates after guards:", len(changed), "review:", review_path)

    for n in [5, 10, 25, 50, 100]:
        keep = changed.head(n)
        sub = v19.copy()
        keep_map = dict(zip(keep["qid"].astype(str), keep["new_TargetRLF1"].astype(str)))
        mask = sub["ID"].astype(str).isin(keep_map.keys())
        sub.loc[mask, "TargetRLF1"] = sub.loc[mask, "ID"].astype(str).map(keep_map)
        out_file = SUB_DIR / f"SUBMISSION_V49_RANKER_GATED_TOP{n}_RLF1_ONLY_ON_V19_NO_BOM.csv"
        sub.to_csv(out_file, index=False, encoding="utf-8", lineterminator="\n")
        log(f"\nTOP{n} changed:", int(mask.sum()), "file:", out_file)
        check_submission(out_file, sample)


def main():
    log("=" * 100)
    log("V49 — Groupwise Ranker + Topic Gates")
    log("Python", _sys.executable)
    log("torch", torch.__version__, "cuda", torch.cuda.is_available(), "torch.cuda", torch.version.cuda)
    if torch.cuda.is_available():
        log("GPU", torch.cuda.get_device_name(0))
    log("V47_WORK", V47_WORK)
    log("V49_WORK", V49_WORK)
    log("=" * 100)

    train_pairs = read_pickle(V47_WORK / "checkpoints" / "v47_train_pairs_labeled.pkl")
    val_pairs = read_pickle(V47_WORK / "checkpoints" / "v47_val_pairs_labeled.pkl")
    test_pairs = read_pickle(V47_WORK / "checkpoints" / "v47_test_pairs.pkl")
    log("train_pairs", train_pairs.shape)
    log("val_pairs", val_pairs.shape)
    log("test_pairs", test_pairs.shape)

    # Initial validation model trained only on train holdout pairs.
    train_feat, feature_cols, encoders = add_all_features(train_pairs, fit=True)
    model_rl = train_ranker(train_feat, feature_cols, "label_rl", "initial rank_rl")
    model_avg = train_ranker(train_feat, feature_cols, "label_avg", "initial rank_avg")
    save_pickle({"model_rl": model_rl, "model_avg": model_avg, "feature_cols": feature_cols, "encoders": encoders}, CKPT_DIR / "v49_initial_rankers.pkl")

    val_feat, _, _ = add_all_features(val_pairs, fit=False, encoders=encoders)
    val_feat["rank_rl"] = model_rl.predict(val_feat[feature_cols]).astype(np.float32)
    val_feat["rank_avg"] = model_avg.predict(val_feat[feature_cols]).astype(np.float32)
    val_metrics = evaluate_val(val_feat, ["rank_rl", "rank_avg"])
    log("\n=== V49 VALIDATION SUMMARY ===")
    log(val_metrics.to_string(index=False))

    # Final model trained on train pairs + capped official val pairs.
    val_cap = v47.cap_rows(val_pairs, 320000, SEED + 1)
    final_pairs = pd.concat([train_pairs, val_cap], ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
    log("final_pairs", final_pairs.shape)
    final_feat, final_feature_cols, final_encoders = add_all_features(final_pairs, fit=True)
    final_model_rl = train_ranker(final_feat, final_feature_cols, "label_rl", "FINAL rank_rl")
    final_model_avg = train_ranker(final_feat, final_feature_cols, "label_avg", "FINAL rank_avg")
    save_pickle({"model_rl": final_model_rl, "model_avg": final_model_avg, "feature_cols": final_feature_cols, "encoders": final_encoders}, CKPT_DIR / "v49_final_rankers.pkl")

    test_feat, _, _ = add_all_features(test_pairs, fit=False, encoders=final_encoders)
    test_feat["rank_rl"] = final_model_rl.predict(test_feat[final_feature_cols]).astype(np.float32)
    test_feat["rank_avg"] = final_model_avg.predict(test_feat[final_feature_cols]).astype(np.float32)

    sel_rl = select_by_score(test_feat, "rank_rl", use_gate=True)
    sel_avg = select_by_score(test_feat, "rank_avg", use_gate=True)
    # For RLF1-only, use rank_rl as primary, keep avg score for safety ranking.
    selected = sel_rl.copy()
    avg_map = dict(zip(sel_avg["qid"].astype(str), sel_avg["rank_avg"].astype(float)))
    selected["rank_avg_selected_by_avg_model"] = selected["qid"].astype(str).map(avg_map).fillna(0)

    review_cols = [
        "qid", "subset", "query_text", "candidate_subset", "candidate_question", "candidate_output", "rank_rl", "rank_avg",
        "v49_margin", "source_count", "best_rank", "max_score", "v47_seq_ratio", "v47_char4_jaccard", "v47_q_word_containment",
        "v49_topic_overlap_q_any", "v49_topic_conflict", "v49_hard_mismatch",
    ]
    test_review = selected[review_cols].rename(columns={"qid": "ID"})
    test_review_path = SUB_DIR / "V49_test_selected_rank_rl_gated_review.csv"
    test_review.to_csv(test_review_path, index=False, encoding="utf-8-sig")
    log("test selected review:", test_review_path)

    sample = pd.read_csv(ROOT / "SampleSubmission.csv")
    if not V19_PATH.exists():
        raise FileNotFoundError(f"V19 base not found: {V19_PATH}")
    v19 = pd.read_csv(V19_PATH)
    build_top_overlay(v19, selected, sample)

    log("\nDONE V49. Do not submit before checking V49 validation + changed review.")


if __name__ == "__main__":
    main()
