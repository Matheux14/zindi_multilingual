# -*- coding: utf-8 -*-
"""
V9 Candidate-Only Weak Replacement Builder — NO AUTO SUBMISSION.

Use the strong lexical candidate baseline discovered in V8.
Build a candidate answer for weak Test subsets only: Aka_Gha, Amh_Eth, Eng_Gha.
Keep the current champion submission unchanged for all other rows.
Produce diagnostics and a HOLD CSV. Do NOT submit before manual review.
"""

from pathlib import Path
from collections import defaultdict
import math
import re
import json
import pandas as pd
import numpy as np

ROOT = Path.cwd()
OUT = ROOT / "work" / "v9_candidate_weak"
OUT.mkdir(parents=True, exist_ok=True)

WEAK_SUBSETS = {"Aka_Gha", "Amh_Eth", "Eng_Gha"}
TARGET_SCOPES = {
    "Aka_Gha": ["Aka_Gha", "Eng_Gha"],
    "Amh_Eth": ["Amh_Eth", "Eng_Eth"],
    "Eng_Gha": ["Eng_Gha", "Aka_Gha"],
}

TRAIN_PATH = ROOT / "Train.csv"
TEST_PATH = ROOT / "Test.csv"
SAMPLE_PATH = ROOT / "SampleSubmission.csv"
CHAMPION_PATH = ROOT / "submissions" / "submission_ltr_metric_specific.csv"

OUT_CSV = OUT / "HOLD_DO_NOT_SUBMIT_v9_candidate_weak_replacement.csv"
DIAG_CSV = OUT / "v9_candidate_weak_test_diagnostics.csv"
SUMMARY_JSON = OUT / "v9_summary.json"


def log(*args):
    print(*args, flush=True)


def normalize_text(x) -> str:
    if x is None:
        return ""
    try:
        if isinstance(x, float) and math.isnan(x):
            return ""
    except Exception:
        pass
    return " ".join(str(x).replace("\\r", " ").replace("\\n", " ").split()).strip()


def detect_columns(df: pd.DataFrame):
    cols = list(df.columns)
    id_col = "ID" if "ID" in cols else cols[0]
    input_col = "input" if "input" in cols else ("question" if "question" in cols else cols[1])
    output_col = "output" if "output" in cols else ("answer" if "answer" in cols else None)
    subset_col = "subset" if "subset" in cols else ("language" if "language" in cols else cols[-1])
    return id_col, input_col, output_col, subset_col


def tokenize_words(x: str):
    x = normalize_text(x).lower()
    return re.findall(r"[\\wÀ-ÿƐɛƆɔŊŋƝɲĀ-ž]+", x, flags=re.UNICODE)


def char_ngrams(x: str, n: int = 3, max_chars: int = 260):
    x = normalize_text(x).lower()
    x = re.sub(r"\\s+", " ", x)[:max_chars]
    if len(x) < n:
        return []
    return [x[i:i+n] for i in range(len(x)-n+1)]


def retrieval_features(text: str, max_feats: int = 450):
    words = tokenize_words(text)
    feats = []
    for w in words:
        if len(w) >= 2:
            feats.append("w:" + w)
    for g in char_ngrams(text, 3):
        feats.append("c:" + g)
    seen = set()
    out = []
    for f in feats:
        if f not in seen:
            seen.add(f)
            out.append(f)
            if len(out) >= max_feats:
                break
    return out


class LexicalCandidateBuilder:
    def __init__(self, corpus: pd.DataFrame):
        self.corpus = corpus.reset_index(drop=True)
        self.indices = {}

    def build_scope(self, scope: str):
        if scope in self.indices:
            return
        df = self.corpus[self.corpus["subset"].eq(scope)].copy().reset_index(drop=True)
        postings = defaultdict(list)
        doc_lengths = []
        log(f"[index] scope={scope} docs={len(df)}")
        for i, row in enumerate(df.itertuples(index=False), 1):
            feats = retrieval_features(getattr(row, "input"))
            doc_lengths.append(max(len(feats), 1))
            for f in feats:
                postings[f].append(i - 1)
            if i % 5000 == 0:
                log(f"  indexed {i:,}/{len(df):,}")
        self.indices[scope] = {
            "df": df,
            "postings": postings,
            "doc_lengths": np.array(doc_lengths, dtype=np.float32),
        }

    def retrieve_top(self, query: str, scopes, topn: int = 5):
        results = []
        q_feats = retrieval_features(query)
        if not q_feats:
            return results

        for scope in scopes:
            self.build_scope(scope)
            idx = self.indices[scope]
            postings = idx["postings"]
            df = idx["df"]
            lengths = idx["doc_lengths"]

            scores = defaultdict(float)
            for f in q_feats:
                w = 1.5 if f.startswith("w:") else 1.0
                for di in postings.get(f, []):
                    scores[di] += w

            if not scores:
                continue

            top_raw = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:120]
            for di, raw in top_raw:
                row = df.iloc[int(di)]
                norm_score = raw / float(math.sqrt(lengths[int(di)]) + 1e-6)
                results.append({
                    "candidate_id": row["ID"],
                    "candidate_subset": row["subset"],
                    "candidate_answer": normalize_text(row["output"]),
                    "candidate_question": normalize_text(row["input"]),
                    "candidate_score": float(norm_score),
                    "raw_score": float(raw),
                })

        results = sorted(results, key=lambda d: d["candidate_score"], reverse=True)
        seen = set()
        out = []
        for r in results:
            key = r["candidate_answer"][:300]
            if key in seen:
                continue
            seen.add(key)
            out.append(r)
            if len(out) >= topn:
                break
        return out


def main():
    log("=" * 80)
    log("V9 Candidate-Only Weak Replacement Builder — NO AUTO SUBMISSION")
    log("ROOT:", ROOT)
    log("=" * 80)

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sample = pd.read_csv(SAMPLE_PATH)
    champion = pd.read_csv(CHAMPION_PATH)

    train_id, train_in, train_out, train_subset = detect_columns(train)
    test_id, test_in, _, test_subset = detect_columns(test)

    train = train[[train_id, train_in, train_out, train_subset]].rename(
        columns={train_id: "ID", train_in: "input", train_out: "output", train_subset: "subset"}
    )
    test = test[[test_id, test_in, test_subset]].rename(
        columns={test_id: "ID", test_in: "input", test_subset: "subset"}
    )

    for df in [train, test]:
        for c in df.columns:
            df[c] = df[c].map(normalize_text)

    id_col = champion.columns[0]
    target_cols = [c for c in champion.columns if c != id_col]
    assert len(target_cols) == 3, f"Expected 3 target columns, got {target_cols}"

    log("Train:", train.shape, train["subset"].value_counts().to_dict())
    log("Test :", test.shape, test["subset"].value_counts().to_dict())
    log("Champion:", champion.shape, "targets:", target_cols)

    builder = LexicalCandidateBuilder(train)

    weak_test = test[test["subset"].isin(WEAK_SUBSETS)].copy().reset_index(drop=True)
    rows = []

    for i, row in enumerate(weak_test.itertuples(index=False), 1):
        qid = getattr(row, "ID")
        subset = getattr(row, "subset")
        query = getattr(row, "input")
        scopes = TARGET_SCOPES.get(subset, [subset])

        tops = builder.retrieve_top(query, scopes, topn=5)
        if not tops:
            top = {
                "candidate_id": "",
                "candidate_subset": "",
                "candidate_answer": "",
                "candidate_question": "",
                "candidate_score": 0.0,
                "raw_score": 0.0,
            }
        else:
            top = tops[0]

        diag = {
            "ID": qid,
            "subset": subset,
            "input": query,
            "chosen_answer": top["candidate_answer"],
            "chosen_subset": top["candidate_subset"],
            "chosen_id": top["candidate_id"],
            "chosen_question": top["candidate_question"],
            "chosen_score": top["candidate_score"],
            "chosen_len": len(top["candidate_answer"]),
        }

        for j, cand in enumerate(tops[:3], 1):
            diag[f"alt{j}_subset"] = cand["candidate_subset"]
            diag[f"alt{j}_score"] = cand["candidate_score"]
            diag[f"alt{j}_answer"] = cand["candidate_answer"]
        rows.append(diag)

        if i % 250 == 0:
            log(f"[test candidates] {i:,}/{len(weak_test):,}")

    diag_df = pd.DataFrame(rows)
    diag_df.to_csv(DIAG_CSV, index=False, encoding="utf-8-sig")

    out = champion.copy()
    pred_map = dict(zip(diag_df["ID"].astype(str), diag_df["chosen_answer"].astype(str)))

    changed = 0
    for idx, rid in enumerate(out[id_col].astype(str).values):
        if rid in pred_map and normalize_text(pred_map[rid]):
            for c in target_cols:
                out.at[idx, c] = pred_map[rid]
            changed += 1

    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    summary = {
        "weak_test_rows": int(len(weak_test)),
        "changed_rows": int(changed),
        "output_csv": str(OUT_CSV),
        "diagnostics_csv": str(DIAG_CSV),
        "avg_candidate_len": float(diag_df["chosen_len"].mean()) if len(diag_df) else 0.0,
        "subset_counts_changed": diag_df["subset"].value_counts().to_dict(),
        "note": "HOLD file only. Do not submit without manual review and comparison.",
    }
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    log("\\n=== V9 SUMMARY ===")
    log(json.dumps(summary, indent=2, ensure_ascii=False))
    log("\\nDiagnostics sample:")
    cols = ["ID", "subset", "chosen_subset", "chosen_score", "chosen_len", "input", "chosen_answer"]
    log(diag_df[cols].head(20).to_string(index=False))
    log("\\nSaved HOLD CSV:", OUT_CSV)
    log("Saved diagnostics:", DIAG_CSV)
    log("NO AUTO SUBMISSION. Review before uploading.")


if __name__ == "__main__":
    main()
