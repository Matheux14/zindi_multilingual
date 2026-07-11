# -*- coding: utf-8 -*-
from __future__ import annotations

"""
V70 — LLM candidate selector via Ollama
Goal: stop generating free-form answers. Instead, retrieve Train/Val answers and ask an LLM to select
whether a candidate answer is clearly better than the current base answer.

Modes:
  1) val_eval: validate LLM selection on Val using Train memory only.
  2) test: build submissions on Test using Train+Val memory, starting from V19 and syncing TargetR1F1=TargetRLF1 (V63 base).

No torch required. Uses sklearn TF-IDF + Ollama HTTP API.
"""

import argparse
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import requests
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm


# -----------------------------
# Text helpers / ROUGE
# -----------------------------
def norm_text(x: Any) -> str:
    if pd.isna(x):
        return ""
    s = str(x).replace("\n", " ").replace("\r", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tok(x: str) -> List[str]:
    return re.findall(r"\w+", norm_text(x).lower(), flags=re.UNICODE)


def rouge1_f1(pred: str, ref: str) -> float:
    p = tok(pred); r = tok(ref)
    if not p or not r:
        return 0.0
    from collections import Counter
    cp, cr = Counter(p), Counter(r)
    overlap = sum((cp & cr).values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(p)
    rec = overlap / len(r)
    return 2 * prec * rec / (prec + rec + 1e-12)


def lcs_len(a: List[str], b: List[str]) -> int:
    if not a or not b:
        return 0
    # memory efficient DP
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


def rougeL_f1(pred: str, ref: str) -> float:
    p = tok(pred); r = tok(ref)
    if not p or not r:
        return 0.0
    l = lcs_len(p, r)
    if l == 0:
        return 0.0
    prec = l / len(p)
    rec = l / len(r)
    return 2 * prec * rec / (prec + rec + 1e-12)


def rouge_avg(pred: str, ref: str) -> Tuple[float, float, float]:
    r1 = rouge1_f1(pred, ref)
    rl = rougeL_f1(pred, ref)
    return r1, rl, (r1 + rl) / 2


def truncate(x: str, max_chars: int = 900) -> str:
    x = norm_text(x)
    if len(x) <= max_chars:
        return x
    return x[:max_chars].rsplit(" ", 1)[0] + "..."


# -----------------------------
# Retriever
# -----------------------------
@dataclass
class SubsetRetriever:
    vectorizer: TfidfVectorizer
    matrix: Any
    rows: pd.DataFrame


class SameSubsetTfidfRetriever:
    def __init__(self, memory: pd.DataFrame, text_col: str = "input", answer_col: str = "output"):
        self.memory = memory.copy()
        self.text_col = text_col
        self.answer_col = answer_col
        self.models: Dict[str, SubsetRetriever] = {}

    def fit(self):
        print("[retriever] fitting same-subset TF-IDF char_wb")
        for subset, g in self.memory.groupby("subset"):
            g = g.reset_index(drop=True).copy()
            vect = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=1,
                max_features=60000,
                lowercase=True,
                sublinear_tf=True,
                norm="l2",
            )
            mat = vect.fit_transform(g[self.text_col].fillna("").astype(str))
            self.models[str(subset)] = SubsetRetriever(vect, mat, g)
            print(f"  subset={subset:8s} rows={len(g):5d} dim={mat.shape[1]}")
        return self

    def query(self, question: str, subset: str, top_k: int = 8) -> pd.DataFrame:
        subset = str(subset)
        if subset not in self.models:
            return pd.DataFrame()
        m = self.models[subset]
        qv = m.vectorizer.transform([question])
        sims = (m.matrix @ qv.T).toarray().ravel()
        if len(sims) == 0:
            return pd.DataFrame()
        k = min(top_k, len(sims))
        idx = np.argpartition(-sims, k-1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        out = m.rows.iloc[idx].copy()
        out["sim"] = sims[idx]
        out["rank"] = np.arange(1, len(out) + 1)
        return out


# -----------------------------
# Ollama selector
# -----------------------------
def ollama_generate_json(host: str, model: str, prompt: str, temperature: float = 0.0, timeout: int = 180) -> Dict[str, Any]:
    url = host.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": temperature,
            "num_predict": 160,
        },
    }
    r = requests.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    txt = r.json().get("response", "")
    try:
        return json.loads(txt)
    except Exception:
        # Try to recover first JSON object
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if m:
            return json.loads(m.group(0))
        return {"choice": "BASE", "confidence": 0.0, "reason": "json_parse_failed", "raw": txt}


def build_prompt(question: str, subset: str, base_answer: str | None, candidates: pd.DataFrame, include_base: bool = True) -> str:
    parts = []
    parts.append("You are selecting the best answer for a multilingual adolescent health QA benchmark.")
    parts.append("Choose the answer that most directly and completely answers the QUESTION.")
    parts.append("Prefer answers that are specific, medically/educationally safe, not off-topic, and similar in style to the examples.")
    parts.append("Do NOT rewrite answers. Select exactly one option ID.")
    parts.append("If none of the candidate answers is clearly better than BASE, choose BASE.")
    parts.append("Return JSON only with keys: choice, confidence, reason.")
    parts.append('Valid choices are "BASE" or one of "C1", "C2", ...')
    parts.append("")
    parts.append(f"SUBSET: {subset}")
    parts.append(f"QUESTION: {truncate(question, 700)}")
    parts.append("")
    if include_base and base_answer is not None:
        parts.append(f"BASE: {truncate(base_answer, 900)}")
        parts.append("")
    for i, (_, row) in enumerate(candidates.iterrows(), 1):
        cq = truncate(row.get("input", ""), 500)
        ca = truncate(row.get("output", ""), 900)
        sim = row.get("sim", 0.0)
        parts.append(f"C{i} QUESTION_SIMILARITY={sim:.4f}")
        parts.append(f"C{i} NEIGHBOR_QUESTION: {cq}")
        parts.append(f"C{i} ANSWER: {ca}")
        parts.append("")
    parts.append('JSON example: {"choice":"C2","confidence":0.82,"reason":"C2 directly answers the question and is more complete than BASE."}')
    return "\n".join(parts)


def parse_choice(obj: Dict[str, Any], n_candidates: int) -> Tuple[str, float, str]:
    choice = str(obj.get("choice", "BASE")).strip().upper()
    if choice not in ["BASE"] + [f"C{i}" for i in range(1, n_candidates + 1)]:
        # tolerate raw number
        m = re.search(r"(\d+)", choice)
        if m and 1 <= int(m.group(1)) <= n_candidates:
            choice = f"C{int(m.group(1))}"
        else:
            choice = "BASE"
    try:
        conf = float(obj.get("confidence", 0.0))
    except Exception:
        conf = 0.0
    conf = max(0.0, min(1.0, conf))
    reason = norm_text(obj.get("reason", ""))[:300]
    return choice, conf, reason


def choose_answer(question: str, subset: str, base_answer: str | None, candidates: pd.DataFrame,
                  host: str, model: str, temperature: float, include_base: bool = True) -> Dict[str, Any]:
    if candidates.empty:
        return {"choice":"BASE", "confidence":0.0, "reason":"no_candidates", "answer":base_answer or ""}
    prompt = build_prompt(question, subset, base_answer, candidates, include_base=include_base)
    try:
        obj = ollama_generate_json(host, model, prompt, temperature=temperature)
        choice, conf, reason = parse_choice(obj, len(candidates))
    except Exception as e:
        return {"choice":"BASE", "confidence":0.0, "reason":f"ollama_failed:{type(e).__name__}:{e}", "answer":base_answer or ""}

    if choice == "BASE":
        ans = base_answer or ""
        sel_rank = 0
        sel_sim = 0.0
        neighbor_q = ""
    else:
        idx = int(choice[1:]) - 1
        row = candidates.iloc[idx]
        ans = norm_text(row.get("output", ""))
        sel_rank = int(row.get("rank", idx + 1))
        sel_sim = float(row.get("sim", 0.0))
        neighbor_q = norm_text(row.get("input", ""))
    return {
        "choice": choice,
        "confidence": conf,
        "reason": reason,
        "answer": ans,
        "selected_rank": sel_rank,
        "selected_sim": sel_sim,
        "neighbor_question": neighbor_q,
    }


# -----------------------------
# Modes
# -----------------------------
def load_data(root: Path):
    train = pd.read_csv(root / "Train.csv") if (root / "Train.csv").exists() else pd.read_csv(root / "Train(3).csv")
    val = pd.read_csv(root / "Val.csv") if (root / "Val.csv").exists() else pd.read_csv(root / "Val(1).csv")
    test = pd.read_csv(root / "Test.csv") if (root / "Test.csv").exists() else pd.read_csv(root / "Test(3).csv")
    sample = pd.read_csv(root / "SampleSubmission.csv") if (root / "SampleSubmission.csv").exists() else pd.read_csv(root / "SampleSubmission(4).csv")
    return train, val, test, sample


def make_memory(dfs: List[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for df in dfs:
        tmp = df[["ID", "input", "output", "subset"]].copy()
        rows.append(tmp)
    mem = pd.concat(rows, ignore_index=True)
    mem["input"] = mem["input"].map(norm_text)
    mem["output"] = mem["output"].map(norm_text)
    mem["subset"] = mem["subset"].astype(str)
    mem = mem.drop_duplicates(["subset", "input", "output"]).reset_index(drop=True)
    return mem


def run_val_eval(args):
    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train, val, test, sample = load_data(root)
    mem = make_memory([train])
    retr = SameSubsetTfidfRetriever(mem).fit()

    qdf = val.copy()
    if args.only_subsets:
        allowed = set([x.strip() for x in args.only_subsets.split(",") if x.strip()])
        qdf = qdf[qdf["subset"].astype(str).isin(allowed)].copy()
    if args.limit and args.limit > 0:
        qdf = qdf.head(args.limit).copy()

    rows = []
    for _, row in tqdm(qdf.iterrows(), total=len(qdf), desc="V70 val_eval"):
        q = norm_text(row["input"]); subset = str(row["subset"]); ref = norm_text(row["output"])
        cand = retr.query(q, subset, top_k=args.top_k)
        cand = cand[cand["sim"] >= args.min_sim].copy()
        base_answer = norm_text(cand.iloc[0]["output"]) if len(cand) else ""
        chosen = choose_answer(q, subset, base_answer, cand, args.ollama_host, args.model, args.temperature, include_base=True)
        ans = chosen["answer"]
        b_r1, b_rl, b_avg = rouge_avg(base_answer, ref)
        c_r1, c_rl, c_avg = rouge_avg(ans, ref)
        oracle = 0.0
        oracle_ans = ""
        if len(cand):
            scores = [rouge_avg(a, ref)[2] for a in cand["output"].astype(str)]
            j = int(np.argmax(scores))
            oracle = float(scores[j])
            oracle_ans = norm_text(cand.iloc[j]["output"])
        rows.append({
            "ID": row["ID"], "subset": subset, "input": q, "ref": ref,
            "n_candidates": len(cand), "top_sim": float(cand["sim"].max()) if len(cand) else 0.0,
            "choice": chosen.get("choice"), "confidence": chosen.get("confidence"), "reason": chosen.get("reason"),
            "selected_rank": chosen.get("selected_rank", 0), "selected_sim": chosen.get("selected_sim", 0.0),
            "base_answer": base_answer, "selected_answer": ans, "oracle_answer": oracle_ans,
            "base_rouge1": b_r1, "base_rougeL": b_rl, "base_rouge_avg": b_avg,
            "selected_rouge1": c_r1, "selected_rougeL": c_rl, "selected_rouge_avg": c_avg,
            "oracle_rouge_avg": oracle,
        })
        if args.sleep:
            time.sleep(args.sleep)

    res = pd.DataFrame(rows)
    out = out_dir / "V70_val_eval_review.csv"
    res.to_csv(out, index=False, encoding="utf-8-sig")
    print("saved", out, res.shape)
    if len(res):
        print("\n=== GLOBAL ===")
        print(res[["base_rouge1","base_rougeL","base_rouge_avg","selected_rouge1","selected_rougeL","selected_rouge_avg","oracle_rouge_avg"]].mean().to_string())
        print("\n=== BY SUBSET selected_rouge_avg ===")
        print(res.groupby("subset")[["base_rouge_avg","selected_rouge_avg","oracle_rouge_avg"]].mean().sort_values("selected_rouge_avg", ascending=False).to_string())
        print("\n=== CHOICE COUNTS ===")
        print(res["choice"].value_counts(dropna=False).to_string())


def run_test(args):
    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train, val, test, sample = load_data(root)

    base_path = Path(args.base)
    if not base_path.exists():
        raise FileNotFoundError(base_path)
    base = pd.read_csv(base_path)

    # V63 base: keep TargetRLF1 + TargetLLM, sync TargetR1F1 to TargetRLF1.
    if args.sync_r1_to_rlf1:
        print("[base] syncing TargetR1F1 = TargetRLF1 (V63-style base)")
        base["TargetR1F1"] = base["TargetRLF1"]

    mem = make_memory([train, val])
    retr = SameSubsetTfidfRetriever(mem).fit()

    qdf = test.copy()
    if args.only_subsets:
        allowed = set([x.strip() for x in args.only_subsets.split(",") if x.strip()])
        qdf = qdf[qdf["subset"].astype(str).isin(allowed)].copy()
    if args.limit and args.limit > 0:
        qdf = qdf.head(args.limit).copy()

    base_map = base.set_index("ID").to_dict(orient="index")
    rows = []
    for _, row in tqdm(qdf.iterrows(), total=len(qdf), desc="V70 test_select"):
        rid = str(row["ID"]); q = norm_text(row["input"]); subset = str(row["subset"])
        b = base_map.get(rid, {})
        base_ans = norm_text(b.get("TargetRLF1", ""))
        cand = retr.query(q, subset, top_k=args.top_k)
        cand = cand[cand["sim"] >= args.min_sim].copy()
        chosen = choose_answer(q, subset, base_ans, cand, args.ollama_host, args.model, args.temperature, include_base=True)
        selected = norm_text(chosen.get("answer", ""))
        changed = (chosen.get("choice") != "BASE") and selected and selected != base_ans
        rows.append({
            "ID": rid, "subset": subset, "input": q,
            "n_candidates": len(cand), "top_sim": float(cand["sim"].max()) if len(cand) else 0.0,
            "choice": chosen.get("choice"), "confidence": chosen.get("confidence"), "reason": chosen.get("reason"),
            "selected_rank": chosen.get("selected_rank", 0), "selected_sim": chosen.get("selected_sim", 0.0),
            "neighbor_question": chosen.get("neighbor_question", ""),
            "base_answer": base_ans, "selected_answer": selected,
            "changed": int(changed),
            "old_len": len(base_ans), "new_len": len(selected),
        })
        if args.sleep:
            time.sleep(args.sleep)

    review = pd.DataFrame(rows)
    review_path = out_dir / "V70_test_selection_review.csv"
    review.to_csv(review_path, index=False, encoding="utf-8-sig")
    print("selection review", review_path, review.shape)
    print("changed candidates", int(review["changed"].sum()))
    print("choice counts")
    print(review["choice"].value_counts(dropna=False).to_string())

    # Guard and ranking for submissions.
    ch = review[review["changed"].eq(1)].copy()
    ch = ch[(ch["confidence"] >= args.min_conf) & (ch["selected_sim"] >= args.min_selected_sim)].copy()
    ch = ch[(ch["new_len"] >= args.min_answer_len) & (ch["new_len"] <= args.max_answer_len)].copy()
    ch["priority"] = (
        2.0 * ch["confidence"].astype(float)
        + 1.2 * ch["selected_sim"].astype(float)
        + 0.3 * ch["top_sim"].astype(float)
        - 0.002 * (ch["new_len"] - ch["old_len"]).abs().clip(0, 500)
    )
    ch = ch.sort_values("priority", ascending=False).reset_index(drop=True)
    changed_path = out_dir / "V70_changed_candidates_guarded.csv"
    ch.to_csv(changed_path, index=False, encoding="utf-8-sig")
    print("guarded changes", len(ch), changed_path)
    print(ch[["ID","subset","choice","confidence","selected_sim","old_len","new_len","input","neighbor_question"]].head(30).to_string(index=False))

    # Write submissions: RLF1+R1 sync keep LLM; all sync optional.
    for n in [5, 10, 20, 50, 100, 200]:
        keep = ch.head(n).copy()
        if len(keep) == 0:
            continue
        ans_map = dict(zip(keep["ID"].astype(str), keep["selected_answer"].astype(str)))

        # Main safe: update Rouge columns, keep LLM
        sub = base.copy()
        mask = sub["ID"].astype(str).isin(ans_map.keys())
        sub.loc[mask, "TargetRLF1"] = sub.loc[mask, "ID"].astype(str).map(ans_map)
        sub.loc[mask, "TargetR1F1"] = sub.loc[mask, "ID"].astype(str).map(ans_map)
        f = out_dir / f"SUBMISSION_V70_TOP{len(keep)}_RLF1_R1_SYNC_KEEP_LLM_NO_BOM.csv"
        sub.to_csv(f, index=False, encoding="utf-8", lineterminator="\n")
        check_submission(f, sample)

        # Aggressive: update all columns
        sub2 = base.copy()
        mask2 = sub2["ID"].astype(str).isin(ans_map.keys())
        for col in ["TargetRLF1", "TargetR1F1", "TargetLLM"]:
            sub2.loc[mask2, col] = sub2.loc[mask2, "ID"].astype(str).map(ans_map)
        f2 = out_dir / f"SUBMISSION_V70_TOP{len(keep)}_ALL_SYNC_NO_BOM.csv"
        sub2.to_csv(f2, index=False, encoding="utf-8", lineterminator="\n")
        check_submission(f2, sample)


def check_submission(path: Path, sample: pd.DataFrame):
    df = pd.read_csv(path)
    print("CHECK", path)
    print(" shape", df.shape, "ids", df["ID"].nunique(), "nulls", df.isna().sum().to_dict(), "same IDs", set(df["ID"].astype(str)) == set(sample["ID"].astype(str)), "first", path.read_bytes()[:10])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["val_eval", "test"], default="val_eval")
    ap.add_argument("--root", default=".")
    ap.add_argument("--out_dir", default="work/v70_llm_candidate_selector")
    ap.add_argument("--base", default="work/v19_column_ablation/SUBMISSION_V19_SAFE12_RLF_ONLY_NO_BOM.csv")
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--ollama_host", default="http://localhost:11434")
    ap.add_argument("--top_k", type=int, default=8)
    ap.add_argument("--min_sim", type=float, default=0.20)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--only_subsets", default="")
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--sync_r1_to_rlf1", action="store_true", default=False)
    ap.add_argument("--min_conf", type=float, default=0.72)
    ap.add_argument("--min_selected_sim", type=float, default=0.30)
    ap.add_argument("--min_answer_len", type=int, default=80)
    ap.add_argument("--max_answer_len", type=int, default=1200)
    args = ap.parse_args()

    print("="*100)
    print("V70 LLM CANDIDATE SELECTOR OLLAMA")
    print(json.dumps(vars(args), indent=2))
    print("="*100)

    if args.mode == "val_eval":
        run_val_eval(args)
    else:
        run_test(args)


if __name__ == "__main__":
    main()
