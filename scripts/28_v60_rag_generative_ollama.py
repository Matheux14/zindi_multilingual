# -*- coding: utf-8 -*-
"""
V60 — RAG Generative QA with local Ollama LLM
Competition: Multilingual Health QA in low-resource African languages

Design:
- Uses ONLY official Train/Val/Test + a confirmed baseline submission as fallback.
- Retrieves same-subset examples from Train+Val.
- Calls a local Ollama instruct model to generate 3 column-specific answers.
- Produces SAFE review + multiple submissions.

IMPORTANT:
- This uses a pretrained external LLM via Ollama. Submit only if competition rules allow pretrained public models / external models.
- Do NOT submit generated files before reviewing V60_review.csv and running a small probe.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm


# -----------------------------
# Utilities
# -----------------------------

def norm_text(x: Any) -> str:
    if pd.isna(x):
        return ""
    return " ".join(str(x).replace("\r", " ").replace("\n", " ").split()).strip()


def safe_filename(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def infer_subset_from_id(x: str) -> str:
    # ID_TS_Aka_Gha_...
    parts = str(x).split("_")
    if len(parts) >= 5:
        return parts[2] + "_" + parts[3]
    return "UNKNOWN"


def strip_code_fences(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def extract_json_object(s: str) -> Optional[Dict[str, Any]]:
    s = strip_code_fences(s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Try first {...} block
    m = re.search(r"\{[\s\S]*\}", s)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None
    return None


def clean_answer(s: Any, max_chars: int = 1600) -> str:
    s = norm_text(s)
    s = strip_code_fences(s)
    # remove leading labels if model leaked them
    s = re.sub(r"^(TargetRLF1|TargetR1F1|TargetLLM|Answer|Réponse)\s*[:\-]\s*", "", s, flags=re.I).strip()
    # avoid JSON remnants
    s = s.replace('"TargetRLF1"', '').replace('"TargetR1F1"', '').replace('"TargetLLM"', '')
    s = norm_text(s)
    if len(s) > max_chars:
        # cut at sentence boundary if possible
        cut = s[:max_chars]
        last = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "), cut.rfind("। "))
        if last > 250:
            s = cut[: last + 1].strip()
        else:
            s = cut.strip()
    return s


def bad_generation(s: str) -> bool:
    low = s.lower()
    if not s or len(s) < 20:
        return True
    bad = [
        "as an ai", "i am an ai", "i cannot", "i can't", "i do not have access",
        "i don't have access", "i’m sorry", "i am sorry", "sorry,", "<extra_id",
        "json", "targetrlf1", "targetr1f1", "targetllm",
    ]
    return any(b in low for b in bad)


def sameish(a: str, b: str) -> bool:
    return norm_text(a).lower() == norm_text(b).lower()


@dataclass
class RetrievedExample:
    mem_id: str
    subset: str
    input: str
    output: str
    sim: float
    source: str


@dataclass
class GenerationResult:
    ID: str
    subset: str
    input: str
    retrieval_max_sim: float
    retrieval_mean_sim: float
    generated: int
    fallback_reason: str
    raw_response: str
    TargetRLF1_old: str
    TargetR1F1_old: str
    TargetLLM_old: str
    TargetRLF1_new: str
    TargetR1F1_new: str
    TargetLLM_new: str
    changed_rlf1: int
    changed_r1f1: int
    changed_llm: int
    model: str


# -----------------------------
# Retrieval
# -----------------------------

class SameSubsetRetriever:
    def __init__(self, memory: pd.DataFrame, max_features: int = 200000):
        self.memory = memory.copy()
        self.by_subset: Dict[str, Dict[str, Any]] = {}
        self.max_features = max_features

    def fit(self) -> None:
        print("[retriever] fitting same-subset TF-IDF char_wb...")
        for subset, g in self.memory.groupby("subset", sort=True):
            texts = g["input"].map(norm_text).tolist()
            vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=1,
                max_features=self.max_features,
                dtype=np.float32,
                sublinear_tf=True,
                norm="l2",
            )
            X = vectorizer.fit_transform(texts)
            self.by_subset[subset] = {
                "df": g.reset_index(drop=True),
                "vectorizer": vectorizer,
                "X": X,
            }
            print(f"  subset={subset:8s} rows={len(g):5d} dim={X.shape[1]}")

    def retrieve(self, query: str, subset: str, top_k: int = 6) -> List[RetrievedExample]:
        if subset not in self.by_subset:
            return []
        obj = self.by_subset[subset]
        qv = obj["vectorizer"].transform([norm_text(query)])
        sims = cosine_similarity(qv, obj["X"]).ravel()
        if len(sims) == 0:
            return []
        top_idx = np.argsort(-sims)[:top_k]
        df = obj["df"]
        out: List[RetrievedExample] = []
        for i in top_idx:
            r = df.iloc[int(i)]
            out.append(RetrievedExample(
                mem_id=str(r.get("ID", "")),
                subset=str(r.get("subset", subset)),
                input=norm_text(r.get("input", "")),
                output=norm_text(r.get("output", "")),
                sim=float(sims[int(i)]),
                source=str(r.get("source", "memory")),
            ))
        return out


# -----------------------------
# Ollama client
# -----------------------------

class OllamaClient:
    def __init__(self, model: str, host: str = "http://localhost:11434", timeout: int = 240):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def generate(self, prompt: str, temperature: float = 0.15, top_p: float = 0.9, num_ctx: int = 4096) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": top_p,
                "num_ctx": num_ctx,
                "num_predict": 650,
                "repeat_penalty": 1.08,
            },
        }
        url = f"{self.host}/api/generate"
        resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        return str(data.get("response", ""))


# -----------------------------
# Prompting
# -----------------------------

LANG_HINTS = {
    "Aka_Gha": "The question is in Akan/Twi from Ghana. Answer in Akan/Twi, using the same language style as the examples.",
    "Amh_Eth": "The question is in Amharic from Ethiopia. Answer in Amharic, using the same language style as the examples.",
    "Eng_Gha": "The question is in English for Ghana. Answer in clear English adapted to Ghanaian adolescent health context.",
    "Eng_Uga": "The question is in English for Uganda. Answer in clear English adapted to adolescent health context.",
    "Eng_Ken": "The question is in English for Kenya. Answer in clear English adapted to adolescent health context.",
    "Eng_Eth": "The question is in English for Ethiopia. Answer in clear English adapted to adolescent health context.",
    "Lug_Uga": "The question is in Luganda from Uganda. Answer in Luganda, using the same language style as the examples.",
    "Swa_Ken": "The question is in Swahili from Kenya. Answer in Swahili, using the same language style as the examples.",
}


def make_prompt(question: str, subset: str, examples: List[RetrievedExample]) -> str:
    lang = LANG_HINTS.get(subset, "Answer in the same language as the question.")
    ex_blocks = []
    for j, ex in enumerate(examples, start=1):
        # Keep examples compact to fit context
        ex_q = ex.input[:700]
        ex_a = ex.output[:900]
        ex_blocks.append(
            f"Example {j} (similarity={ex.sim:.3f})\nQuestion: {ex_q}\nAnswer: {ex_a}"
        )
    examples_text = "\n\n".join(ex_blocks)

    return f"""You are writing answers for a multilingual adolescent health question-answering benchmark.

Rules:
- {lang}
- Use the retrieved examples only as style and factual context.
- Answer the user's exact question, not a neighboring question.
- Do not mention that you used examples.
- Do not include markdown, bullet labels like TargetRLF1, or explanations about being an AI.
- Be medically safe, practical, and age-appropriate.
- Keep answers concise but complete.

Column-specific style:
- TargetRLF1: best ordered answer for ROUGE-L; coherent sentences, direct answer, avoid unnecessary detours.
- TargetR1F1: include important keywords and entities likely to match references; still natural.
- TargetLLM: clear, helpful, safe answer that a judge would consider correct.

Retrieved examples from Train/Val:
{examples_text}

Question to answer:
{question}

Return ONLY valid JSON with exactly these keys:
{{
  "TargetRLF1": "...",
  "TargetR1F1": "...",
  "TargetLLM": "..."
}}
"""


# -----------------------------
# Main generation
# -----------------------------

def load_inputs(root: Path, base_csv: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(root / "Train.csv")
    val = pd.read_csv(root / "Val.csv")
    test = pd.read_csv(root / "Test.csv")
    sample = pd.read_csv(root / "SampleSubmission.csv")
    base = pd.read_csv(base_csv)

    for df, name in [(train, "Train"), (val, "Val")]:
        if "input" not in df.columns or "output" not in df.columns or "subset" not in df.columns:
            raise ValueError(f"{name}.csv must have input/output/subset columns")
    for df, name in [(test, "Test")]:
        if "input" not in df.columns or "subset" not in df.columns:
            raise ValueError(f"{name}.csv must have input/subset columns")
    if list(base.columns) != ["ID", "TargetRLF1", "TargetR1F1", "TargetLLM"]:
        raise ValueError("base submission must have ID,TargetRLF1,TargetR1F1,TargetLLM")
    if set(base["ID"].astype(str)) != set(sample["ID"].astype(str)):
        raise ValueError("base submission IDs differ from sample")

    return train, val, test, sample, base


def build_memory(train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    tr = train.copy()
    va = val.copy()
    tr["source"] = "Train"
    va["source"] = "Val"
    mem = pd.concat([tr, va], ignore_index=True)
    mem = mem.dropna(subset=["input", "output", "subset"]).copy()
    mem["input"] = mem["input"].map(norm_text)
    mem["output"] = mem["output"].map(norm_text)
    mem["subset"] = mem["subset"].astype(str)
    mem = mem[(mem["input"].str.len() > 0) & (mem["output"].str.len() > 0)].copy()
    return mem


def generate_one(
    client: OllamaClient,
    question: str,
    subset: str,
    examples: List[RetrievedExample],
    old_r: Tuple[str, str, str],
    min_sim: float,
    temperature: float,
    retries: int = 2,
) -> Tuple[int, str, str, str, str, str]:
    max_sim = max([e.sim for e in examples], default=0.0)
    if max_sim < min_sim:
        return 0, f"max_sim<{min_sim}", "", old_r[0], old_r[1], old_r[2]

    prompt = make_prompt(question, subset, examples)
    last_raw = ""
    for attempt in range(retries + 1):
        try:
            raw = client.generate(prompt, temperature=temperature)
            last_raw = raw
            obj = extract_json_object(raw)
            if not obj:
                # fallback: use raw as single answer if it looks clean
                ans = clean_answer(raw, max_chars=1200)
                if bad_generation(ans):
                    time.sleep(1.0)
                    continue
                return 1, "raw_single_answer", raw, ans, ans, ans

            rlf = clean_answer(obj.get("TargetRLF1", ""), max_chars=1100)
            r1 = clean_answer(obj.get("TargetR1F1", ""), max_chars=1300)
            llm = clean_answer(obj.get("TargetLLM", ""), max_chars=1300)

            if bad_generation(rlf) or bad_generation(r1) or bad_generation(llm):
                time.sleep(1.0)
                continue

            return 1, "generated", raw, rlf, r1, llm
        except Exception as e:
            last_raw = f"ERROR: {repr(e)}"
            time.sleep(1.5 + attempt)
            continue
    return 0, "generation_failed", last_raw, old_r[0], old_r[1], old_r[2]



def strict_clean_answer_v61(x: str) -> str:
    import re
    if x is None:
        return ""
    x = str(x).strip()
    x = x.replace("\\n", " ").replace("\n", " ").replace("\r", " ")
    x = re.sub(r"\s+", " ", x).strip()

    # Rejeter les sorties pseudo-json cass?es
    bad_fragments = ["{ :", "{:", '"target', "target_rlf1", "target_r1f1", "target_llm", "<extra_id", "```"]
    low = x.lower()
    if any(b in low for b in bad_fragments):
        return ""

    # Rejeter si trop de syntaxe JSON visible
    if x.count("{") + x.count("}") + x.count(":") >= 3:
        return ""

    # Rejeter r?ponses trop courtes ou qui ressemblent ? une question
    if len(x) < 60:
        return ""
    if x.endswith("?") or x.lower().startswith(("what ", "how ", "why ", "when ", "where ", "can ")):
        return ""

    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--base", default="work/v19_column_ablation/SUBMISSION_V19_SAFE12_RLF_ONLY_NO_BOM.csv")
    ap.add_argument("--out_dir", default="work/v60_rag_generative_ollama")
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--ollama_host", default="http://localhost:11434")
    ap.add_argument("--top_k", type=int, default=6)
    ap.add_argument("--min_sim", type=float, default=0.18)
    ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=0, help="0 = all test rows; use 20/50 for probe")
    ap.add_argument("--only_subsets", default="", help="comma-separated subsets, e.g. Eng_Gha,Aka_Gha")
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"V60_cache_{safe_filename(args.model)}.jsonl"

    print("=" * 100)
    print("V60 RAG GENERATIVE OLLAMA")
    print(json.dumps(vars(args), indent=2, ensure_ascii=False))
    print("=" * 100)

    train, val, test, sample, base = load_inputs(root, Path(args.base))
    print("Train", train.shape, "Val", val.shape, "Test", test.shape, "Base", base.shape)

    memory = build_memory(train, val)
    print("memory", memory.shape, memory["subset"].value_counts().to_dict())

    retriever = SameSubsetRetriever(memory)
    retriever.fit()

    base_map = base.set_index("ID")[["TargetRLF1", "TargetR1F1", "TargetLLM"]].astype(str).to_dict("index")
    client = OllamaClient(model=args.model, host=args.ollama_host)

    # Resume cache
    done: Dict[str, GenerationResult] = {}
    if args.resume and cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                    done[str(d["ID"])] = GenerationResult(**d)
                except Exception:
                    pass
        print("resume cache rows:", len(done))

    work_test = test.copy()
    work_test["ID"] = work_test["ID"].astype(str)
    work_test["subset"] = work_test["subset"].astype(str)

    if args.only_subsets.strip():
        allowed = {x.strip() for x in args.only_subsets.split(",") if x.strip()}
        work_test = work_test[work_test["subset"].isin(allowed)].copy()
        print("filtered subsets", allowed, work_test.shape)

    if args.limit and args.limit > 0:
        work_test = work_test.head(args.limit).copy()
        print("LIMIT", args.limit, work_test.shape)

    results: List[GenerationResult] = list(done.values())

    with cache_path.open("a", encoding="utf-8") as cache_f:
        for _, row in tqdm(work_test.iterrows(), total=len(work_test), desc="V60 generate"):
            rid = str(row["ID"])
            if rid in done:
                continue
            q = norm_text(row["input"])
            subset = str(row["subset"])
            old = base_map.get(rid, {"TargetRLF1": "", "TargetR1F1": "", "TargetLLM": ""})
            old_tuple = (str(old["TargetRLF1"]), str(old["TargetR1F1"]), str(old["TargetLLM"]))

            examples = retriever.retrieve(q, subset, top_k=args.top_k)
            max_sim = max([e.sim for e in examples], default=0.0)
            mean_sim = float(np.mean([e.sim for e in examples])) if examples else 0.0

            generated, reason, raw, rlf, r1, llm = generate_one(
                client=client,
                question=q,
                subset=subset,
                examples=examples,
                old_r=old_tuple,
                min_sim=args.min_sim,
                temperature=args.temperature,
            )

            # Final conservative guard: do not accept identical/bad text
            if generated:
                if bad_generation(rlf) or bad_generation(r1) or bad_generation(llm):
                    generated = 0
                    reason = "bad_generation_guard"
                    rlf, r1, llm = old_tuple

            res = GenerationResult(
                ID=rid,
                subset=subset,
                input=q,
                retrieval_max_sim=float(max_sim),
                retrieval_mean_sim=float(mean_sim),
                generated=int(generated),
                fallback_reason=reason,
                raw_response=raw,
                TargetRLF1_old=old_tuple[0],
                TargetR1F1_old=old_tuple[1],
                TargetLLM_old=old_tuple[2],
                TargetRLF1_new=rlf,
                TargetR1F1_new=r1,
                TargetLLM_new=llm,
                changed_rlf1=int(not sameish(old_tuple[0], rlf)),
                changed_r1f1=int(not sameish(old_tuple[1], r1)),
                changed_llm=int(not sameish(old_tuple[2], llm)),
                model=args.model,
            )
            cache_f.write(json.dumps(asdict(res), ensure_ascii=False) + "\n")
            cache_f.flush()
            results.append(res)
            if args.sleep > 0:
                time.sleep(args.sleep)

    # If subset/limit probe, only write review and stop without full submission unless all rows covered.
    rev = pd.DataFrame([asdict(r) for r in results]).drop_duplicates("ID", keep="last")
    review_path = out_dir / "V60_review.csv"
    rev.to_csv(review_path, index=False, encoding="utf-8-sig")
    print("review saved", review_path, rev.shape)
    if len(rev):
        print(rev[["subset", "generated", "changed_rlf1", "changed_r1f1", "changed_llm"]].groupby("subset").sum().to_string())
        print("generated rows", int(rev["generated"].sum()), "of", len(rev))

    # Build submissions only for IDs generated; fallback base for others.
    gen_map = rev[rev["generated"].eq(1)].set_index("ID").to_dict("index") if len(rev) else {}

    def write_sub(name: str, cols: List[str]) -> Path:
        sub = base.copy()
        for i, r in sub.iterrows():
            rid = str(r["ID"])
            if rid not in gen_map:
                continue
            if "TargetRLF1" in cols:
                sub.at[i, "TargetRLF1"] = gen_map[rid]["TargetRLF1_new"]
            if "TargetR1F1" in cols:
                sub.at[i, "TargetR1F1"] = gen_map[rid]["TargetR1F1_new"]
            if "TargetLLM" in cols:
                sub.at[i, "TargetLLM"] = gen_map[rid]["TargetLLM_new"]
        out = out_dir / name
        sub.to_csv(out, index=False, encoding="utf-8", lineterminator="\n")
        check = pd.read_csv(out)
        print("CHECK", out)
        print(" shape", check.shape, "ids", check["ID"].nunique(), "nulls", check.isna().sum().to_dict())
        print(" same IDs", set(check["ID"].astype(str)) == set(sample["ID"].astype(str)))
        print(" first bytes", out.read_bytes()[:10])
        return out

    write_sub("SUBMISSION_V60_RLF1_ONLY_ON_V19_NO_BOM.csv", ["TargetRLF1"])
    write_sub("SUBMISSION_V60_ROUGE_ONLY_ON_V19_NO_BOM.csv", ["TargetRLF1", "TargetR1F1"])
    write_sub("SUBMISSION_V60_LLM_ONLY_ON_V19_NO_BOM.csv", ["TargetLLM"])
    write_sub("SUBMISSION_V60_ALL_COLUMNS_ON_V19_NO_BOM.csv", ["TargetRLF1", "TargetR1F1", "TargetLLM"])

    print("DONE V60. Review before submitting.")


if __name__ == "__main__":
    main()
