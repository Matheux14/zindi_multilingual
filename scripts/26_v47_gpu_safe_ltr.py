from __future__ import annotations

# ============================================================
# TORCH FIRST PATCH ? Windows CUDA DLL safe load
# Must run after __future__, before pandas/numpy/sklearn/lightgbm imports.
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

import torch
print("[torch-first] torch:", torch.__version__, "cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("[torch-first] gpu:", torch.cuda.get_device_name(0))

import os
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import re
import sys
import json
import gc
import pickle
import random
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from collections import Counter, defaultdict
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import HistGradientBoostingRegressor

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except Exception as e:
    print("[WARN] LightGBM unavailable, fallback sklearn:", e, flush=True)
    HAS_LGBM = False

try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except Exception as e:
    print("[WARN] rank_bm25 unavailable:", e, flush=True)
    HAS_BM25 = False

try:
    from sentence_transformers import SentenceTransformer
    HAS_ST = True
except Exception as e:
    print("[WARN] sentence-transformers unavailable:", e, flush=True)
    HAS_ST = False


@dataclass
class CFG:
    ROOT: str = "."
    WORKDIR: str = "working/mhqa_v47_gpu_safe_ltr"
    SEED: int = 42

    TOPK_TFIDF: int = 45
    TOPK_BM25: int = 45
    TOPK_DENSE: int = 45
    POOL_CAP_PER_QUERY: int = 70

    MAX_TRAIN_QUERIES: int = 3200
    MAX_TRAIN_PAIR_ROWS: int = 220000
    MAX_VAL_PAIR_ROWS: int = 320000

    DENSE_MODELS: tuple = ("BAAI/bge-m3",)
    DENSE_BATCH_SIZE: int = 32
    DENSE_CHUNK_SIZE: int = 256
    MAX_SEQ_LENGTH: int = 192

    TRAIN_HOLDOUT_FRAC: float = 0.18
    LGB_N_ESTIMATORS: int = 800
    LGB_LR: float = 0.035
    LGB_NUM_LEAVES: int = 63

    V19_PATH: str = "work/v19_column_ablation/SUBMISSION_V19_SAFE12_RLF_ONLY_NO_BOM.csv"

cfg = CFG()
ROOT = Path(cfg.ROOT)
WORKDIR = ROOT / cfg.WORKDIR
CKPT_DIR = WORKDIR / "checkpoints"
SUB_DIR = WORKDIR / "submissions"
for d in [WORKDIR, CKPT_DIR, SUB_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def log(*args):
    print(*args, flush=True)


def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def norm_text(x):
    if pd.isna(x):
        return ""
    return " ".join(str(x).replace("\n", " ").replace("\r", " ").split()).strip()


def norm_lower(x):
    return norm_text(x).lower()


def word_tokens(x):
    return re.findall(r"\w+", norm_lower(x), flags=re.UNICODE)


def subset_from_id(x):
    parts = str(x).split("_")
    if len(parts) >= 5 and parts[0] == "ID":
        return parts[2] + "_" + parts[3]
    return "UNK_UNK"


def lang_from_subset(s):
    return str(s).split("_")[0] if "_" in str(s) else str(s)


def country_from_subset(s):
    return str(s).split("_")[-1] if "_" in str(s) else "UNK"


def find_col(df, names):
    for c in names:
        if c in df.columns:
            return c
    return None


def detect_question_col(df):
    c = find_col(df, ["input", "Input", "question", "Question", "query", "Query", "text", "Text"])
    if c:
        return c
    bad = {"ID", "id", "output", "Output", "answer", "Answer", "target", "Target", "subset"}
    cand = [x for x in df.columns if x not in bad and not x.lower().startswith("target")]
    if not cand:
        raise ValueError(f"Cannot detect question column: {df.columns.tolist()}")
    return max(cand, key=lambda x: df[x].astype(str).str.len().mean())


def detect_answer_col(df, q_col):
    c = find_col(df, ["output", "Output", "answer", "Answer", "target", "Target", "TargetRLF1"])
    if c and c != q_col:
        return c
    bad = {"ID", "id", q_col, "subset"}
    cand = [x for x in df.columns if x not in bad]
    if not cand:
        raise ValueError(f"Cannot detect answer column: {df.columns.tolist()}")
    return max(cand, key=lambda x: df[x].astype(str).str.len().mean())


def save_pickle(obj, name):
    p = CKPT_DIR / f"{name}.pkl"
    with open(p, "wb") as f:
        pickle.dump(obj, f)
    return p


def load_pickle(name):
    p = CKPT_DIR / f"{name}.pkl"
    with open(p, "rb") as f:
        return pickle.load(f)


def checkpoint(name, fn, force=False):
    p = CKPT_DIR / f"{name}.pkl"
    if p.exists() and not force:
        log("[ckpt] load", p)
        with open(p, "rb") as f:
            return pickle.load(f)
    log("[ckpt] build", name)
    obj = fn()
    with open(p, "wb") as f:
        pickle.dump(obj, f)
    log("[ckpt] saved", p)
    return obj


def rouge1_f1(pred, ref):
    pt = word_tokens(pred)
    rt = word_tokens(ref)
    if not pt or not rt:
        return 0.0
    pc, rc = Counter(pt), Counter(rt)
    overlap = sum(min(pc[k], rc[k]) for k in pc.keys() & rc.keys())
    if overlap <= 0:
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
                cur.append(prev[j - 1] + 1)
            else:
                cur.append(prev[j] if prev[j] >= cur[-1] else cur[-1])
        prev = cur
    return prev[-1]


def rougeL_f1(pred, ref):
    pt = word_tokens(pred)
    rt = word_tokens(ref)
    if not pt or not rt:
        return 0.0
    l = lcs_len(pt, rt)
    if l <= 0:
        return 0.0
    p = l / len(pt)
    r = l / len(rt)
    return 2 * p * r / (p + r)


def score_predictions(pred_df, pred_col="prediction", ref_col="answer_text"):
    r1, rl = [], []
    for p, r in zip(pred_df[pred_col], pred_df[ref_col]):
        r1v = rouge1_f1(p, r)
        rlv = rougeL_f1(p, r)
        r1.append(r1v)
        rl.append(rlv)
    out = pred_df.copy()
    out["rouge1"] = r1
    out["rougeL"] = rl
    out["rouge_avg"] = (out["rouge1"] + out["rougeL"]) / 2
    metrics = {
        "n": int(len(out)),
        "rouge1": float(out["rouge1"].mean()),
        "rougeL": float(out["rougeL"].mean()),
        "rouge_avg": float(out["rouge_avg"].mean()),
    }
    by_subset = out.groupby("subset")[["rouge1", "rougeL", "rouge_avg"]].mean().sort_values("rouge_avg", ascending=False)
    return out, metrics, by_subset


def make_labeled(df, q_col, a_col, source):
    out = pd.DataFrame({
        "ID": df["ID"].astype(str),
        "query_text": df[q_col].map(norm_text),
        "answer_text": df[a_col].map(norm_text),
        "source_split": source,
    })
    out["subset"] = out["ID"].map(subset_from_id)
    out["lang"] = out["subset"].map(lang_from_subset)
    out["country"] = out["subset"].map(country_from_subset)
    return out[(out["query_text"] != "") & (out["answer_text"] != "")].reset_index(drop=True)


def make_test(df, q_col):
    out = pd.DataFrame({
        "ID": df["ID"].astype(str),
        "query_text": df[q_col].map(norm_text),
        "source_split": "Test",
    })
    out["subset"] = out["ID"].map(subset_from_id)
    out["lang"] = out["subset"].map(lang_from_subset)
    out["country"] = out["subset"].map(country_from_subset)
    return out[out["query_text"] != ""].reset_index(drop=True)


def make_query_df(df, labeled=True):
    cols = {
        "qid": df["ID"].astype(str),
        "query_text": df["query_text"].map(norm_text),
        "subset": df["subset"].astype(str),
        "lang": df["lang"].astype(str),
        "country": df["country"].astype(str),
    }
    if labeled and "answer_text" in df.columns:
        cols["answer_text"] = df["answer_text"].map(norm_text)
    return pd.DataFrame(cols)


def make_corpus_df(df):
    return pd.DataFrame({
        "cid": df["ID"].astype(str),
        "candidate_question": df["query_text"].map(norm_text),
        "candidate_output": df["answer_text"].map(norm_text),
        "candidate_subset": df["subset"].astype(str),
        "candidate_lang": df["lang"].astype(str),
        "candidate_country": df["country"].astype(str),
    })


def topk_from_scores(scores, k):
    if len(scores) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    k = min(k, len(scores))
    if k <= 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return idx.astype(np.int64), scores[idx].astype(np.float32)


def retrieve_tfidf_group(q_texts, c_texts, qids, cids, source_name, topk, ngram=(3, 5)):
    if len(q_texts) == 0 or len(c_texts) == 0:
        return []
    vect = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=ngram,
        min_df=1,
        max_features=300000,
        dtype=np.float32,
        sublinear_tf=True,
        norm="l2",
    )
    Xc = vect.fit_transform(c_texts)
    Xq = vect.transform(q_texts)
    rows = []
    for i in range(Xq.shape[0]):
        sim = (Xq[i] @ Xc.T).toarray().ravel()
        idx, vals = topk_from_scores(sim, topk)
        rows.extend((qids[i], cids[j], source_name, float(sc), rank) for rank, (j, sc) in enumerate(zip(idx, vals), 1))
    return rows


def retrieve_bm25_group(q_texts, c_texts, qids, cids, source_name, topk):
    if not HAS_BM25 or len(q_texts) == 0 or len(c_texts) == 0:
        return []
    c_tok = [word_tokens(x) for x in c_texts]
    bm25 = BM25Okapi(c_tok)
    rows = []
    for i, q in enumerate(q_texts):
        scores = np.asarray(bm25.get_scores(word_tokens(q)), dtype=np.float32)
        idx, vals = topk_from_scores(scores, topk)
        rows.extend((qids[i], cids[j], source_name, float(sc), rank) for rank, (j, sc) in enumerate(zip(idx, vals), 1))
    return rows


def encode_texts_st(model_name, texts, is_query=False, batch_size=32):
    if not HAS_ST:
        raise RuntimeError("sentence-transformers is not available")
    model = SentenceTransformer(model_name, device="cuda")
    try:
        model.max_seq_length = cfg.MAX_SEQ_LENGTH
    except Exception:
        pass
    proc = list(texts)
    if "e5" in model_name.lower():
        prefix = "query: " if is_query else "passage: "
        proc = [prefix + t for t in proc]
    emb = model.encode(
        proc,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)
    del model
    cleanup()
    return emb


def retrieve_dense_group(q_emb, c_emb, qids, cids, source_name, topk, chunk_size=256):
    rows = []
    if len(qids) == 0 or len(cids) == 0:
        return rows
    C = torch.tensor(c_emb, device="cuda", dtype=torch.float32).T
    for start in range(0, len(qids), chunk_size):
        end = min(start + chunk_size, len(qids))
        Q = torch.tensor(q_emb[start:end], device="cuda", dtype=torch.float32)
        sims = Q @ C
        k = min(topk, sims.shape[1])
        vals, idxs = torch.topk(sims, k=k, dim=1)
        vals_np = vals.detach().cpu().numpy()
        idxs_np = idxs.detach().cpu().numpy()
        for ii in range(end - start):
            qid = qids[start + ii]
            for rank in range(k):
                j = int(idxs_np[ii, rank])
                rows.append((qid, cids[j], source_name, float(vals_np[ii, rank]), rank + 1))
        del Q, sims, vals, idxs
        cleanup()
    del C
    cleanup()
    return rows


def build_retrieval_pool(query_df, corpus_df, tag="pool", use_dense=True):
    all_rows = []
    qdf = query_df.copy()
    cdf = corpus_df.copy()
    for subset in sorted(qdf["subset"].unique()):
        qg = qdf[qdf["subset"] == subset].reset_index(drop=True)
        cg = cdf[cdf["candidate_subset"] == subset].reset_index(drop=True)
        if len(qg) == 0 or len(cg) == 0:
            continue
        q_texts = qg["query_text"].tolist()
        c_texts = cg["candidate_question"].tolist()
        qids = qg["qid"].tolist()
        cids = cg["cid"].tolist()
        log(f"[TFIDF] {tag} subset={subset} q={len(qg)} c={len(cg)}")
        all_rows.extend(retrieve_tfidf_group(q_texts, c_texts, qids, cids, "tfidf_35", cfg.TOPK_TFIDF, ngram=(3, 5)))
        all_rows.extend(retrieve_tfidf_group(q_texts, c_texts, qids, cids, "tfidf_24", cfg.TOPK_TFIDF, ngram=(2, 4)))
        log(f"[BM25] {tag} subset={subset} q={len(qg)} c={len(cg)}")
        all_rows.extend(retrieve_bm25_group(q_texts, c_texts, qids, cids, "bm25", cfg.TOPK_BM25))

    if use_dense and HAS_ST:
        for model_name in cfg.DENSE_MODELS:
            mtag = model_name.split("/")[-1].replace("-", "_").lower()
            log(f"[DENSE-ENCODE] {tag} model={model_name} queries={len(qdf)} corpus={len(cdf)}")
            q_emb_all = encode_texts_st(model_name, qdf["query_text"].tolist(), is_query=True, batch_size=cfg.DENSE_BATCH_SIZE)
            c_emb_all = encode_texts_st(model_name, cdf["candidate_question"].tolist(), is_query=False, batch_size=cfg.DENSE_BATCH_SIZE)
            q_pos = {qid: i for i, qid in enumerate(qdf["qid"].tolist())}
            c_pos = {cid: i for i, cid in enumerate(cdf["cid"].tolist())}
            for subset in sorted(qdf["subset"].unique()):
                qids = qdf.loc[qdf["subset"] == subset, "qid"].tolist()
                cids = cdf.loc[cdf["candidate_subset"] == subset, "cid"].tolist()
                if not qids or not cids:
                    continue
                q_idx = [q_pos[x] for x in qids]
                c_idx = [c_pos[x] for x in cids]
                log(f"[DENSE] {tag} {mtag} subset={subset} q={len(qids)} c={len(cids)}")
                all_rows.extend(retrieve_dense_group(q_emb_all[q_idx], c_emb_all[c_idx], qids, cids, f"dense_{mtag}", cfg.TOPK_DENSE, cfg.DENSE_CHUNK_SIZE))
            del q_emb_all, c_emb_all
            cleanup()

    pool = pd.DataFrame(all_rows, columns=["qid", "cid", "source_retriever", "retriever_score", "retriever_rank"])
    log(f"[POOL RAW] {tag}", pool.shape, "sources=", pool["source_retriever"].nunique() if len(pool) else 0)
    return pool


def aggregate_pool(pool, query_df, corpus_df, cap_per_query=None):
    if len(pool) == 0:
        return pd.DataFrame()
    cap_per_query = cap_per_query or cfg.POOL_CAP_PER_QUERY
    sources = sorted(pool["source_retriever"].unique())
    base = pool.groupby(["qid", "cid"]).agg(
        source_count=("source_retriever", "nunique"),
        best_rank=("retriever_rank", "min"),
        mean_rank=("retriever_rank", "mean"),
        max_score=("retriever_score", "max"),
        mean_score=("retriever_score", "mean"),
    ).reset_index()
    for src in sources:
        sub = pool[pool["source_retriever"] == src]
        g = sub.groupby(["qid", "cid"]).agg(**{f"score__{src}": ("retriever_score", "max"), f"rank__{src}": ("retriever_rank", "min")}).reset_index()
        base = base.merge(g, on=["qid", "cid"], how="left")
    base["pool_rank_score"] = base["source_count"].astype(float) * 1000 - base["best_rank"].astype(float) + base["max_score"].fillna(0).astype(float)
    base = base.sort_values(["qid", "pool_rank_score"], ascending=[True, False]).groupby("qid", group_keys=False).head(cap_per_query).reset_index(drop=True)
    feat = base.merge(query_df, on="qid", how="left").merge(corpus_df, on="cid", how="left")
    feat["same_subset"] = (feat["subset"] == feat["candidate_subset"]).astype(np.int8)
    for c in feat.columns:
        if c.startswith("score__"):
            feat[c] = feat[c].fillna(0).astype(np.float32)
        elif c.startswith("rank__"):
            feat[c] = feat[c].fillna(9999).astype(np.float32)
    log("[POOL AGG]", feat.shape)
    return feat


def char_ngrams(x, n=4):
    s = norm_lower(x)
    s = re.sub(r"\s+", " ", s)
    if len(s) < n:
        return set([s]) if s else set()
    return {s[i:i+n] for i in range(len(s)-n+1)}


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def containment(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a))


def add_qc_features(df):
    out = df.copy()
    q = out["query_text"].fillna("").astype(str).tolist()
    cq = out["candidate_question"].fillna("").astype(str).tolist()
    ca = out["candidate_output"].fillna("").astype(str).tolist()
    vals = defaultdict(list)
    for qi, cqi, cai in tqdm(list(zip(q, cq, ca)), desc="QC features"):
        qt, ct, at = set(word_tokens(qi)), set(word_tokens(cqi)), set(word_tokens(cai))
        q3, c3 = char_ngrams(qi, 3), char_ngrams(cqi, 3)
        q4, c4 = char_ngrams(qi, 4), char_ngrams(cqi, 4)
        q_tok, cq_tok, ca_tok = word_tokens(qi), word_tokens(cqi), word_tokens(cai)
        vals["q_word_jaccard"].append(jaccard(qt, ct))
        vals["q_word_containment"].append(containment(qt, ct))
        vals["cq_word_containment"].append(containment(ct, qt))
        vals["ans_query_jaccard"].append(jaccard(qt, at))
        vals["char3_jaccard"].append(jaccard(q3, c3))
        vals["char4_jaccard"].append(jaccard(q4, c4))
        vals["seq_ratio"].append(SequenceMatcher(None, norm_lower(qi), norm_lower(cqi)).ratio())
        vals["q_len_tok"].append(len(q_tok))
        vals["cq_len_tok"].append(len(cq_tok))
        vals["ans_len_tok"].append(len(ca_tok))
        vals["ans_len_char"].append(len(norm_text(cai)))
    for k, v in vals.items():
        out[f"v47_{k}"] = np.asarray(v, dtype=np.float32)
    out["v47_ans_query_ratio"] = out["v47_ans_len_tok"] / (out["v47_q_len_tok"] + 1.0)
    out["v47_cq_query_ratio"] = out["v47_cq_len_tok"] / (out["v47_q_len_tok"] + 1.0)
    out["v47_ans_len_penalty_short"] = (out["v47_ans_len_tok"] < 25).astype(np.float32)
    out["v47_ans_len_penalty_long"] = (out["v47_ans_len_tok"] > 180).astype(np.float32)
    out["v47_near_duplicate_q"] = ((out["v47_seq_ratio"] >= 0.82) | (out["v47_char4_jaccard"] >= 0.55) | (out["v47_q_word_containment"] >= 0.70)).astype(np.float32)
    return out


def make_feature_matrix(feat_df, fit=False, encoders=None):
    df = add_qc_features(feat_df)
    encoders = encoders or {}
    cat_cols = ["subset", "candidate_subset", "lang", "candidate_lang", "country", "candidate_country"]
    for c in cat_cols:
        df[c] = df[c].fillna("NA").astype(str)
        if fit:
            le = LabelEncoder()
            df[f"enc_{c}"] = le.fit_transform(df[c])
            encoders[c] = le
        else:
            le = encoders[c]
            known = set(le.classes_)
            fallback = "NA" if "NA" in known else le.classes_[0]
            vals = df[c].map(lambda x: x if x in known else fallback)
            df[f"enc_{c}"] = le.transform(vals)
    numeric_cols = []
    for c in df.columns:
        if c in ["qid", "cid", "query_text", "answer_text", "candidate_question", "candidate_output"]:
            continue
        if c in cat_cols:
            continue
        if c.startswith("score__") or c.startswith("rank__") or c.startswith("v47_") or c.startswith("enc_"):
            numeric_cols.append(c)
        elif c in ["source_count", "best_rank", "mean_rank", "max_score", "mean_score", "same_subset", "pool_rank_score"]:
            numeric_cols.append(c)
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float32)
    return df, numeric_cols, encoders


def add_labels(feat_df):
    df = feat_df.copy()
    r1, rl = [], []
    for pred, ref in tqdm(list(zip(df["candidate_output"], df["answer_text"])), desc="ROUGE labels"):
        r1v = rouge1_f1(pred, ref)
        rlv = rougeL_f1(pred, ref)
        r1.append(r1v)
        rl.append(rlv)
    df["label_r1"] = np.asarray(r1, dtype=np.float32)
    df["label_rl"] = np.asarray(rl, dtype=np.float32)
    df["label_avg"] = (df["label_r1"] + df["label_rl"]) / 2
    return df


def cap_rows(df, max_rows, seed=42):
    if max_rows is None or len(df) <= max_rows:
        return df.reset_index(drop=True)
    if "label_avg" in df.columns:
        top = df.sort_values("label_avg", ascending=False).groupby("qid", group_keys=False).head(4)
        rest = df.drop(top.index, errors="ignore")
        need = max_rows - len(top)
        if need > 0:
            rest = rest.sample(min(need, len(rest)), random_state=seed)
            out = pd.concat([top, rest], ignore_index=True)
        else:
            out = top.sample(max_rows, random_state=seed)
        return out.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df.sample(max_rows, random_state=seed).reset_index(drop=True)


def train_regressor(X, y, name):
    if HAS_LGBM:
        model = LGBMRegressor(
            n_estimators=cfg.LGB_N_ESTIMATORS,
            learning_rate=cfg.LGB_LR,
            num_leaves=cfg.LGB_NUM_LEAVES,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.05,
            reg_lambda=0.25,
            random_state=cfg.SEED,
            n_jobs=-1,
            objective="regression",
        )
    else:
        model = HistGradientBoostingRegressor(learning_rate=0.04, max_iter=450, max_leaf_nodes=63, l2_regularization=0.05, random_state=cfg.SEED)
    log("[train]", name, X.shape)
    model.fit(X, y)
    return model


def select_predictions(pair_df, score_col):
    idx = pair_df.groupby("qid")[score_col].idxmax()
    sel = pair_df.loc[idx].copy()
    out = sel[["qid", "subset", "query_text", "answer_text", "candidate_output", score_col]].copy()
    out = out.rename(columns={"qid": "ID", "candidate_output": "prediction"})
    return out.reset_index(drop=True), sel


def write_submission(path, answers_rl, answers_r1, answers_llm, sample):
    sub = sample.copy()
    sub["TargetRLF1"] = sub["ID"].astype(str).map(answers_rl).fillna("")
    sub["TargetR1F1"] = sub["ID"].astype(str).map(answers_r1).fillna("")
    sub["TargetLLM"] = sub["ID"].astype(str).map(answers_llm).fillna("")
    sub = sub[["ID", "TargetRLF1", "TargetR1F1", "TargetLLM"]]
    sub.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return sub


def check_submission(p, sample):
    df = pd.read_csv(p)
    log("CHECK:", p)
    log(" shape:", df.shape)
    log(" ids unique:", df["ID"].nunique())
    log(" nulls:", df.isna().sum().to_dict())
    log(" same IDs as sample:", set(df["ID"].astype(str)) == set(sample["ID"].astype(str)))
    log(" same shape as sample:", df.shape == sample.shape)
    log(" first bytes:", p.read_bytes()[:10])
    log(" header:", p.read_text(encoding="utf-8").splitlines()[0])


def main():
    seed_everything(cfg.SEED)
    log("=" * 100)
    log("V47 GPU SAFE LTR")
    log("CONFIG", json.dumps(asdict(cfg), indent=2))
    log("Python", sys.executable)
    log("torch", torch.__version__, "cuda", torch.cuda.is_available(), "torch.cuda", torch.version.cuda)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not visible. Select the .venv_mt5 CUDA kernel/environment.")
    log("GPU", torch.cuda.get_device_name(0))
    log("WORKDIR", WORKDIR)
    log("=" * 100)

    train_raw = pd.read_csv(ROOT / "Train.csv")
    val_raw = pd.read_csv(ROOT / "Val.csv")
    test_raw = pd.read_csv(ROOT / "Test.csv")
    sample = pd.read_csv(ROOT / "SampleSubmission.csv")

    tq, vq, teq = detect_question_col(train_raw), detect_question_col(val_raw), detect_question_col(test_raw)
    ta, va = detect_answer_col(train_raw, tq), detect_answer_col(val_raw, vq)
    log("Train", train_raw.shape, "q", tq, "a", ta)
    log("Val", val_raw.shape, "q", vq, "a", va)
    log("Test", test_raw.shape, "q", teq)

    train_df = make_labeled(train_raw, tq, ta, "Train")
    val_df = make_labeled(val_raw, vq, va, "Val")
    test_df = make_test(test_raw, teq)
    all_labeled = pd.concat([train_df, val_df], ignore_index=True)
    log("train_df", train_df.shape, train_df["subset"].value_counts().to_dict())
    log("val_df", val_df.shape, val_df["subset"].value_counts().to_dict())
    log("test_df", test_df.shape, test_df["subset"].value_counts().to_dict())

    # Split Train for supervised pair training
    sss = StratifiedShuffleSplit(n_splits=1, test_size=cfg.TRAIN_HOLDOUT_FRAC, random_state=cfg.SEED)
    idx_train, idx_hold = next(sss.split(train_df, train_df["subset"]))
    train_corpus_split = train_df.iloc[idx_train].reset_index(drop=True)
    train_query_holdout = train_df.iloc[idx_hold].reset_index(drop=True)
    if len(train_query_holdout) > cfg.MAX_TRAIN_QUERIES:
        train_query_holdout = train_query_holdout.sample(cfg.MAX_TRAIN_QUERIES, random_state=cfg.SEED).reset_index(drop=True)
    log("train_corpus_split", train_corpus_split.shape)
    log("train_query_holdout", train_query_holdout.shape)

    train_q = make_query_df(train_query_holdout, labeled=True)
    train_corpus = make_corpus_df(train_corpus_split)

    def build_train_pairs():
        pool = build_retrieval_pool(train_q, train_corpus, tag="train_holdout", use_dense=True)
        feat = aggregate_pool(pool, train_q, train_corpus, cfg.POOL_CAP_PER_QUERY)
        feat = add_labels(feat)
        return cap_rows(feat, cfg.MAX_TRAIN_PAIR_ROWS, cfg.SEED)

    train_pairs = checkpoint("v47_train_pairs_labeled", build_train_pairs, force=False)
    log("train_pairs", train_pairs.shape)

    train_feat, feature_cols, encoders = make_feature_matrix(train_pairs, fit=True)
    X = train_feat[feature_cols].values
    models = {
        "r1": train_regressor(X, train_feat["label_r1"].values, "initial rouge1"),
        "rl": train_regressor(X, train_feat["label_rl"].values, "initial rougeL"),
        "avg": train_regressor(X, train_feat["label_avg"].values, "initial avg"),
    }
    save_pickle({"models": models, "feature_cols": feature_cols, "encoders": encoders}, "v47_ltr_initial_models")
    log("initial features", len(feature_cols))

    # Official Val evaluation against Train corpus only
    val_q = make_query_df(val_df, labeled=True)
    val_corpus = make_corpus_df(train_df)

    def build_val_pairs():
        pool = build_retrieval_pool(val_q, val_corpus, tag="official_val", use_dense=True)
        feat = aggregate_pool(pool, val_q, val_corpus, cfg.POOL_CAP_PER_QUERY)
        return add_labels(feat)

    val_pairs = checkpoint("v47_val_pairs_labeled", build_val_pairs, force=False)
    log("val_pairs", val_pairs.shape)
    val_feat, _, _ = make_feature_matrix(val_pairs, fit=False, encoders=encoders)
    for k, m in models.items():
        val_feat[f"pred_{k}"] = m.predict(val_feat[feature_cols].values).astype(np.float32)

    metrics_rows = []
    for score_col in ["pred_r1", "pred_rl", "pred_avg"]:
        pred, _ = select_predictions(val_feat, score_col)
        scored, metrics, by_subset = score_predictions(pred)
        log("\n================", score_col, "================")
        log(json.dumps(metrics, indent=2))
        log(by_subset.to_string())
        metrics_rows.append({"selector": score_col, **metrics})
        by_subset.to_csv(WORKDIR / f"v47_validation_by_subset_{score_col}.csv")

    oracle_idx = val_feat.groupby("qid")["label_avg"].idxmax()
    oracle = val_feat.loc[oracle_idx][["qid", "subset", "query_text", "answer_text", "candidate_output"]].rename(columns={"qid": "ID", "candidate_output": "prediction"})
    _, oracle_metrics, oracle_by_subset = score_predictions(oracle)
    log("\n================ ORACLE AVG IN POOL ================")
    log(json.dumps(oracle_metrics, indent=2))
    log(oracle_by_subset.to_string())
    pd.DataFrame(metrics_rows).to_csv(WORKDIR / "v47_validation_global_metrics.csv", index=False)
    oracle_by_subset.to_csv(WORKDIR / "v47_validation_oracle_by_subset.csv")

    # Final training: train-holdout pairs + official Val pairs as supervised pairs
    val_train_pairs = cap_rows(val_pairs, cfg.MAX_VAL_PAIR_ROWS, cfg.SEED + 1)
    final_pairs = pd.concat([train_pairs, val_train_pairs], ignore_index=True).sample(frac=1, random_state=cfg.SEED).reset_index(drop=True)
    log("final_pairs", final_pairs.shape)
    final_feat, final_feature_cols, final_encoders = make_feature_matrix(final_pairs, fit=True)
    Xf = final_feat[final_feature_cols].values
    final_models = {
        "r1": train_regressor(Xf, final_feat["label_r1"].values, "FINAL rouge1"),
        "rl": train_regressor(Xf, final_feat["label_rl"].values, "FINAL rougeL"),
        "avg": train_regressor(Xf, final_feat["label_avg"].values, "FINAL avg"),
    }
    save_pickle({"models": final_models, "feature_cols": final_feature_cols, "encoders": final_encoders}, "v47_ltr_final_models")

    # Test retrieval from Train+Val
    test_q = make_query_df(test_df, labeled=False)
    test_corpus = make_corpus_df(all_labeled)

    def build_test_pairs():
        pool = build_retrieval_pool(test_q, test_corpus, tag="test", use_dense=True)
        return aggregate_pool(pool, test_q, test_corpus, cfg.POOL_CAP_PER_QUERY)

    test_pairs = checkpoint("v47_test_pairs", build_test_pairs, force=False)
    test_feat, _, _ = make_feature_matrix(test_pairs, fit=False, encoders=final_encoders)
    for k, m in final_models.items():
        test_feat[f"pred_{k}"] = m.predict(test_feat[final_feature_cols].values).astype(np.float32)

    def select_test(score_col):
        idx = test_feat.groupby("qid")[score_col].idxmax()
        sel = test_feat.loc[idx].copy()
        return dict(zip(sel["qid"].astype(str), sel["candidate_output"].astype(str))), sel

    ans_r1, sel_r1 = select_test("pred_r1")
    ans_rl, sel_rl = select_test("pred_rl")
    ans_avg, sel_avg = select_test("pred_avg")

    metric_path = SUB_DIR / "SUBMISSION_V47_GPU_SAFE_METRIC_SPECIFIC_NO_BOM.csv"
    avg_path = SUB_DIR / "SUBMISSION_V47_GPU_SAFE_AVG_ALL_COLUMNS_NO_BOM.csv"
    write_submission(metric_path, ans_rl, ans_r1, ans_avg, sample)
    write_submission(avg_path, ans_avg, ans_avg, ans_avg, sample)

    overlay_path = None
    v19_path = ROOT / cfg.V19_PATH
    if v19_path.exists():
        sub_v19 = pd.read_csv(v19_path)
        sub_overlay = sub_v19.copy()
        before = sub_overlay["TargetRLF1"].astype(str).copy()
        sub_overlay["TargetRLF1"] = sub_overlay["ID"].astype(str).map(ans_rl).fillna(sub_overlay["TargetRLF1"])
        changed = int((before != sub_overlay["TargetRLF1"].astype(str)).sum())
        overlay_path = SUB_DIR / "SUBMISSION_V47_GPU_SAFE_RLF_ONLY_OVERLAY_ON_V19_NO_BOM.csv"
        sub_overlay.to_csv(overlay_path, index=False, encoding="utf-8", lineterminator="\n")
        log("V19 overlay changed rows", changed)

    review_cols = [
        "qid", "subset", "query_text", "candidate_subset", "candidate_question", "candidate_output",
        "pred_r1", "pred_rl", "pred_avg", "source_count", "best_rank", "max_score",
        "v47_seq_ratio", "v47_char4_jaccard", "v47_q_word_containment"
    ]
    review = sel_avg[review_cols].rename(columns={"qid": "ID"})
    review_path = SUB_DIR / "V47_test_selected_avg_review.csv"
    review.to_csv(review_path, index=False, encoding="utf-8-sig")

    log("\n=== OUTPUTS ===")
    log("metric-specific", metric_path)
    log("avg all columns", avg_path)
    log("rlf overlay", overlay_path)
    log("review", review_path)

    check_submission(metric_path, sample)
    check_submission(avg_path, sample)
    if overlay_path:
        check_submission(overlay_path, sample)

    log("\nDONE. Do not submit before checking v47_validation_global_metrics.csv and selected review.")


if __name__ == "__main__":
    main()
