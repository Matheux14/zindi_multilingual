# -*- coding: utf-8 -*-
"""
V10 — Canonical Question Graph / multi-view candidate miner.
NO SUBMISSION CREATED.

This script builds a multi-view graph between weak Val/Test questions and Train questions.
It backtests candidate propagation on Val, then exports high-confidence Test candidates for manual review.

Run:
  python -u .\scripts\07_v10_build_canonical_question_graph.py
Debug:
  python -u .\scripts\07_v10_build_canonical_question_graph.py --max_valid_rows 300 --max_test_rows 300
"""

from pathlib import Path
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import argparse, json, math, re, time
import numpy as np
import pandas as pd

WEAK_SUBSETS = {"Aka_Gha", "Amh_Eth", "Eng_Gha"}
TARGET_SCOPES = {
    "Aka_Gha": ["Aka_Gha", "Eng_Gha"],
    "Eng_Gha": ["Eng_Gha", "Aka_Gha"],
    "Amh_Eth": ["Amh_Eth", "Eng_Eth"],
}
VIEWS = ["mixed", "word", "char3", "char4", "anchor"]


def log(*a):
    print(*a, flush=True)


def norm(x):
    if x is None:
        return ""
    try:
        if isinstance(x, float) and math.isnan(x):
            return ""
    except Exception:
        pass
    return " ".join(str(x).replace("\r", " ").replace("\n", " ").split()).strip()


def detect_cols(df):
    cols = list(df.columns)
    idc = "ID" if "ID" in cols else cols[0]
    inc = "input" if "input" in cols else ("question" if "question" in cols else cols[1])
    outc = "output" if "output" in cols else ("answer" if "answer" in cols else None)
    subc = "subset" if "subset" in cols else ("language" if "language" in cols else cols[-1])
    return idc, inc, outc, subc


def words(x):
    return re.findall(r"[\wÀ-ÿƐɛƆɔŊŋƝɲĀ-ž]+", norm(x).lower(), flags=re.UNICODE)


def cgrams(x, n=3, cap_chars=340):
    x = re.sub(r"\s+", " ", norm(x).lower())[:cap_chars]
    if len(x) < n:
        return []
    return [x[i:i+n] for i in range(len(x)-n+1)]


def wgrams(ws, n=2):
    return [" ".join(ws[i:i+n]) for i in range(max(0, len(ws)-n+1))]


def uniq_cap(feats, cap=650):
    seen, out = set(), []
    for f in feats:
        if f not in seen:
            seen.add(f); out.append(f)
            if len(out) >= cap:
                break
    return out


def feats(text, view, cap=650):
    ws = words(text)
    if view == "word":
        return uniq_cap(["w:"+w for w in ws if len(w) >= 2] + ["b:"+b for b in wgrams(ws, 2)], cap)
    if view == "char3":
        return uniq_cap(["c3:"+g for g in cgrams(text, 3)], cap)
    if view == "char4":
        return uniq_cap(["c4:"+g for g in cgrams(text, 4)], cap)
    if view == "anchor":
        fs = ["a:"+w for w in ws if len(w) >= 5]
        for q in re.findall(r"['\"]([^'\"]{2,80})['\"]", norm(text)):
            fs += ["q:"+w for w in words(q) if len(w) >= 2]
        return uniq_cap(fs, cap)
    if view == "mixed":
        return uniq_cap(["w:"+w for w in ws if len(w) >= 2] + ["b:"+b for b in wgrams(ws, 2)] + ["c3:"+g for g in cgrams(text, 3)], cap)
    raise ValueError(view)


def jacc(a, b):
    sa, sb = set(a), set(b)
    return len(sa & sb) / max(len(sa | sb), 1) if sa and sb else 0.0


def contain(a, b):
    sa, sb = set(a), set(b)
    return len(sa & sb) / max(min(len(sa), len(sb)), 1) if sa and sb else 0.0


def seq_ratio(a, b):
    a, b = norm(a).lower()[:520], norm(b).lower()[:520]
    return float(SequenceMatcher(None, a, b).ratio()) if a and b else 0.0


def lcs_len(a, b):
    if not a or not b:
        return 0
    a, b = a[:260], b[:260]
    if len(a) < len(b):
        short, long = a, b
    else:
        short, long = b, a
    prev = [0] * (len(short) + 1)
    for tok in long:
        cur = [0]; left = 0
        for j, s in enumerate(short, 1):
            up = prev[j]
            diag = prev[j-1] + 1 if tok == s else 0
            val = max(up, left, diag)
            cur.append(val); left = val
        prev = cur
    return prev[-1]


def rouge(pred, ref):
    p, r = words(pred), words(ref)
    if not p or not r:
        return 0.0, 0.0, 0.0
    cp, cr = Counter(p), Counter(r)
    ov = sum(min(cp[k], cr[k]) for k in cp.keys() & cr.keys())
    pr, rc = ov / max(len(p), 1), ov / max(len(r), 1)
    r1 = 2 * pr * rc / max(pr + rc, 1e-12)
    lcs = lcs_len(p, r)
    prl, rcl = lcs / max(len(p), 1), lcs / max(len(r), 1)
    rl = 2 * prl * rcl / max(prl + rcl, 1e-12)
    return float(r1), float(rl), float((r1 + rl) / 2)


class MVIndex:
    def __init__(self, train):
        self.train = train.reset_index(drop=True)
        self.idx = {}

    def build(self, subset, view):
        key = (subset, view)
        if key in self.idx:
            return
        df = self.train[self.train["subset"].eq(subset)].copy().reset_index(drop=True)
        postings, lengths = defaultdict(list), []
        log(f"[index] subset={subset} view={view} docs={len(df)}")
        for i, row in enumerate(df.itertuples(index=False), 1):
            fs = feats(getattr(row, "input"), view)
            lengths.append(max(len(fs), 1))
            for f in fs:
                postings[f].append(i-1)
        self.idx[key] = {"df": df, "postings": postings, "lengths": np.array(lengths, dtype=np.float32)}

    def retrieve(self, query, subset, qid="", topk_view=12, max_raw=180):
        scopes = TARGET_SCOPES.get(subset, [subset])
        cands = {}
        for scope in scopes:
            for view in VIEWS:
                self.build(scope, view)
                ix = self.idx[(scope, view)]
                df, postings, lengths = ix["df"], ix["postings"], ix["lengths"]
                qfs = feats(query, view)
                scores = defaultdict(float)
                for f in qfs:
                    if view == "anchor": w = 2.5
                    elif view == "word": w = 2.0 if f.startswith("b:") else 1.35
                    elif view == "mixed": w = 1.8 if f.startswith("b:") else (1.4 if f.startswith("w:") else 1.0)
                    else: w = 1.0
                    for di in postings.get(f, []):
                        scores[di] += w
                if not scores:
                    continue
                rank = 0
                for di, raw in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:max_raw]:
                    row = df.iloc[int(di)]
                    cid = str(row["ID"])
                    if cid == str(qid):
                        continue
                    rank += 1
                    if rank > topk_view:
                        break
                    sc = raw / float(math.sqrt(lengths[int(di)]) + 1e-6)
                    if cid not in cands:
                        cands[cid] = {"candidate_id": cid, "candidate_subset": row["subset"], "candidate_question": norm(row["input"]), "candidate_answer": norm(row["output"]), "views": set(), "scores": {}, "ranks": {}}
                    cands[cid]["views"].add(view)
                    cands[cid]["scores"][view] = max(float(sc), cands[cid]["scores"].get(view, -1e9))
                    cands[cid]["ranks"][view] = min(rank, cands[cid]["ranks"].get(view, 10**9))
        out = []
        qw, qc3, qc4 = words(query), cgrams(query, 3), cgrams(query, 4)
        for cand in cands.values():
            cq = cand["candidate_question"]
            cw, cc3, cc4 = words(cq), cgrams(cq, 3), cgrams(cq, 4)
            scores, ranks = cand["scores"], cand["ranks"]
            n_views = len(cand["views"])
            maxs = max(scores.values()) if scores else 0.0
            means = float(np.mean(list(scores.values()))) if scores else 0.0
            minrank = min(ranks.values()) if ranks else 999
            rrf = sum(1.0/(60.0+r) for r in ranks.values())
            wj, wc = jacc(qw, cw), contain(qw, cw)
            c3j, c4j = jacc(qc3, cc3), jacc(qc4, cc4)
            seq = seq_ratio(query, cq)
            same = int(cand["candidate_subset"] == subset)
            consensus = (0.70*means + 0.35*maxs + 4.0*rrf + 0.90*n_views + 2.7*c4j + 1.7*c3j + 1.25*wc + 0.90*seq + 0.25*same)
            row = dict(cand)
            row.pop("scores"); row.pop("ranks")
            row["views"] = "|".join(sorted(cand["views"]))
            row.update({"n_views": n_views, "max_view_score": maxs, "mean_view_score": means, "min_rank": minrank, "rrf": rrf, "same_subset": same, "word_jaccard": wj, "word_containment": wc, "char3_jaccard": c3j, "char4_jaccard": c4j, "seq_ratio": seq, "candidate_answer_len": len(cand["candidate_answer"]), "candidate_question_len": len(cq), "consensus_score": consensus})
            for v in VIEWS:
                row[f"score_{v}"] = scores.get(v, 0.0)
                row[f"rank_{v}"] = ranks.get(v, 999)
            out.append(row)
        return sorted(out, key=lambda d: d["consensus_score"], reverse=True)


def load_data(root):
    train, val, test = pd.read_csv(root/"Train.csv"), pd.read_csv(root/"Val.csv"), pd.read_csv(root/"Test.csv")
    ti, tin, tout, ts = detect_cols(train)
    vi, vin, vout, vs = detect_cols(val)
    xi, xin, _, xs = detect_cols(test)
    train = train[[ti, tin, tout, ts]].rename(columns={ti:"ID", tin:"input", tout:"output", ts:"subset"})
    val = val[[vi, vin, vout, vs]].rename(columns={vi:"ID", vin:"input", vout:"output", vs:"subset"})
    test = test[[xi, xin, xs]].rename(columns={xi:"ID", xin:"input", xs:"subset"})
    for df in [train, val, test]:
        for c in df.columns:
            df[c] = df[c].map(norm)
    return train, val, test


def build_bank(index, qdf, tag, out_dir, topn=12, has_gold=True):
    path = out_dir / f"{tag}_candidate_bank.csv"
    if path.exists():
        log("[cache]", path)
        return pd.read_csv(path)
    rows, t0 = [], time.time()
    for i, q in enumerate(qdf.itertuples(index=False), 1):
        qid, subset, query = getattr(q,"ID"), getattr(q,"subset"), getattr(q,"input")
        gold = getattr(q,"output") if has_gold else ""
        cands = index.retrieve(query, subset, qid=qid, topk_view=topn)
        for rank, c in enumerate(cands[:max(25, topn*5)], 1):
            r = {"query_id": qid, "subset": subset, "query_input": query, "gold_output": gold, "cand_rank": rank}
            r.update(c)
            if has_gold:
                r1, rl, avg = rouge(c["candidate_answer"], gold)
                r.update({"rouge1": r1, "rougeL": rl, "rouge_avg": avg})
            rows.append(r)
        if i % 250 == 0:
            log(f"[{tag}] {i:,}/{len(qdf):,} rows={len(rows):,} elapsed={(time.time()-t0)/60:.1f}m")
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding="utf-8")
    return df


def best_by_rule(bank, rule, min_views=1, min_c4=0.0, min_consensus=None):
    df = bank[(bank["n_views"] >= min_views) & (bank["char4_jaccard"] >= min_c4)].copy()
    if min_consensus is not None:
        df = df[df["consensus_score"] >= min_consensus]
    if len(df) == 0:
        return df
    best = df.sort_values(["query_id","consensus_score","n_views","char4_jaccard","mean_view_score"], ascending=[True,False,False,False,False]).groupby("query_id", group_keys=False).head(1).reset_index(drop=True)
    best["rule"] = rule
    return best


def eval_rules(val_bank, val_q, out_dir):
    qs = [0.50,0.60,0.70,0.75,0.80,0.85,0.90,0.92,0.95]
    thrs = [None] + [float(val_bank["consensus_score"].quantile(q)) for q in qs]
    rows = []
    for mv in [1,2,3,4,5]:
        for mc4 in [0.00,0.08,0.12,0.16,0.20,0.25,0.30]:
            for thr in thrs:
                name = f"views{mv}_c4{mc4:.2f}_thr{('none' if thr is None else round(thr,3))}"
                b = best_by_rule(val_bank, name, mv, mc4, thr)
                if len(b) == 0: continue
                by = {s:{"n":int(len(g)), "avg":float(g["rouge_avg"].mean()), "r1":float(g["rouge1"].mean()), "rl":float(g["rougeL"].mean())} for s,g in b.groupby("subset")}
                rows.append({"rule_name":name,"min_views":mv,"min_char4":mc4,"min_consensus":thr,"n_replaced":int(b["query_id"].nunique()),"coverage":float(b["query_id"].nunique()/max(val_q["ID"].nunique(),1)),"global_avg_on_replaced":float(b["rouge_avg"].mean()),"global_r1_on_replaced":float(b["rouge1"].mean()),"global_rl_on_replaced":float(b["rougeL"].mean()),"by_subset":json.dumps(by, ensure_ascii=False)})
    m = pd.DataFrame(rows).sort_values(["global_avg_on_replaced","n_replaced"], ascending=[False,False])
    m.to_csv(out_dir/"val_rule_metrics.csv", index=False, encoding="utf-8")
    return m


def choose_rule(metrics):
    # Pick a high-quality rule with enough validation support; avoid tiny 5-row rules.
    for min_n in [80, 50, 30, 15]:
        u = metrics[metrics["n_replaced"] >= min_n].copy()
        if len(u):
            return u.sort_values(["global_avg_on_replaced","n_replaced"], ascending=[False,False]).iloc[0].to_dict()
    return metrics.iloc[0].to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out_dir", default="work/v10_canonical_graph")
    ap.add_argument("--topn", type=int, default=12)
    ap.add_argument("--max_valid_rows", type=int, default=0)
    ap.add_argument("--max_test_rows", type=int, default=0)
    args = ap.parse_args()
    root = Path(args.root)
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log("="*90); log("V10 Canonical Question Graph — NO SUBMISSION CREATED"); log("ROOT:", root.resolve()); log("OUT :", out_dir.resolve()); log("="*90)
    train, val, test = load_data(root)
    val_q = val[val["subset"].isin(WEAK_SUBSETS)].copy().reset_index(drop=True)
    test_q = test[test["subset"].isin(WEAK_SUBSETS)].copy().reset_index(drop=True)
    if args.max_valid_rows and len(val_q) > args.max_valid_rows:
        val_q = val_q.sample(args.max_valid_rows, random_state=42).reset_index(drop=True)
    if args.max_test_rows and len(test_q) > args.max_test_rows:
        test_q = test_q.sample(args.max_test_rows, random_state=42).reset_index(drop=True)
    log("Train:", train.shape, train["subset"].value_counts().to_dict())
    log("Val weak:", val_q.shape, val_q["subset"].value_counts().to_dict())
    log("Test weak:", test_q.shape, test_q["subset"].value_counts().to_dict())
    idx = MVIndex(train)
    val_bank = build_bank(idx, val_q, "val", out_dir, args.topn, has_gold=True)
    log("\nVal bank:", val_bank.shape)
    if len(val_bank):
        top1 = val_bank.sort_values(["query_id","consensus_score"], ascending=[True,False]).groupby("query_id", group_keys=False).head(1)
        oracle = val_bank.groupby("query_id")["rouge_avg"].max().mean()
        log("\n=== V10 VAL DIAGNOSTICS ===")
        log("candidate_oracle_avg:", float(oracle))
        log("top1_consensus_avg  :", float(top1["rouge_avg"].mean()))
        log("top1 by subset:")
        log(top1.groupby("subset")[["rouge1","rougeL","rouge_avg"]].mean().to_string())
    metrics = eval_rules(val_bank, val_q, out_dir)
    log("\n=== V10 VAL RULE METRICS TOP 30 ===")
    show = ["rule_name","n_replaced","coverage","global_avg_on_replaced","global_r1_on_replaced","global_rl_on_replaced","by_subset"]
    log(metrics[show].head(30).to_string(index=False) if len(metrics) else "No metrics")
    test_bank = build_bank(idx, test_q, "test", out_dir, args.topn, has_gold=False)
    log("\nTest bank:", test_bank.shape)
    chosen = choose_rule(metrics) if len(metrics) else {}
    if chosen:
        log("\n=== CHOSEN V10 RULE FOR TEST REVIEW ===")
        log(json.dumps({k: chosen[k] for k in ["rule_name","min_views","min_char4","min_consensus","n_replaced","global_avg_on_replaced","coverage"]}, indent=2, ensure_ascii=False))
        review = best_by_rule(test_bank, chosen["rule_name"], int(chosen["min_views"]), float(chosen["min_char4"]), None if pd.isna(chosen["min_consensus"]) else float(chosen["min_consensus"]))
    else:
        review = pd.DataFrame()
    review = review.sort_values("consensus_score", ascending=False).reset_index(drop=True) if len(review) else review
    review.to_csv(out_dir/"test_high_confidence_manual_review.csv", index=False, encoding="utf-8")
    summary = {"val_queries":int(len(val_q)),"test_queries":int(len(test_q)),"val_bank_rows":int(len(val_bank)),"test_bank_rows":int(len(test_bank)),"chosen_rule":chosen,"test_review_rows":int(len(review)),"note":"No submission created. Review test_high_confidence_manual_review.csv manually."}
    with open(out_dir/"v10_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log("\n=== V10 SUMMARY ==="); log(json.dumps(summary, indent=2, ensure_ascii=False))
    if len(review):
        cols = ["query_id","subset","candidate_subset","consensus_score","n_views","char4_jaccard","seq_ratio","query_input","candidate_question","candidate_answer"]
        log("\nTest review preview:")
        log(review[cols].head(30).to_string(index=False))


if __name__ == "__main__":
    main()
