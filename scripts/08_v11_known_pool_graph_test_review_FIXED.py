# -*- coding: utf-8 -*-
r"""
08_v11_known_pool_graph_test_review_FIXED.py

V11 — Known-Pool Canonical Graph for TEST review only.
NO SUBMISSION CREATED.

Memory source = Train + Val.
Target = weak Test subsets only: Aka_Gha, Eng_Gha, Amh_Eth.

Run:
    python -u .\scripts\08_v11_known_pool_graph_test_review_FIXED.py
"""

from pathlib import Path
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json, math, re, time
import numpy as np
import pandas as pd


WEAK_SUBSETS = {"Aka_Gha", "Amh_Eth", "Eng_Gha"}
TARGET_SCOPES = {
    "Aka_Gha": ["Aka_Gha", "Eng_Gha"],
    "Eng_Gha": ["Eng_Gha", "Aka_Gha"],
    "Amh_Eth": ["Amh_Eth", "Eng_Eth"],
}
BASE_CONSENSUS = 12.475682786016954


def log(*args):
    print(*args, flush=True)


def normalize_text(x):
    if x is None:
        return ""
    try:
        if isinstance(x, float) and math.isnan(x):
            return ""
    except Exception:
        pass
    return " ".join(str(x).replace("\r", " ").replace("\n", " ").split()).strip()


def norm_lower(x):
    return normalize_text(x).lower()


def detect_columns(df):
    cols = list(df.columns)
    id_col = "ID" if "ID" in cols else cols[0]
    input_col = "input" if "input" in cols else ("question" if "question" in cols else cols[1])
    output_col = "output" if "output" in cols else ("answer" if "answer" in cols else None)
    subset_col = "subset" if "subset" in cols else ("language" if "language" in cols else cols[-1])
    return id_col, input_col, output_col, subset_col


def tokenize_words(x):
    return re.findall(r"[\wÀ-ÿƐɛƆɔŊŋƝɲĀ-ž]+", norm_lower(x), flags=re.UNICODE)


def char_ngrams(x, n=3, max_chars=320):
    x = re.sub(r"\s+", " ", norm_lower(x))[:max_chars]
    if len(x) < n:
        return []
    return [x[i:i+n] for i in range(len(x)-n+1)]


def word_ngrams(words, n=2):
    if len(words) < n:
        return []
    return [" ".join(words[i:i+n]) for i in range(len(words)-n+1)]


def unique_cap(feats, cap):
    seen, out = set(), []
    for f in feats:
        if f not in seen:
            seen.add(f)
            out.append(f)
            if len(out) >= cap:
                break
    return out


def features_for_view(text, view, cap=550):
    words = tokenize_words(text)
    if view == "word":
        feats = ["w:" + w for w in words if len(w) >= 2]
        feats += ["b:" + bg for bg in word_ngrams(words, 2)]
        return unique_cap(feats, cap)
    if view == "char3":
        return unique_cap(["c3:" + g for g in char_ngrams(text, 3)], cap)
    if view == "char4":
        return unique_cap(["c4:" + g for g in char_ngrams(text, 4)], cap)
    if view == "mixed":
        feats = ["w:" + w for w in words if len(w) >= 2]
        feats += ["b:" + bg for bg in word_ngrams(words, 2)]
        feats += ["c3:" + g for g in char_ngrams(text, 3)]
        return unique_cap(feats, cap)
    if view == "anchor":
        feats = ["a:" + w for w in words if len(w) >= 5]
        quoted = re.findall(r"['\"]([^'\"]{2,60})['\"]", normalize_text(text))
        for q in quoted:
            for w in tokenize_words(q):
                if len(w) >= 2:
                    feats.append("q:" + w)
        return unique_cap(feats, cap)
    raise ValueError(view)


def jaccard(a, b):
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(len(sa | sb), 1)


def containment(a, b):
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(min(len(sa), len(sb)), 1)


def seq_ratio(a, b):
    a = norm_lower(a)[:500]
    b = norm_lower(b)[:500]
    if not a or not b:
        return 0.0
    return float(SequenceMatcher(None, a, b).ratio())


def phrase_hit(text, phrase):
    s, p = norm_lower(text), norm_lower(phrase)
    if not p:
        return False
    if re.fullmatch(r"[a-z0-9 _+\-]+", p):
        pat = r"(?<![a-z0-9])" + re.escape(p).replace(r"\ ", r"\s+") + r"(?![a-z0-9])"
        return re.search(pat, s) is not None
    return p in s


CONCEPTS = {
    "legal_rights": ["legal", "legal rights", "law", "laws", "statutory rape", "age of consent", "human rights", "rights education", "mmara", "mmara kwan", "hokwan"],
    "shelter_housing": ["shelter", "housing", "accommodation", "safe house", "adan", "dabere"],
    "medical_assistance": ["medical assistance", "medical help", "healthcare provider", "health provider", "health screenings", "sexual health screenings", "clinical", "ayaresa"],
    "digital_technology": ["digital", "technology", "telehealth", "telemedicine", "mobile app", "mobile apps", "online platform", "online platforms", "social media", "mfiridwuma", "telefon", "intanɛt"],
    "reflective_practices": ["reflective", "reflection", "self-awareness", "empathy", "reflective practices"],
    "conflict_resolution": ["conflict", "conflict resolution", "problem-solving", "leadership"],
    "sti_testing": ["sti testing", "std testing", "testing for stis", "test for stis", "screening for stis", "sexual health screenings"],
    "sti_general": ["sti", "stis", "std", "stds", "hiv", "herpes", "syphilis", "gonorrhea", "chlamydia", "trichomoniasis", "ኤች አይ ቪ", "ሄርፒስ", "ትሪኮሞኒየሲስ"],
    "post_abortion": ["post-abortion", "post abortion", "abortion care", "after abortion", "abortion"],
    "consent": ["consent", "coercion", "pressure", "pene", "wɔpene"],
    "prenatal_care": ["prenatal", "antenatal", "pregnancy care", "pregnant", "pregnancy", "እርግዝና"],
    "gynecological": ["gynecological", "gynaecological", "gynecology", "gynaecology"],
    "counseling": ["counseling", "counselling", "counselor", "therapy"],
    "contraception": ["contraception", "contraceptives", "family planning", "birth control", "emergency contraception", "nyinsɛn ano"],
    "disability": ["disability", "disabilities", "disabled", "dɛm"],
    "body_image": ["body image", "self-esteem", "appearance", "nipadua mfonini"],
    "media_advertising": ["media", "advertising", "marketing", "representation", "representations", "nsɛm ho amanneɛbɔ", "dawurubɔ", "aguadi"],
    "privacy_confidentiality": ["privacy", "confidentiality", "confidential", "private", "kokoam", "ሚስጥራዊነት"],
    "lgbtq_inclusion": ["lgbtq", "inclusive", "inclusivity", "diversity", "cultural backgrounds", "inclusion"],
    "economic_empowerment": ["economic", "financial", "microfinance", "livelihood", "employment", "sikasɛm"],
    "food_support": ["food assistance", "food support", "nutrition assistance", "ምግብ"],
}
CONFLICTS = {
    "legal_rights": {"shelter_housing", "digital_technology", "counseling", "medical_assistance"},
    "shelter_housing": {"medical_assistance", "legal_rights"},
    "medical_assistance": {"shelter_housing", "legal_rights"},
    "sti_testing": {"post_abortion", "consent", "prenatal_care"},
    "sti_general": {"consent", "prenatal_care", "post_abortion"},
    "post_abortion": {"sti_testing", "prenatal_care", "gynecological"},
    "gynecological": {"post_abortion"},
    "contraception": {"counseling"},
    "disability": {"lgbtq_inclusion"},
    "reflective_practices": {"conflict_resolution"},
    "conflict_resolution": {"reflective_practices"},
}


def concept_hits(text):
    hits = set()
    for name, phrases in CONCEPTS.items():
        for p in phrases:
            if phrase_hit(text, p):
                hits.add(name)
                break
    return hits


STOP_EN = set("""
the a an and or of to in on for with without from by about into through as is are was were be being been
what how why when where who whom whose can could should would may might do does did have has had some any
adolescents adolescent young people youth their they them he she his her it its this that these those
""".split())


class MultiViewQuestionIndex:
    def __init__(self, corpus_df):
        self.corpus_df = corpus_df.reset_index(drop=True)
        self.views = ["mixed", "word", "char3", "char4", "anchor"]
        self.indices = {}

    def build(self, subset, view):
        key = (subset, view)
        if key in self.indices:
            return
        df = self.corpus_df[self.corpus_df["subset"].eq(subset)].copy().reset_index(drop=True)
        postings = defaultdict(list)
        doc_lengths = []
        log(f"[index] subset={subset} view={view} docs={len(df)}")
        for i, row in enumerate(df.itertuples(index=False), 1):
            feats = features_for_view(getattr(row, "input"), view)
            doc_lengths.append(max(len(feats), 1))
            for f in feats:
                postings[f].append(i - 1)
        self.indices[key] = {
            "df": df,
            "postings": postings,
            "doc_lengths": np.array(doc_lengths, dtype=np.float32),
        }

    def retrieve(self, query, subset, topk_per_view=12, max_raw=180):
        scopes = TARGET_SCOPES.get(subset, [subset])
        candidates = {}
        for scope in scopes:
            for view in self.views:
                self.build(scope, view)
                idx = self.indices[(scope, view)]
                df, postings, lengths = idx["df"], idx["postings"], idx["doc_lengths"]
                q_feats = features_for_view(query, view)
                scores = defaultdict(float)
                for f in q_feats:
                    if view == "word":
                        weight = 2.0 if f.startswith("b:") else 1.3
                    elif view == "anchor":
                        weight = 2.5
                    elif view == "mixed":
                        weight = 1.8 if f.startswith("b:") else (1.4 if f.startswith("w:") else 1.0)
                    else:
                        weight = 1.0
                    for di in postings.get(f, []):
                        scores[di] += weight
                if not scores:
                    continue
                view_rank = 0
                for di, raw in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:max_raw]:
                    row = df.iloc[int(di)]
                    view_rank += 1
                    if view_rank > topk_per_view:
                        break
                    cid = str(row["ID"])
                    norm_score = raw / float(math.sqrt(lengths[int(di)]) + 1e-6)
                    if cid not in candidates:
                        candidates[cid] = {
                            "candidate_id": cid,
                            "candidate_source": row["source"],
                            "candidate_subset": row["subset"],
                            "candidate_question": normalize_text(row["input"]),
                            "candidate_answer": normalize_text(row["output"]),
                            "views": set(),
                            "view_scores": {},
                            "view_ranks": {},
                        }
                    candidates[cid]["views"].add(view)
                    candidates[cid]["view_scores"][view] = max(norm_score, candidates[cid]["view_scores"].get(view, -1e9))
                    candidates[cid]["view_ranks"][view] = min(view_rank, candidates[cid]["view_ranks"].get(view, 10**9))

        rows = []
        q_words, q_c3, q_c4 = tokenize_words(query), char_ngrams(query, 3), char_ngrams(query, 4)
        for cand in candidates.values():
            cq = cand["candidate_question"]
            c_words, c_c3, c_c4 = tokenize_words(cq), char_ngrams(cq, 3), char_ngrams(cq, 4)
            vs, vr = cand["view_scores"], cand["view_ranks"]
            n_views = len(cand["views"])
            max_view = max(vs.values()) if vs else 0.0
            mean_view = float(np.mean(list(vs.values()))) if vs else 0.0
            rrf = sum(1.0 / (60.0 + r) for r in vr.values())
            word_cont = containment(q_words, c_words)
            char3_j = jaccard(q_c3, c_c3)
            char4_j = jaccard(q_c4, c_c4)
            seq = seq_ratio(query, cq)
            same_subset = int(cand["candidate_subset"] == subset)
            bridge = int(cand["candidate_subset"] != subset)
            consensus = (
                0.70 * mean_view + 0.35 * max_view + 4.0 * rrf + 0.90 * n_views +
                2.40 * char4_j + 1.70 * char3_j + 1.20 * word_cont + 0.90 * seq +
                0.25 * same_subset - 0.10 * bridge
            )
            row = {
                "candidate_id": cand["candidate_id"],
                "candidate_source": cand["candidate_source"],
                "candidate_subset": cand["candidate_subset"],
                "candidate_question": cand["candidate_question"],
                "candidate_answer": cand["candidate_answer"],
                "n_views": n_views,
                "views": "|".join(sorted(cand["views"])),
                "max_view_score": max_view,
                "mean_view_score": mean_view,
                "min_rank": min(vr.values()) if vr else 999,
                "rrf": rrf,
                "same_subset": same_subset,
                "bridge": bridge,
                "word_jaccard": jaccard(q_words, c_words),
                "word_containment": word_cont,
                "char3_jaccard": char3_j,
                "char4_jaccard": char4_j,
                "seq_ratio": seq,
                "candidate_answer_len": len(cand["candidate_answer"]),
                "candidate_question_len": len(cand["candidate_question"]),
                "consensus_score": consensus,
            }
            rows.append(row)
        return sorted(rows, key=lambda d: d["consensus_score"], reverse=True)


def prepare_data(root):
    train = pd.read_csv(root / "Train.csv")
    val = pd.read_csv(root / "Val.csv")
    test = pd.read_csv(root / "Test.csv")
    train_id, train_in, train_out, train_subset = detect_columns(train)
    val_id, val_in, val_out, val_subset = detect_columns(val)
    test_id, test_in, _, test_subset = detect_columns(test)
    train = train[[train_id, train_in, train_out, train_subset]].rename(columns={train_id:"ID", train_in:"input", train_out:"output", train_subset:"subset"})
    val = val[[val_id, val_in, val_out, val_subset]].rename(columns={val_id:"ID", val_in:"input", val_out:"output", val_subset:"subset"})
    test = test[[test_id, test_in, test_subset]].rename(columns={test_id:"ID", test_in:"input", test_subset:"subset"})
    for df in [train, val, test]:
        for c in df.columns:
            df[c] = df[c].map(normalize_text)
    train["source"] = "Train"
    val["source"] = "Val"
    return train, val, test


def add_anchor_topic_features(bank):
    docs = []
    for c in ["query_input", "candidate_question"]:
        docs.extend(bank[c].dropna().astype(str).tolist())
    dfc = Counter()
    for d in docs:
        for t in set(tokenize_words(d)):
            dfc[t] += 1
    N = max(len(docs), 1)

    def idf(t):
        return math.log((N + 1) / (dfc.get(t, 0) + 1))

    def anchors(text, subset, topk=14):
        arr = []
        for t in tokenize_words(text):
            if len(t) < 4:
                continue
            if subset == "Eng_Gha" and t in STOP_EN:
                continue
            s = idf(t)
            if s < 1.2:
                continue
            arr.append((t, s))
        best = {}
        for t, s in arr:
            best[t] = max(best.get(t, -1), s)
        return [t for t, s in sorted(best.items(), key=lambda x: x[1], reverse=True)[:topk]]

    def row_features(row):
        a = anchors(row["query_input"], str(row["subset"]))
        ct = set(tokenize_words(row["candidate_question"]))
        if not a:
            anchor_n, anchor_hit, anchor_cont, missing = 0, 0, 1.0, ""
        else:
            hit = [x for x in a if x in ct]
            miss = [x for x in a if x not in ct]
            anchor_n, anchor_hit, anchor_cont, missing = len(a), len(hit), len(hit)/len(a), " ".join(miss[:8])

        q = concept_hits(row["query_input"])
        cq = concept_hits(row["candidate_question"])
        ca = concept_hits(row.get("candidate_answer", ""))
        cand = cq | ca
        recall = 1.0 if len(q) == 0 else len(q & cand) / len(q)
        mismatch = 0
        reasons = []
        for qc in q:
            for bc in CONFLICTS.get(qc, set()):
                if bc in cand and qc not in cand:
                    mismatch = 1
                    reasons.append(f"{qc}->{bc}")
            if qc not in cand and qc in CONFLICTS:
                mismatch = 1
                reasons.append(f"missing:{qc}")
        return pd.Series({
            "anchor_n": anchor_n,
            "anchor_hit": anchor_hit,
            "anchor_cont": anchor_cont,
            "anchor_missing": missing,
            "q_concepts": "|".join(sorted(q)),
            "candidate_concepts_any": "|".join(sorted(cand)),
            "concept_n": len(q),
            "concept_recall_any": recall,
            "topic_mismatch": mismatch,
            "mismatch_reasons": "|".join(sorted(set(reasons))),
        })

    log("computing anchor/topic features...")
    return pd.concat([bank, bank.apply(row_features, axis=1)], axis=1)


def choose(df, rule_name, anchor_min, seq_min, min_anchor_n, concept_min, no_mismatch=True):
    x = df.copy()
    x = x[x["n_views"] >= 5]
    x = x[x["char4_jaccard"] >= 0.30]
    x = x[x["consensus_score"] >= BASE_CONSENSUS]
    x = x[x["anchor_cont"] >= anchor_min]
    x = x[x["seq_ratio"] >= seq_min]
    x = x[x["anchor_n"] >= min_anchor_n]
    x = x[x["concept_recall_any"] >= concept_min]
    if no_mismatch:
        x = x[x["topic_mismatch"] == 0]
    if len(x) == 0:
        x["rule"] = rule_name
        return x
    best = (
        x.sort_values(["query_id", "consensus_score", "concept_recall_any", "anchor_cont", "seq_ratio"], ascending=[True, False, False, False, False])
        .groupby("query_id", group_keys=False).head(1).reset_index(drop=True)
    )
    best["rule"] = rule_name
    return best


def main():
    ROOT = Path.cwd()
    OUT = ROOT / "work" / "v11_known_pool_graph"
    OUT.mkdir(parents=True, exist_ok=True)

    log("=" * 100)
    log("V11 Known-Pool Canonical Graph — Train + Val memory — NO SUBMISSION")
    log("ROOT:", ROOT)
    log("OUT :", OUT)
    log("=" * 100)

    train, val, test = prepare_data(ROOT)
    corpus = pd.concat([train, val], ignore_index=True)
    test_q = test[test["subset"].isin(WEAK_SUBSETS)].copy().reset_index(drop=True)

    log("Train:", train.shape, train["subset"].value_counts().to_dict())
    log("Val:", val.shape, val["subset"].value_counts().to_dict())
    log("Corpus:", corpus.shape, corpus["source"].value_counts().to_dict())
    log("Test weak:", test_q.shape, test_q["subset"].value_counts().to_dict())

    bank_path = OUT / "v11_known_pool_candidate_bank.csv"
    if bank_path.exists():
        log("[cache] load", bank_path)
        bank = pd.read_csv(bank_path)
    else:
        index = MultiViewQuestionIndex(corpus)
        rows = []
        t0 = time.time()
        for i, q in enumerate(test_q.itertuples(index=False), 1):
            qid, subset, query = getattr(q, "ID"), getattr(q, "subset"), getattr(q, "input")
            cands = index.retrieve(query, subset, topk_per_view=12)
            for rank, cand in enumerate(cands[:60], 1):
                row = {"query_id": qid, "subset": subset, "query_input": query, "cand_rank": rank}
                row.update(cand)
                rows.append(row)
            if i % 250 == 0:
                log(f"[test] {i:,}/{len(test_q):,} rows={len(rows):,} elapsed={(time.time()-t0)/60:.1f}m")
        bank = pd.DataFrame(rows)
        bank.to_csv(bank_path, index=False, encoding="utf-8")

    log("Candidate bank:", bank.shape)
    bank = add_anchor_topic_features(bank)
    bank.to_csv(OUT / "v11_known_pool_candidate_bank_features.csv", index=False, encoding="utf-8")

    configs = [
        ("strict_v103", 0.75, 0.70, 2, 0.50),
        ("broad_v104", 0.45, 0.75, 4, 0.50),
        ("ambitious", 0.55, 0.70, 3, 0.50),
    ]
    reviews = []
    for name, a, s, n, c in configs:
        df = choose(bank, name, a, s, n, c, True).sort_values(["consensus_score", "seq_ratio"], ascending=[False, False])
        df.to_csv(OUT / f"v11_{name}_review.csv", index=False, encoding="utf-8")
        log("Saved", OUT / f"v11_{name}_review.csv", "rows=", len(df), "source=", df["candidate_source"].value_counts().to_dict() if len(df) else {})
        reviews.append(df)

    union = pd.concat(reviews, ignore_index=True) if reviews else pd.DataFrame()
    if len(union):
        union = (
            union.sort_values(["query_id", "consensus_score", "seq_ratio"], ascending=[True, False, False])
            .groupby("query_id", group_keys=False).head(1)
            .sort_values(["consensus_score", "seq_ratio"], ascending=[False, False])
            .reset_index(drop=True)
        )
    union.to_csv(OUT / "v11_union_review.csv", index=False, encoding="utf-8")

    summary = {
        "test_weak_rows": int(len(test_q)),
        "candidate_bank_rows": int(len(bank)),
        "strict_rows": int(len(reviews[0])) if reviews else 0,
        "broad_rows": int(len(reviews[1])) if len(reviews) > 1 else 0,
        "ambitious_rows": int(len(reviews[2])) if len(reviews) > 2 else 0,
        "union_rows": int(len(union)),
        "union_by_subset": union["subset"].value_counts().to_dict() if len(union) else {},
        "union_by_source": union["candidate_source"].value_counts().to_dict() if len(union) else {},
        "note": "No submission created. Review union file manually.",
    }
    with open(OUT / "v11_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    log("\n=== V11 SUMMARY ===")
    log(json.dumps(summary, indent=2, ensure_ascii=False))

    if len(union):
        log("\n=== V11 UNION PREVIEW TOP 80 ===")
        cols = ["query_id", "subset", "candidate_source", "candidate_subset", "consensus_score", "char4_jaccard", "seq_ratio", "anchor_cont", "concept_n", "concept_recall_any", "topic_mismatch", "q_concepts", "candidate_concepts_any", "mismatch_reasons", "query_input", "candidate_question", "candidate_answer"]
        log(union[cols].head(80).to_string(index=False))


if __name__ == "__main__":
    main()
