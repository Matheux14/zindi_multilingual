# -*- coding: utf-8 -*-
"""
08_v11_known_pool_graph_test_review.py

V11 — Known-Pool Canonical Graph for TEST review only.
NO SUBMISSION CREATED.

Uses the already-created V10 functions, but changes memory corpus from Train-only to Train+Val.
This is the important jump: Val has labeled answers, so it can become extra canonical memory for Test.

Run from project root:
    python -u .\scripts\08_v11_known_pool_graph_test_review.py
"""

from pathlib import Path
from collections import Counter
import importlib.util
import json, math, re
import pandas as pd

ROOT = Path.cwd()
OUT = ROOT / "work" / "v11_known_pool_graph"
OUT.mkdir(parents=True, exist_ok=True)

V10_PATH = ROOT / "scripts" / "07_v10_build_canonical_question_graph.py"
spec = importlib.util.spec_from_file_location("v10mod", V10_PATH)
v10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v10)

WEAK_SUBSETS = {"Aka_Gha", "Amh_Eth", "Eng_Gha"}
BASE_CONSENSUS = 12.475682786016954

STOP_EN = set("""
the a an and or of to in on for with without from by about into through as is are was were be being been
what how why when where who whom whose can could should would may might do does did have has had some any
adolescents adolescent young people youth their they them he she his her it its this that these those
""".split())

CONCEPTS = {
    "legal_rights": ["legal", "legal rights", "law", "laws", "statutory rape", "age of consent", "human rights", "rights education", "mmara", "mmara kwan", "hokwan"],
    "shelter_housing": ["shelter", "housing", "accommodation", "safe house", "adan", "dabere"],
    "medical_assistance": ["medical assistance", "medical help", "healthcare provider", "health provider", "health screenings", "sexual health screenings", "clinical", "ayaresa"],
    "digital_technology": ["digital", "technology", "telehealth", "telemedicine", "mobile app", "mobile apps", "online platform", "online platforms", "social media", "mfiridwuma", "telefon", "intanɛt"],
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
    "sexual_violence": ["sexual violence", "rape", "assault", "abuse", "violence", "basabasayɛ", "ayayade"],
    "mental_health": ["mental health", "self-esteem", "adwenemyare", "anxiety", "depression"],
    "sleep": ["sleep"],
}

CONFLICTS = {
    "legal_rights": {"shelter_housing", "digital_technology", "counseling", "medical_assistance"},
    "shelter_housing": {"medical_assistance", "legal_rights"},
    "medical_assistance": {"shelter_housing", "legal_rights"},
    "sti_testing": {"post_abortion", "consent", "prenatal_care"},
    "sti_general": {"consent", "prenatal_care", "post_abortion"},
    "post_abortion": {"sti_testing", "prenatal_care", "gynecological", "mental_health"},
    "gynecological": {"post_abortion"},
    "contraception": {"counseling"},
    "disability": {"lgbtq_inclusion"},
    "sexual_violence": {"digital_technology"},
    "sleep": {"prenatal_care", "consent"},
}


def norm(x):
    if pd.isna(x):
        return ""
    return " ".join(str(x).replace("\n", " ").replace("\r", " ").split()).strip().lower()


def toks(x):
    return re.findall(r"[\wÀ-ÿƐɛƆɔŊŋƝɲĀ-ž]+", norm(x), flags=re.UNICODE)


def phrase_hit(text, phrase):
    s = norm(text)
    p = norm(phrase)
    if not p:
        return False
    if re.fullmatch(r"[a-z0-9 _+\-]+", p):
        pat = r"(?<![a-z0-9])" + re.escape(p).replace(r"\ ", r"\s+") + r"(?![a-z0-9])"
        return re.search(pat, s) is not None
    return p in s


def concept_hits(text):
    hits = set()
    for name, phrases in CONCEPTS.items():
        for p in phrases:
            if phrase_hit(text, p):
                hits.add(name)
                break
    return hits


def add_features(bank):
    docs = []
    for c in ["query_input", "candidate_question"]:
        docs.extend(bank[c].dropna().astype(str).tolist())

    dfc = Counter()
    for d in docs:
        for t in set(toks(d)):
            dfc[t] += 1

    N = max(len(docs), 1)
    def idf(t):
        return math.log((N + 1) / (dfc.get(t, 0) + 1))

    def anchors(text, subset, topk=14):
        arr = []
        for t in toks(text):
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
        ct = set(toks(row["candidate_question"]))
        if not a:
            anchor_n, anchor_hit, anchor_cont, anchor_missing = 0, 0, 1.0, ""
        else:
            hit = [x for x in a if x in ct]
            miss = [x for x in a if x not in ct]
            anchor_n, anchor_hit, anchor_cont, anchor_missing = len(a), len(hit), len(hit)/len(a), " ".join(miss[:8])

        q = concept_hits(row["query_input"])
        cq = concept_hits(row["candidate_question"])
        ca = concept_hits(row.get("candidate_answer", ""))
        cand = cq | ca
        recall_any = 1.0 if len(q) == 0 else len(q & cand) / len(q)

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
            "anchor_missing": anchor_missing,
            "q_concepts": "|".join(sorted(q)),
            "candidate_concepts_any": "|".join(sorted(cand)),
            "concept_n": len(q),
            "concept_recall_any": recall_any,
            "topic_mismatch": mismatch,
            "mismatch_reasons": "|".join(sorted(set(reasons))),
        })

    print("computing features...", flush=True)
    return pd.concat([bank, bank.apply(row_features, axis=1)], axis=1)


def choose(df, name, anchor_min, seq_min, min_anchor_n, concept_min):
    x = df.copy()
    x = x[x["n_views"] >= 5]
    x = x[x["char4_jaccard"] >= 0.30]
    x = x[x["consensus_score"] >= BASE_CONSENSUS]
    x = x[x["anchor_cont"] >= anchor_min]
    x = x[x["seq_ratio"] >= seq_min]
    x = x[x["anchor_n"] >= min_anchor_n]
    x = x[x["concept_recall_any"] >= concept_min]
    x = x[x["topic_mismatch"] == 0]

    if len(x) == 0:
        x["rule"] = name
        return x

    out = (
        x.sort_values(
            ["query_id", "consensus_score", "concept_recall_any", "anchor_cont", "seq_ratio"],
            ascending=[True, False, False, False, False],
        )
        .groupby("query_id", group_keys=False)
        .head(1)
        .sort_values(["consensus_score", "seq_ratio"], ascending=[False, False])
        .reset_index(drop=True)
    )
    out["rule"] = name
    return out


def main():
    print("=" * 100, flush=True)
    print("V11 Known-Pool Canonical Graph — Train + Val memory — NO SUBMISSION", flush=True)
    print("ROOT:", ROOT, flush=True)
    print("OUT :", OUT, flush=True)
    print("=" * 100, flush=True)

    train, val, test = v10.prepare_data(ROOT)
    train = train.copy(); val = val.copy()
    train["source"] = "Train"
    val["source"] = "Val"
    corpus = pd.concat([train, val], ignore_index=True)

    test_q = test[test["subset"].isin(WEAK_SUBSETS)].copy().reset_index(drop=True)

    print("Train:", train.shape, train["subset"].value_counts().to_dict(), flush=True)
    print("Val  :", val.shape, val["subset"].value_counts().to_dict(), flush=True)
    print("Corpus:", corpus.shape, corpus["source"].value_counts().to_dict(), flush=True)
    print("Test weak:", test_q.shape, test_q["subset"].value_counts().to_dict(), flush=True)

    bank_path = OUT / "v11_known_pool_candidate_bank.csv"
    if bank_path.exists():
        print("[cache] load", bank_path, flush=True)
        bank = pd.read_csv(bank_path)
    else:
        index = v10.MultiViewQuestionIndex(corpus)
        bank = v10.build_candidate_bank(index, test_q, "v11_known_pool_test", OUT, topn=12, has_gold=False)
        bank.to_csv(bank_path, index=False, encoding="utf-8")

    # add source for candidate ids
    id_to_source = dict(zip(corpus["ID"].astype(str), corpus["source"].astype(str)))
    bank["candidate_source"] = bank["candidate_id"].astype(str).map(id_to_source).fillna("UNKNOWN")

    bank = add_features(bank)
    bank.to_csv(OUT / "v11_known_pool_candidate_bank_features.csv", index=False, encoding="utf-8")

    rules = {
        "strict_v103": dict(anchor_min=0.75, seq_min=0.70, min_anchor_n=2, concept_min=0.50),
        "broad_v104": dict(anchor_min=0.45, seq_min=0.75, min_anchor_n=4, concept_min=0.50),
        "ambitious_v11": dict(anchor_min=0.55, seq_min=0.70, min_anchor_n=3, concept_min=0.50),
        "very_strict_v11": dict(anchor_min=0.75, seq_min=0.75, min_anchor_n=4, concept_min=0.75),
    }

    reviews = []
    summary = {}
    for name, params in rules.items():
        r = choose(bank, name, **params)
        p = OUT / f"v11_{name}_review.csv"
        r.to_csv(p, index=False, encoding="utf-8")
        reviews.append(r)
        summary[name] = {
            "rows": int(len(r)),
            "by_subset": r["subset"].value_counts().to_dict() if len(r) else {},
            "by_source": r["candidate_source"].value_counts().to_dict() if len(r) else {},
            "path": str(p),
        }
        print(f"Saved {p} rows={len(r)}", flush=True)
        if len(r):
            print("  by subset:", r["subset"].value_counts().to_dict(), flush=True)
            print("  by source:", r["candidate_source"].value_counts().to_dict(), flush=True)

    union = pd.concat(reviews, ignore_index=True)
    if len(union):
        union = (
            union.sort_values(["query_id", "consensus_score", "seq_ratio"], ascending=[True, False, False])
            .groupby("query_id", group_keys=False)
            .head(1)
            .sort_values(["consensus_score", "seq_ratio"], ascending=[False, False])
            .reset_index(drop=True)
        )

    union_path = OUT / "v11_union_review.csv"
    union.to_csv(union_path, index=False, encoding="utf-8")

    final_summary = {
        "test_weak_rows": int(len(test_q)),
        "candidate_bank_rows": int(len(bank)),
        "rules": summary,
        "union_rows": int(len(union)),
        "union_by_subset": union["subset"].value_counts().to_dict() if len(union) else {},
        "union_by_source": union["candidate_source"].value_counts().to_dict() if len(union) else {},
        "union_path": str(union_path),
        "note": "No submission created. Manually review v11_union_review.csv.",
    }

    with open(OUT / "v11_summary.json", "w", encoding="utf-8") as f:
        json.dump(final_summary, f, ensure_ascii=False, indent=2)

    print("\n=== V11 SUMMARY ===", flush=True)
    print(json.dumps(final_summary, indent=2, ensure_ascii=False), flush=True)

    if len(union):
        print("\n=== V11 UNION PREVIEW TOP 80 ===", flush=True)
        cols = [
            "query_id", "subset", "candidate_source", "candidate_subset",
            "consensus_score", "char4_jaccard", "seq_ratio", "anchor_cont",
            "concept_n", "concept_recall_any", "topic_mismatch",
            "q_concepts", "candidate_concepts_any", "mismatch_reasons",
            "query_input", "candidate_question", "candidate_answer",
        ]
        print(union[cols].head(80).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
