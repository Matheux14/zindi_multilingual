# -*- coding: utf-8 -*-
r"""
14_v18_intent_gate_mining.py

V18 — Intent-gated mining diagnostic.
NO SUBMISSION CREATED.

Why:
- V16/V17 can rank candidates, but many errors are intent shifts:
  definition -> treatment, mental health -> abortion, family communication -> community stigma, etc.
- V18 adds a transparent intent gate before considering a replacement.

What it does:
1) Calibrates the gate on V10 validation candidate bank with real Rouge labels.
2) Compares consensus top1 vs intent-gated consensus top1 on Val.
3) Applies the gate to V17 effective changes and V16 high-confidence candidates.
4) Produces clean review CSVs only.

Inputs expected:
  work/v10_canonical_graph/val_candidate_bank.csv
  work/v17_subset_tabular_reranker/V17_EFFECTIVE_NEW_CHANGES_ONLY_WITH_V9_REVIEW.csv
  work/v16_indomain_reranker/V16_HIGH_CONF_vs_V9_REVIEW.csv      optional
  work/v9_candidate_weak/FINAL_REVIEWED_v9_manual_clean_rouge_only_NO_BOM.csv

Outputs:
  work/v18_intent_gate/
    V18_val_candidate_gate_scored.csv
    V18_val_top1_comparison.csv
    V18_val_gate_summary.csv
    V18_V17_effective_gated_review.csv
    V18_V16_high_conf_gated_review.csv
    V18_combined_gated_review.csv
    V18_summary.json

Run:
  python -u .\scripts\14_v18_intent_gate_mining.py
"""

from pathlib import Path
import argparse
import json
import re
import unicodedata
from collections import defaultdict

import numpy as np
import pandas as pd


WEAK_SUBSETS = {"Aka_Gha", "Amh_Eth", "Eng_Gha"}


def log(*args):
    print(*args, flush=True)


def norm(x):
    if pd.isna(x):
        return ""
    return " ".join(str(x).replace("\n", " ").replace("\r", " ").split()).strip()


def low(x):
    s = norm(x).lower()
    return s


def split_concepts(x):
    s = norm(x)
    if not s or s.lower() == "nan":
        return set()
    parts = re.split(r"[|,;/\s]+", s)
    return {p.strip().lower() for p in parts if p.strip() and p.strip().lower() != "nan"}


CONCEPT_TO_INTENT = {
    "legal_rights": "legal_rights",
    "privacy_confidentiality": "privacy_confidentiality",
    "contraception": "contraception",
    "emergency_contraception": "contraception",
    "sti_general": "sti",
    "sti_testing": "sti_testing",
    "medical_assistance": "healthcare_access",
    "counseling": "mental_health",
    "prenatal_care": "prenatal_pregnancy",
    "post_abortion": "abortion",
    "abortion": "abortion",
    "disability": "disability",
    "lgbtq_inclusion": "lgbtq_inclusion",
    "media_advertising": "media_literacy",
    "body_image": "body_image",
    "economic_empowerment": "economic_empowerment",
    "digital_technology": "digital_technology",
    "conflict_resolution": "relationships",
    "consent": "consent",
}


# English + Twi/Akan + Amharic keyword patterns.
INTENT_PATTERNS = {
    "definition": [
        r"\bwhat (is|are)\b", r"\bwhat does .* mean\b", r"\bdefinition\b", r"\bmeaning\b",
        r"\bdɛn ne\b", r"\bdɛn na\b", r"\bɔ?kyerɛ sɛn\b", r"\bkyerɛ\b",
        r"ምን ማለት", r"ምንድን ነው", r"ማለት ምን",
    ],
    "treatment": [
        r"\btreat", r"\btreatment\b", r"\bcurable\b", r"\bcure\b", r"\bantibiotic",
        r"\bayaresa\b", r"\bsa yare", r"\baduro\b", r"\bsa\b",
        r"መታከም", r"ሕክምና", r"መድሃኒት", r"አንቲባዮቲክ",
    ],
    "access_resources": [
        r"\bresources?\b", r"\bsupport networks?\b", r"\bhotlines?\b", r"\bwebsites?\b", r"\bwhere can\b",
        r"\baccess\b", r"\bavailable\b", r"\bservices?\b", r"\bclinics?\b",
        r"\bnneɛma\b", r"\bmmoa\b", r"\bɛhe\b", r"\bmetumi anya\b", r"\banya\b", r"\bnnwuma\b",
        r"የት", r"ሀብቶች", r"ድጋፍ", r"አገልግሎት", r"ማግኘት",
    ],
    "cost_insurance": [
        r"\bcost\b", r"\baffordable\b", r"\binsurance\b", r"\bfinancial assistance\b", r"\bpay\b", r"\bfee\b",
        r"\bsika\b", r"\bboɔ\b", r"\binsurance\b", r"\btua\b", r"\bsikasɛm mu mmoa\b",
        r"ወጪ", r"ክፍያ", r"ኢንሹራንስ", r"የገንዘብ ድጋፍ",
    ],
    "legal_rights": [
        r"\blegal\b", r"\bright(s)?\b", r"\blaw(s)?\b", r"\bstatutory\b", r"\bconsent age\b",
        r"\bmmara\b", r"\bhokwan\b", r"\basɛde\b",
        r"ህግ", r"መብት", r"ሕጋዊ",
    ],
    "privacy_confidentiality": [
        r"\bprivacy\b", r"\bconfidential", r"\banonymous\b",
        r"\bkokoam\b", r"\bahintasɛm\b",
        r"ግላዊነት", r"ሚስጥራዊ",
    ],
    "contraception": [
        r"\bcontracept", r"\bbirth control\b", r"\bfamily planning\b", r"\bcondom",
        r"\bnyinsɛn.*siw\b", r"\bsiw nyinsɛn\b", r"\bkɔndɔm\b",
        r"መከላከያ", r"ኮንዶም", r"የወሊድ መቆጣጠሪያ",
    ],
    "abortion": [
        r"\babortion\b", r"\bpost-abortion\b", r"\bpregnan.*terminat",
        r"\bnyinsɛn a woyi gu\b", r"\bwo?yi.*nyinsɛn\b",
        r"ፅንስ", r"ማስወረድ", r"ውርጃ",
    ],
    "sti": [
        r"\bsti\b", r"\bstd\b", r"\bsexually transmitted\b", r"\bsyphilis\b", r"\bhiv\b",
        r"\bnna mu yare", r"\bkit?inn?y", r"\bɔyare\b",
        r"ቂጥኝ", r"ኤችአይቪ", r"የአባላዘር",
    ],
    "sti_testing": [
        r"\btesting\b", r"\bscreening\b", r"\btest(ed|s)?\b",
        r"\bnhwehwɛmu\b", r"\bscreenings?\b",
        r"ምርመራ", r"መመርመር",
    ],
    "mental_health": [
        r"\bmental health\b", r"\bcounsel(l)?ing\b", r"\btherapy\b", r"\bdisorders?\b", r"\bdepression\b", r"\banxiety\b",
        r"\badwene mu apomoden\b", r"\bafotu\b",
        r"የአእምሮ", r"ምክር", r"ጭንቀት", r"ድብርት",
    ],
    "disability": [
        r"\bdisabilit", r"\bdisabled\b", r"\bimpairment\b",
        r"\bdɛm\b", r"\bmmubuafo\b",
        r"አካል ጉዳተ", r"የአካል",
    ],
    "body_image": [
        r"\bbody image\b", r"\bself-esteem\b", r"\bbeauty standards?\b", r"\bappearance\b",
        r"\bnipadua mfonini\b", r"\bahoɔfɛ\b", r"\bobu a .* ho\b",
        r"የሰውነት ምስል", r"ውበት",
    ],
    "media_literacy": [
        r"\bmedia\b", r"\badvertis", r"\bmarketing\b", r"\bonline\b", r"\bsocial media\b",
        r"\bnsɛm ho amanneɛbɔ\b", r"\bdawurubɔ\b", r"\baguadi\b",
        r"ሚዲያ", r"ማስታወቂያ", r"ኦንላይን",
    ],
    "economic_empowerment": [
        r"\beconomic\b", r"\bfinancial literacy\b", r"\bmicrofinance\b", r"\bemployment\b", r"\bjob\b", r"\bequal pay\b",
        r"\bsikasɛm\b", r"\badwumayɛ\b", r"\bboseabɔ\b", r"\basase\b",
        r"ኢኮኖሚ", r"ገንዘብ", r"ስራ",
    ],
    "digital_technology": [
        r"\btechnology\b", r"\btelehealth\b", r"\bmobile app", r"\bdigital\b", r"\bonline platform",
        r"\bmfiridwuma\b", r"\bapp\b", r"\bintanɛt\b",
        r"ቴክኖሎጂ", r"ቴሌሄልዝ", r"መተግበሪያ",
    ],
    "sexual_violence": [
        r"\bsexual assault\b", r"\bviolence\b", r"\brape\b", r"\bcoercion\b", r"\babuse\b",
        r"\bbasabasayɛ\b", r"\bnna mu basabasayɛ\b",
        r"ጥቃት", r"መደፈር", r"አስገድዶ",
    ],
    "consent": [
        r"\bconsent\b", r"\brespectful relationship\b", r"\bboundaries\b",
        r"\bpene\b", r"\bɔpene\b", r"\bahye\b",
        r"ፈቃድ", r"ድንበር",
    ],
    "advocacy": [
        r"\badvoca", r"\bactivis", r"\bcampaign\b", r"\bpolicy\b", r"\bget involved\b",
        r"\bakamfo\b", r"\bɔsatu\b", r"\bnhyehyɛe\b",
        r"ጥብቅና", r"ዘመቻ", r"ፖሊሲ",
    ],
    "family_parent": [
        r"\bparents?\b", r"\bfamil(y|ies)\b", r"\bcaregivers?\b", r"\bguardians?\b",
        r"\bawofo\b", r"\bahwɛfo\b", r"\babusuabɔ\b",
        r"ወላጅ", r"ቤተሰብ", r"አሳዳጊ",
    ],
    "school_community": [
        r"\bschool(s)?\b", r"\beducational programs?\b", r"\bcommunity\b", r"\boutreach\b",
        r"\bsukuu\b", r"\bmpɔtam\b", r"\bnkyerɛkyerɛ\b",
        r"ትምህርት", r"ትምህርት ቤት", r"ማህበረሰብ",
    ],
    "healthcare_provider_role": [
        r"\bhealthcare providers?\b", r"\bhealth professionals?\b", r"\bdoctor(s)?\b", r"\bnurse(s)?\b",
        r"\bakwahosan ho adwumayɛfo\b", r"\bɔyaresafo\b",
        r"የጤና ባለሙያ", r"ሐኪም", r"ነርስ",
    ],
    "prenatal_pregnancy": [
        r"\bpregnan", r"\bprenatal\b", r"\bantenatal\b", r"\bgyn(ecological|aecological)\b",
        r"\bnyinsɛn\b", r"\bansa na wɔawo\b",
        r"እርግዝና", r"ቅድመ ወሊድ",
    ],
    "lgbtq_inclusion": [
        r"\blgbtq\b", r"\bsexual orientation\b", r"\bgender identity\b",
        r"ኤልጂቢቲ", r"\blgbtq",
    ],
}


# Strong blocks: if the query contains the first intent and candidate contains the second intent,
# usually block unless there is also an exact high-priority overlap.
BLOCK_PAIRS = {
    ("definition", "treatment"),
    ("treatment", "definition"),
    ("mental_health", "abortion"),
    ("abortion", "mental_health"),
    ("body_image", "legal_rights"),
    ("body_image", "media_literacy"),  # allowed only if body_image also overlaps
    ("family_parent", "school_community"),  # not always block; downgraded later if no other overlap
    ("online_safety", "legal_rights"),
    ("economic_empowerment", "school_community"),
    ("sexual_violence", "economic_empowerment"),
    ("school_community", "family_parent"),
}


COMPATIBLE_GROUPS = [
    {"legal_rights", "privacy_confidentiality", "consent"},
    {"sti", "sti_testing", "healthcare_access"},
    {"contraception", "healthcare_access", "privacy_confidentiality"},
    {"abortion", "post_abortion", "healthcare_access", "privacy_confidentiality"},
    {"disability", "healthcare_access", "digital_technology"},
    {"body_image", "media_literacy", "mental_health"},
    {"economic_empowerment", "cost_insurance"},
    {"family_parent", "school_community", "consent", "relationships"},
    {"digital_technology", "media_literacy", "access_resources"},
    {"healthcare_provider_role", "healthcare_access", "legal_rights", "privacy_confidentiality"},
]


CRITICAL_INTENTS = {
    "definition",
    "treatment",
    "legal_rights",
    "privacy_confidentiality",
    "contraception",
    "abortion",
    "sti",
    "sti_testing",
    "mental_health",
    "disability",
    "body_image",
    "economic_empowerment",
    "sexual_violence",
    "consent",
    "cost_insurance",
}


def detect_intents(text, concepts=None):
    s = low(text)
    intents = set()

    for concept in split_concepts(concepts):
        mapped = CONCEPT_TO_INTENT.get(concept)
        if mapped:
            intents.add(mapped)

    for intent, patterns in INTENT_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, s, flags=re.IGNORECASE | re.UNICODE):
                intents.add(intent)
                break

    # Derived refinements.
    if "online safety" in s:
        intents.add("online_safety")
    if "post-abortion" in s or "post abortion" in s:
        intents.add("post_abortion")
        intents.add("abortion")

    return intents


def intent_compatible(q_intents, c_intents):
    if not q_intents or not c_intents:
        return False
    if q_intents & c_intents:
        return True
    for group in COMPATIBLE_GROUPS:
        if q_intents & group and c_intents & group:
            return True
    return False


def block_reasons(q_intents, c_intents):
    reasons = []
    for a, b in BLOCK_PAIRS:
        if a in q_intents and b in c_intents and not (q_intents & c_intents):
            reasons.append(f"{a}!={b}")
    # Special: query body_image + candidate only media_literacy without body_image is dangerous.
    if "body_image" in q_intents and "body_image" not in c_intents and "media_literacy" in c_intents:
        reasons.append("body_image_missing")
    if "definition" in q_intents and "definition" not in c_intents and "treatment" in c_intents:
        reasons.append("definition_to_treatment")
    if "mental_health" in q_intents and "mental_health" not in c_intents and "abortion" in c_intents:
        reasons.append("mental_health_to_abortion")
    if "online_safety" in q_intents and "online_safety" not in c_intents and "legal_rights" in c_intents:
        reasons.append("online_safety_to_legal")
    return reasons


def gate_pair(row):
    q_text = norm(row.get("query_input", ""))
    c_q = norm(row.get("candidate_question", ""))
    q_concepts = row.get("q_concepts", "")
    c_concepts = row.get("candidate_concepts_any", "")

    q_int = detect_intents(q_text, q_concepts)
    c_int = detect_intents(c_q, c_concepts)

    overlap = q_int & c_int
    critical_overlap = overlap & CRITICAL_INTENTS
    reasons = block_reasons(q_int, c_int)

    seq = float(row.get("seq_ratio", 0) if pd.notna(row.get("seq_ratio", 0)) else 0)
    c4 = float(row.get("char4_jaccard", 0) if pd.notna(row.get("char4_jaccard", 0)) else 0)
    anc = float(row.get("anchor_cont", 0) if pd.notna(row.get("anchor_cont", 0)) else 0)
    concept_recall = float(row.get("concept_recall_any", 1) if pd.notna(row.get("concept_recall_any", 1)) else 1)
    topic_mismatch = int(row.get("topic_mismatch", 0) if pd.notna(row.get("topic_mismatch", 0)) else 0)

    if topic_mismatch == 1:
        tier = "BLOCK_TOPIC_MISMATCH"
        reason = "topic_mismatch=1"
    elif reasons and not critical_overlap:
        tier = "BLOCK_INTENT_MISMATCH"
        reason = ";".join(reasons)
    elif critical_overlap:
        if seq >= 0.58 or c4 >= 0.35 or anc >= 0.45:
            tier = "PASS_STRONG"
        else:
            tier = "PASS_MAYBE"
        reason = "critical_overlap:" + "|".join(sorted(critical_overlap))
    elif intent_compatible(q_int, c_int):
        if concept_recall >= 0.5 and (seq >= 0.62 or c4 >= 0.38 or anc >= 0.55):
            tier = "PASS_COMPATIBLE"
        else:
            tier = "PASS_MAYBE"
        reason = "compatible"
    elif not q_int or not c_int:
        if seq >= 0.78 and c4 >= 0.50:
            tier = "PASS_LEXICAL_HIGH"
            reason = "unknown_intent_but_high_lexical"
        elif seq >= 0.65 and c4 >= 0.40 and anc >= 0.50:
            tier = "PASS_MAYBE"
            reason = "unknown_intent_medium_lexical"
        else:
            tier = "MANUAL_UNKNOWN_INTENT"
            reason = "missing_intent"
    else:
        # no overlap and no compatibility
        if seq >= 0.82 and c4 >= 0.55 and anc >= 0.70:
            tier = "PASS_LEXICAL_HIGH"
            reason = "no_intent_overlap_but_very_high_lexical"
        else:
            tier = "BLOCK_NO_INTENT_OVERLAP"
            reason = "q=" + "|".join(sorted(q_int)) + " cand=" + "|".join(sorted(c_int))

    return pd.Series({
        "v18_gate": tier,
        "v18_reason": reason,
        "v18_q_intents": "|".join(sorted(q_int)),
        "v18_candidate_intents": "|".join(sorted(c_int)),
        "v18_intent_overlap": "|".join(sorted(overlap)),
        "v18_critical_overlap": "|".join(sorted(critical_overlap)),
    })


def add_gate(df):
    if len(df) == 0:
        return df.copy()
    gate = df.apply(gate_pair, axis=1)
    return pd.concat([df.reset_index(drop=True), gate.reset_index(drop=True)], axis=1)


def load_val_bank(root):
    p = root / "work" / "v10_canonical_graph" / "val_candidate_bank.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}")
    df = pd.read_csv(p)
    df = df[df["subset"].astype(str).isin(WEAK_SUBSETS)].copy()
    return df


def eval_top1(df, score_col, allowed_gates=None):
    x = df.copy()
    if allowed_gates is not None:
        y = x[x["v18_gate"].isin(allowed_gates)].copy()
        # fallback to all candidates for queries where gate removed everything
        missing = set(x["query_id"].astype(str)) - set(y["query_id"].astype(str))
        if missing:
            y = pd.concat([y, x[x["query_id"].astype(str).isin(missing)]], ignore_index=True)
        x = y
    top = (
        x.sort_values(["query_id", score_col], ascending=[True, False])
        .groupby("query_id", group_keys=False)
        .head(1)
        .reset_index(drop=True)
    )
    res = {
        "n_queries": int(top["query_id"].nunique()),
        "rouge1": float(top["rouge1"].mean()),
        "rougeL": float(top["rougeL"].mean()),
        "rouge_avg": float(top["rouge_avg"].mean()),
        "macro_subset_avg": float(top.groupby("subset")["rouge_avg"].mean().mean()),
        "by_subset": {},
    }
    for subset, g in top.groupby("subset"):
        res["by_subset"][subset] = {
            "n": int(len(g)),
            "rouge_avg": float(g["rouge_avg"].mean()),
            "rouge1": float(g["rouge1"].mean()),
            "rougeL": float(g["rougeL"].mean()),
        }
    return res, top


def gate_summary_val(df):
    rows = []
    for gate, g in df.groupby("v18_gate"):
        rows.append({
            "v18_gate": gate,
            "rows": int(len(g)),
            "queries": int(g["query_id"].nunique()),
            "rouge_avg_mean": float(g["rouge_avg"].mean()),
            "rouge1_mean": float(g["rouge1"].mean()),
            "rougeL_mean": float(g["rougeL"].mean()),
            "consensus_mean": float(g["consensus_score"].mean()) if "consensus_score" in g.columns else np.nan,
        })
    return pd.DataFrame(rows).sort_values(["rouge_avg_mean", "rows"], ascending=[False, False])


def prepare_candidate_review(df, source_name):
    if len(df) == 0:
        return df.copy()
    out = add_gate(df)
    out["v18_source_file"] = source_name

    # Review decision
    pass_gates = {"PASS_STRONG", "PASS_COMPATIBLE", "PASS_LEXICAL_HIGH"}
    maybe_gates = {"PASS_MAYBE", "MANUAL_UNKNOWN_INTENT"}

    def decision(r):
        if r["v18_gate"] in pass_gates:
            return "V18_PASS_REVIEW"
        if r["v18_gate"] in maybe_gates:
            return "V18_MAYBE_REVIEW"
        return "V18_REJECT_BY_GATE"

    out["v18_review_tier"] = out.apply(decision, axis=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="work/v18_intent_gate")
    args = ap.parse_args()

    root = Path(".")
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    log("=" * 100)
    log("V18 — Intent-gated mining diagnostic — NO SUBMISSION CREATED")
    log("ROOT:", root.resolve())
    log("OUT :", out_dir.resolve())
    log("=" * 100)

    # 1) Validation calibration
    val = load_val_bank(root)
    log("val candidates:", val.shape, val["subset"].value_counts().to_dict())

    val_gated = add_gate(val)
    val_gated_path = out_dir / "V18_val_candidate_gate_scored.csv"
    val_gated.to_csv(val_gated_path, index=False, encoding="utf-8-sig")

    gate_sum = gate_summary_val(val_gated)
    gate_sum_path = out_dir / "V18_val_gate_summary.csv"
    gate_sum.to_csv(gate_sum_path, index=False, encoding="utf-8-sig")

    consensus_res, consensus_top = eval_top1(val_gated, "consensus_score", allowed_gates=None)
    allowed = {"PASS_STRONG", "PASS_COMPATIBLE", "PASS_LEXICAL_HIGH", "PASS_MAYBE"}
    gated_res, gated_top = eval_top1(val_gated, "consensus_score", allowed_gates=allowed)

    cmp = consensus_top[["query_id", "subset", "rouge_avg", "rouge1", "rougeL", "candidate_question", "candidate_answer"]].merge(
        gated_top[["query_id", "rouge_avg", "rouge1", "rougeL", "candidate_question", "candidate_answer", "v18_gate", "v18_reason", "v18_q_intents", "v18_candidate_intents"]],
        on="query_id",
        suffixes=("_consensus", "_gated"),
        how="outer"
    )
    cmp["delta_rouge_avg"] = cmp["rouge_avg_gated"] - cmp["rouge_avg_consensus"]
    cmp_path = out_dir / "V18_val_top1_comparison.csv"
    cmp.to_csv(cmp_path, index=False, encoding="utf-8-sig")

    log("\n=== V18 VAL GATE SUMMARY ===")
    log(gate_sum.to_string(index=False))

    log("\n=== V18 VAL TOP1 METRICS ===")
    log("Consensus:", json.dumps(consensus_res, indent=2, ensure_ascii=False))
    log("Gated    :", json.dumps(gated_res, indent=2, ensure_ascii=False))

    # 2) Apply to V17 effective changes
    reviews = []
    v17_path = root / "work" / "v17_subset_tabular_reranker" / "V17_EFFECTIVE_NEW_CHANGES_ONLY_WITH_V9_REVIEW.csv"
    if v17_path.exists():
        v17 = pd.read_csv(v17_path)
        v17_gated = prepare_candidate_review(v17, "V17_EFFECTIVE_NEW_CHANGES_ONLY_WITH_V9_REVIEW.csv")
        v17_out = out_dir / "V18_V17_effective_gated_review.csv"
        v17_gated.to_csv(v17_out, index=False, encoding="utf-8-sig")
        reviews.append(v17_gated)
        log("\n=== V18 V17 EFFECTIVE GATE COUNTS ===")
        log(v17_gated["v18_review_tier"].value_counts().to_string())
        log("\n=== V18 V17 EFFECTIVE BY SUBSET/TIER ===")
        log(pd.crosstab(v17_gated["subset"], v17_gated["v18_review_tier"]).to_string())
    else:
        log("[warn] missing:", v17_path)

    # 3) Apply to V16 high confidence review if present
    v16_path = root / "work" / "v16_indomain_reranker" / "V16_HIGH_CONF_vs_V9_REVIEW.csv"
    if v16_path.exists():
        v16 = pd.read_csv(v16_path)
        # Keep only rows that are actually new if status exists.
        if "v9_status" in v16.columns:
            v16 = v16[v16["v9_status"].astype(str).eq("NEW_V16")].copy()
        v16_gated = prepare_candidate_review(v16, "V16_HIGH_CONF_vs_V9_REVIEW.csv")
        v16_out = out_dir / "V18_V16_high_conf_gated_review.csv"
        v16_gated.to_csv(v16_out, index=False, encoding="utf-8-sig")
        reviews.append(v16_gated)
        log("\n=== V18 V16 HIGH CONF GATE COUNTS ===")
        log(v16_gated["v18_review_tier"].value_counts().to_string())
        log("\n=== V18 V16 HIGH CONF BY SUBSET/TIER ===")
        log(pd.crosstab(v16_gated["subset"], v16_gated["v18_review_tier"]).to_string())
    else:
        log("[warn] missing:", v16_path)

    # 4) Combined review
    if reviews:
        combined = pd.concat(reviews, ignore_index=True, sort=False)
        # Deduplicate by query/candidate answer, prefer pass > maybe > reject and higher model scores.
        order = {"V18_PASS_REVIEW": 0, "V18_MAYBE_REVIEW": 1, "V18_REJECT_BY_GATE": 2}
        combined["v18_order"] = combined["v18_review_tier"].map(order).fillna(9)
        score_cols = [c for c in ["v17_score", "v16_pred", "consensus_score", "bge_rerank_score"] if c in combined.columns]
        for c in score_cols:
            combined[c] = pd.to_numeric(combined[c], errors="coerce").fillna(-999)
        combined["dedup_key"] = combined["query_id"].astype(str) + "\u241f" + combined["candidate_answer"].astype(str).str[:500]
        sort_cols = ["v18_order"] + score_cols
        ascending = [True] + [False] * len(score_cols)
        combined = combined.sort_values(sort_cols, ascending=ascending).drop_duplicates("dedup_key").reset_index(drop=True)

        keep_cols = [
            "v18_review_tier", "v18_gate", "v18_reason", "v18_q_intents", "v18_candidate_intents",
            "v18_intent_overlap", "v18_critical_overlap", "v18_source_file",
            "v9_status", "query_id", "subset", "candidate_source", "candidate_subset",
            "v17_score", "v16_pred", "consensus_score", "bge_rerank_score",
            "n_views", "char4_jaccard", "seq_ratio", "anchor_cont",
            "concept_n", "concept_recall_any", "topic_mismatch",
            "q_concepts", "candidate_concepts_any", "mismatch_reasons",
            "changes_RLF1", "changes_R1F1", "changes_LLM",
            "query_input", "candidate_question",
            "TargetRLF1", "TargetR1F1", "TargetLLM", "candidate_answer",
        ]
        keep_cols = [c for c in keep_cols if c in combined.columns]
        combined_path = out_dir / "V18_combined_gated_review.csv"
        combined[keep_cols].to_csv(combined_path, index=False, encoding="utf-8-sig")

        log("\n=== V18 COMBINED REVIEW COUNTS ===")
        log(combined["v18_review_tier"].value_counts().to_string())
        log("\n=== V18 COMBINED BY SUBSET/TIER ===")
        log(pd.crosstab(combined["subset"], combined["v18_review_tier"]).to_string())
        log("\n=== V18 COMBINED PASS/MAYBE PREVIEW TOP 120 ===")
        show = combined[combined["v18_review_tier"].isin(["V18_PASS_REVIEW", "V18_MAYBE_REVIEW"])].copy()
        log(show[keep_cols].head(120).to_string(index=False))
    else:
        combined = pd.DataFrame()
        combined_path = None

    summary = {
        "val_candidates": int(len(val_gated)),
        "val_gate_counts": val_gated["v18_gate"].value_counts().to_dict(),
        "val_consensus_top1": consensus_res,
        "val_gated_top1": gated_res,
        "val_top1_delta": {
            "rouge_avg": float(gated_res["rouge_avg"] - consensus_res["rouge_avg"]),
            "macro_subset_avg": float(gated_res["macro_subset_avg"] - consensus_res["macro_subset_avg"]),
        },
        "combined_rows": int(len(combined)),
        "combined_review_counts": combined["v18_review_tier"].value_counts().to_dict() if len(combined) else {},
        "combined_by_subset_pass": combined[combined["v18_review_tier"].eq("V18_PASS_REVIEW")]["subset"].value_counts().to_dict() if len(combined) else {},
        "outputs": {
            "val_gated": str(val_gated_path),
            "val_gate_summary": str(gate_sum_path),
            "val_top1_comparison": str(cmp_path),
            "combined_review": str(combined_path) if combined_path else None,
        },
        "note": "No submission created. Intent gate diagnostic only."
    }
    with open(out_dir / "V18_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    log("\n=== V18 SUMMARY ===")
    log(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
