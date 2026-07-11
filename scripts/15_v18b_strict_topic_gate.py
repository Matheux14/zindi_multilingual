import pandas as pd
from pathlib import Path
import re, json

ROOT = Path(".")
INP = ROOT / "work/v18_intent_gate/V18_combined_gated_review.csv"
OUT_DIR = ROOT / "work/v18_intent_gate"
df = pd.read_csv(INP)

def norm(x):
    if pd.isna(x):
        return ""
    return " ".join(str(x).replace("\n", " ").replace("\r", " ").split()).strip()

PATTERNS = {
    "definition": [r"\bwhat (is|are)\b", r"\bwhat does .* mean\b", r"ምን ማለት", r"ምንድን ነው", r"\bdɛn ne\b"],
    "treatment": [r"\btreat", r"\bcure", r"\bcurable", r"\bantibiotic", r"መታከም", r"መድሃኒት", r"አንቲባዮቲክ", r"\baduro\b", r"\bayaresa\b"],
    "sti": [r"\bsti\b", r"\bstd\b", r"\bsyphilis\b", r"\bhiv\b", r"\bsexually transmitted\b", r"ቂጥኝ", r"የአባላዘር", r"\bnna mu yare"],
    "abortion": [r"\babortion\b", r"\bpost-abortion\b", r"nyinsɛn a woyi gu", r"ማስወረድ", r"ውርጃ"],
    "mental_health": [r"\bmental health\b", r"\btherapy\b", r"\bcounsel", r"\bdisorder", r"\banxiety\b", r"\bdepression\b", r"adwene mu apomoden", r"የአእምሮ"],
    "contraception": [r"\bcontracept", r"\bbirth control\b", r"\bfamily planning\b", r"\bcondom\b", r"siw nyinsɛn", r"nyinsɛn.*siw"],
    "legal_rights": [r"\blegal\b", r"\bright", r"\blaw\b", r"\bstatutory\b", r"\bmmara\b", r"\bhokwan\b"],
    "privacy": [r"\bprivacy\b", r"\bconfidential", r"\banonymous\b", r"\bkokoam\b", r"\bahintasɛm\b"],
    "disability": [r"\bdisabil", r"\bdisabled\b", r"\bdɛm\b", r"\bmmubuafo\b"],
    "body_image": [r"\bbody image\b", r"\bself-esteem\b", r"\bbeauty\b", r"nipadua mfonini", r"ahoɔfɛ"],
    "media": [r"\bmedia\b", r"\badvertis", r"\bmarketing\b", r"nsɛm ho amanneɛbɔ", r"dawurubɔ"],
    "economic": [r"\beconomic\b", r"\bfinancial\b", r"\bemployment\b", r"\bequal pay\b", r"\bsikasɛm\b", r"\badwumayɛ\b"],
    "digital": [r"\btechnology\b", r"\btelehealth\b", r"\bonline\b", r"\bmobile app\b", r"\bdigital\b", r"mfiridwuma", r"intanɛt"],
    "sexual_violence": [r"\bsexual assault\b", r"\bviolence\b", r"\brape\b", r"\babuse\b", r"basabasayɛ"],
    "family": [r"\bparent", r"\bfamil", r"\bcaregiver", r"\bguardian", r"\bawofo\b", r"\bahwɛfo\b"],
    "school_community": [r"\bschool\b", r"\bcommunity\b", r"\boutreach\b", r"\bsukuu\b", r"\bmpɔtam\b"],
    "healthcare": [r"\bhealthcare\b", r"\bprovider", r"\bdoctor\b", r"\bnurse\b", r"akwahosan", r"ɔyaresafo"],
    "pregnancy": [r"\bpregnan", r"\bprenatal\b", r"\bantenatal\b", r"\bgynecological\b", r"\bnyinsɛn\b"],
    "consent": [r"\bconsent\b", r"\bboundar", r"\bpene\b"],
    "advocacy": [r"\badvoca", r"\bcampaign\b", r"\bactivis", r"\bpolicy\b", r"\bakamfo\b", r"\bɔsatu\b"],
    "cost": [r"\bcost\b", r"\bfee\b", r"\binsurance\b", r"\bfinancial assistance\b", r"\bsika\b", r"\bboɔ\b", r"\btua\b"],
    "online_safety": [r"\bonline safety\b", r"\bsafety concerns\b"],
}

GENERIC = {"definition"}
TOPICS = set(PATTERNS) - GENERIC

COMPAT = [
    {"legal_rights", "privacy", "consent"},
    {"sti", "treatment", "healthcare"},
    {"contraception", "healthcare", "privacy"},
    {"abortion", "healthcare", "privacy", "treatment"},
    {"disability", "healthcare", "digital"},
    {"body_image", "media", "mental_health"},
    {"economic", "cost"},
    {"family", "school_community", "consent"},
    {"digital", "media", "online_safety"},
    {"healthcare", "privacy", "legal_rights"},
]

def intents(text):
    s = norm(text).lower()
    found = set()
    for k, pats in PATTERNS.items():
        for p in pats:
            if re.search(p, s, flags=re.I | re.U):
                found.add(k)
                break
    return found

def compatible(a, b):
    if a & b:
        return True
    for g in COMPAT:
        if a & g and b & g:
            return True
    return False

def strict_gate(row):
    q = intents(row.get("query_input", ""))
    cq = intents(row.get("candidate_question", ""))
    ca = intents(row.get("candidate_answer", ""))

    cand = cq | ca
    q_topics = q & TOPICS
    cand_topics = cand & TOPICS

    reasons = []

    # Hard blocks.
    if "definition" in q and "treatment" in ca and "treatment" not in q:
        reasons.append("definition_question_but_treatment_answer")
    if "mental_health" in q_topics and "abortion" in cand_topics and "mental_health" not in cand_topics:
        reasons.append("mental_health_to_abortion")
    if "abortion" in q_topics and "mental_health" in cand_topics and "abortion" not in cand_topics:
        reasons.append("abortion_to_mental_health")
    if "online_safety" in q_topics and "legal_rights" in cand_topics and "online_safety" not in cand_topics:
        reasons.append("online_safety_to_legal")
    if "sexual_violence" in q_topics and "economic" in cand_topics and "sexual_violence" not in cand_topics:
        reasons.append("sexual_violence_to_economic")
    if "body_image" in q_topics and "body_image" not in cand_topics:
        reasons.append("body_image_missing")
    if "family" in q_topics and "school_community" in cand_topics and "family" not in cand_topics:
        reasons.append("family_to_school_community")
    if "school_community" in q_topics and "family" in cand_topics and "school_community" not in cand_topics:
        reasons.append("school_community_to_family")

    if reasons:
        tier = "V18B_REJECT_STRICT"
    elif q_topics and cand_topics and compatible(q_topics, cand_topics):
        tier = "V18B_PASS_STRICT"
    elif q_topics and cand_topics and not compatible(q_topics, cand_topics):
        tier = "V18B_REJECT_TOPIC_MISMATCH"
        reasons.append("topic_mismatch")
    else:
        # If no reliable topic, keep only very lexical-safe lines.
        seq = float(row.get("seq_ratio", 0) if pd.notna(row.get("seq_ratio", 0)) else 0)
        c4 = float(row.get("char4_jaccard", 0) if pd.notna(row.get("char4_jaccard", 0)) else 0)
        anc = float(row.get("anchor_cont", 0) if pd.notna(row.get("anchor_cont", 0)) else 0)
        if seq >= 0.78 and c4 >= 0.50 and anc >= 0.50:
            tier = "V18B_PASS_LEXICAL_ONLY"
        else:
            tier = "V18B_MAYBE_MANUAL"
            reasons.append("weak_or_missing_topic")

    return pd.Series({
        "v18b_tier": tier,
        "v18b_reason": ";".join(reasons),
        "v18b_q_intents": "|".join(sorted(q)),
        "v18b_candidate_question_intents": "|".join(sorted(cq)),
        "v18b_candidate_answer_intents": "|".join(sorted(ca)),
        "v18b_q_topics": "|".join(sorted(q_topics)),
        "v18b_candidate_topics": "|".join(sorted(cand_topics)),
    })

g = df.apply(strict_gate, axis=1)
out = pd.concat([df, g], axis=1)

pass_tiers = {"V18B_PASS_STRICT", "V18B_PASS_LEXICAL_ONLY"}
maybe_tiers = {"V18B_MAYBE_MANUAL"}

out["v18b_review_group"] = out["v18b_tier"].apply(
    lambda x: "PASS" if x in pass_tiers else ("MAYBE" if x in maybe_tiers else "REJECT")
)

out_path = OUT_DIR / "V18B_strict_topic_gated_review.csv"
out.to_csv(out_path, index=False, encoding="utf-8-sig")

print("Saved:", out_path)

print("\n=== V18B STRICT COUNTS ===")
print(out["v18b_tier"].value_counts().to_string())

print("\n=== V18B STRICT BY SUBSET ===")
print(pd.crosstab(out["subset"], out["v18b_tier"]).to_string())

print("\n=== V18B PASS/MAYBE COUNTS ===")
print(out["v18b_review_group"].value_counts().to_string())

print("\n=== V18B PASS/MAYBE BY SUBSET ===")
print(pd.crosstab(out["subset"], out["v18b_review_group"]).to_string())

cols = [
    "v18b_review_group", "v18b_tier", "v18b_reason",
    "v18b_q_topics", "v18b_candidate_topics",
    "v18_review_tier", "v18_gate", "v18_reason",
    "query_id", "subset", "candidate_source", "candidate_subset",
    "v17_score", "v16_pred", "consensus_score",
    "n_views", "char4_jaccard", "seq_ratio", "anchor_cont",
    "query_input", "candidate_question",
    "TargetRLF1", "TargetR1F1", "TargetLLM", "candidate_answer"
]
cols = [c for c in cols if c in out.columns]

show = out[out["v18b_review_group"].isin(["PASS", "MAYBE"])].copy()
print("\n=== V18B PASS/MAYBE REVIEW ===")
print(show[cols].to_string(index=False))

summary = {
    "input": str(INP),
    "output": str(out_path),
    "counts": out["v18b_tier"].value_counts().to_dict(),
    "groups": out["v18b_review_group"].value_counts().to_dict(),
    "pass_by_subset": out[out["v18b_review_group"].eq("PASS")]["subset"].value_counts().to_dict(),
    "maybe_by_subset": out[out["v18b_review_group"].eq("MAYBE")]["subset"].value_counts().to_dict(),
}
with open(OUT_DIR / "V18B_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("\n=== V18B SUMMARY ===")
print(json.dumps(summary, indent=2, ensure_ascii=False))
