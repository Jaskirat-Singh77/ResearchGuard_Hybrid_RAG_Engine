"""
Scientific Trust Scoring & Honest Rewrite Generator
Computes auditable mathematical trust metrics and generates evidence-grounded revisions.
Strictly requires an active Groq connection (No fallbacks).
"""

from typing import List, Dict, Any


def calculate_trust_score(evaluations: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Computes a deterministic, auditable trust score (0 - 100%).
    Formula:
      - Supported claims: full credit (1.0)
      - Inconclusive / unverified claims: zero credit or neutral
      - Contradicted claims: zero credit (0.0)
    """
    if not evaluations:
        return {
            "score": 100,
            "supported": 0,
            "contradicted": 0,
            "inconclusive": 0,
            "total": 0,
            "rating": "No Claims Found"
        }

    supported_count = sum(1 for e in evaluations if e.get("verdict") == "SUPPORTED")
    contradicted_count = sum(1 for e in evaluations if e.get("verdict") == "CONTRADICTED")
    inconclusive_count = sum(1 for e in evaluations if e.get("verdict") == "INCONCLUSIVE")
    total = len(evaluations)

    # Calculate points:
    # Supported = 1.0, Inconclusive = 0.5, Contradicted = 0.0
    # Note: If ALL claims are contradicted, score is 0.
    if contradicted_count == total:
        score = 0
    elif supported_count == total:
        score = 100
    else:
        points = (supported_count * 1.0) + (inconclusive_count * 0.5) + (contradicted_count * 0.0)
        score = int(round((points / total) * 100))
        score = max(0, min(100, score))

    if score >= 80:
        rating = "🟢 Scientifically Defensible"
    elif score >= 50:
        rating = "🟡 Mixed Evidence / Needs Nuance"
    elif score > 0:
        rating = "🔴 Low Trust / Inconclusive Evidence"
    else:
        rating = "🔴 Misleading / Contradicted by Research"

    return {
        "score": score,
        "supported": supported_count,
        "contradicted": contradicted_count,
        "inconclusive": inconclusive_count,
        "total": total,
        "rating": rating
    }


def generate_honest_rewrite(original_text: str, evaluations: List[Dict[str, Any]], client: Any, model: str) -> str:
    """
    Produces a revised version of the text where every sentence is defensible,
    contradictions are corrected, and unproven claims are qualified.
    Strictly requires an active Groq LLM client.
    """
    if not evaluations:
        return original_text

    # If all claims are supported, original is already accurate
    if all(e.get("verdict") == "SUPPORTED" for e in evaluations):
        return original_text + "\n\n*(Verified: All claims are supported by peer-reviewed literature.)*"

    if client is None or not model:
        raise ConnectionError("Groq client or model is unavailable for text rewrite.")

    prompt = f"""You are an expert scientific editor.
The following original text was audited against peer-reviewed literature.

Original text:
\"{original_text}\"

Audit Findings:
"""
    for idx, e in enumerate(evaluations):
        prompt += f"- Claim: \"{e.get('claim')}\" -> Verdict: {e.get('verdict')}. Evidence: {e.get('explanation')}\n"

    prompt += """
Task:
Rewrite the text into a scientifically accurate, defensible paragraph:
1. Correct all contradicted myths with the real scientific consensus.
2. Preserve all supported facts.
3. Properly qualify any unverified claims.
4. Output ONLY the rewritten text, nothing else.
"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a scientific editor producing honest, evidence-backed text."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )
    raw_content = response.choices[0].message.content or ""
    return raw_content.strip() if raw_content else original_text
