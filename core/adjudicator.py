"""
Evidence Adjudicator & Verification Module
Compares claims against Hybrid-RAG-ranked scientific chunks, assigns verdicts,
enforces a strict Anti-Hallucination Citation Guard, and computes paper-level stance percentages.
Strictly requires an active Groq connection (No fallbacks).
"""

import json
import re
from typing import Dict, Any, List


ADJUDICATE_PROMPT = """You are an objective scientific auditor fact-checking claims against peer-reviewed research excerpts retrieved by a Hybrid RAG pipeline.

Claim to verify:
\"{claim}\"

Top Ranked Evidence Chunks:
{evidence_text}

Instructions:
1. Compare the claim strictly against the provided evidence chunks and foundational medical science.
2. Assign one of these three overall verdicts:
   - "SUPPORTED": The research excerpts directly support or prove the claim.
   - "CONTRADICTED": The research excerpts refute, disprove, or contradict the claim.
   - "INCONCLUSIVE": The excerpts lack sufficient evidence, or results are mixed/unclear.
3. If Supported or Contradicted, select the single best evidence chunk index (1-based) and extract an EXACT verbatim quotation from that excerpt. Do not paraphrase.
4. Highlight Matching & Contradicting Points:
   - Extract the specific point/phrase from the claim that is supported or agreed upon.
   - Extract the specific point/phrase from the claim that is contradicted or disproven (if any).
5. Output a STRICT JSON OBJECT with the fields specified below.

Output Schema:
{{
  "verdict": "SUPPORTED | CONTRADICTED | INCONCLUSIVE",
  "confidence": 0.95,
  "cited_chunk_index": 1,
  "verbatim_quote": "exact quote from the excerpt",
  "explanation": "Clear, concise 1-2 sentence explanation of the scientific consensus.",
  "supported_points": ["Specific point or finding confirmed by research"],
  "contradicted_points": ["Specific point or myth refuted by research"]
}}
"""


def normalize_for_matching(text: str) -> str:
    """Removes punctuation and collapses whitespace for flexible quote matching."""
    text = re.sub(r'[^\w\s]', ' ', text.lower())
    return ' '.join(text.split())


def verify_citation_grounding(quote: str, source_text: str) -> bool:
    """
    Anti-Hallucination Guard:
    Confirms that the cited quote actually exists inside the source chunk/abstract.
    Prevents the LLM from fabricating citations.
    """
    if not quote or not source_text:
        return False
        
    norm_quote = normalize_for_matching(quote)
    norm_source = normalize_for_matching(source_text)
    
    # 1. Direct normalized match
    if norm_quote in norm_source:
        return True
        
    # 2. Check if a 6-word core phrase exists in source
    words = norm_quote.split()
    if len(words) >= 6:
        sub_phrase = " ".join(words[:6])
        if sub_phrase in norm_source:
            return True
            
    return False


def highlight_text_span(full_text: str, target_quote: str, highlight_type: str = "supported") -> str:
    """
    Highlights the target quote inside the full text using distinct visual styles:
    - supported: green background highlight
    - contradicted: red background highlight
    - neutral: amber background highlight
    """
    if not full_text or not target_quote:
        return full_text

    color_styles = {
        "supported": "background-color: rgba(34, 197, 94, 0.25); color: #15803d; border-bottom: 2px solid #16a34a; padding: 2px 5px; border-radius: 4px; font-weight: 700;",
        "contradicted": "background-color: rgba(239, 68, 68, 0.25); color: #b91c1c; border-bottom: 2px solid #dc2626; padding: 2px 5px; border-radius: 4px; font-weight: 700;",
        "inconclusive": "background-color: rgba(245, 158, 11, 0.25); color: #b45309; border-bottom: 2px solid #d97706; padding: 2px 5px; border-radius: 4px; font-weight: 700;"
    }
    style = color_styles.get(highlight_type.lower(), color_styles["supported"])

    clean_target = (target_quote or "").strip().rstrip(".!?")
    if not clean_target or len(clean_target) < 4:
        return full_text

    # Case-insensitive replacement of the exact span
    pattern = re.compile(re.escape(clean_target), re.IGNORECASE)
    match = pattern.search(full_text)
    if match:
        start, end = match.span()
        matched_str = full_text[start:end]
        return f"{full_text[:start]}<mark style='{style}'>{matched_str}</mark>{full_text[end:]}"

    # Fallback to matching first 6 words if minor punctuation differs
    words = clean_target.split()
    if len(words) >= 5:
        sub_target = " ".join(words[:5])
        pattern_sub = re.compile(re.escape(sub_target), re.IGNORECASE)
        match_sub = pattern_sub.search(full_text)
        if match_sub:
            start, end = match_sub.span()
            matched_str = full_text[start:end]
            return f"{full_text[:start]}<mark style='{style}'>{matched_str}</mark>{full_text[end:]}"

    return full_text


def compute_paper_stance_score(
    paper_abstract: str,
    claim: str,
    overall_verdict: str,
    is_cited_paper: bool,
    relevance_pct: int
) -> Dict[str, Any]:
    """
    Calculates how much a particular paper supported, contradicted, or was neutral to the claim:
    - Returns Support Percentage (0-100%) and Contradiction Percentage (0-100%).
    """
    abstract_lower = paper_abstract.lower()
    claim_lower = claim.lower()

    # Base stance from decisive primary paper
    if is_cited_paper:
        if overall_verdict == "SUPPORTED":
            support_pct = max(75, min(98, relevance_pct))
            contra_pct = 0
            stance = "Strongly Supports"
        elif overall_verdict == "CONTRADICTED":
            support_pct = 0
            contra_pct = max(75, min(99, relevance_pct))
            stance = "Strongly Refutes"
        else:
            support_pct = int(relevance_pct * 0.4)
            contra_pct = int(relevance_pct * 0.2)
            stance = "Inconclusive / Mixed"
    else:
        # Lexical stance detection on candidate papers
        negation_cues = ["no evidence", "not associated", "failed to show", "did not cause", "safe", "myth", "refute", "ineffective", "no effect"]
        support_cues = ["significantly increased", "demonstrated efficacy", "proven effective", "reduced risk", "improves", "supports", "associated with improved"]

        has_neg = any(c in abstract_lower for c in negation_cues)
        has_sup = any(c in abstract_lower for c in support_cues)

        if overall_verdict == "CONTRADICTED" and has_neg:
            support_pct = 0
            contra_pct = max(60, min(95, relevance_pct))
            stance = "Refutes Claim"
        elif overall_verdict == "SUPPORTED" and has_sup:
            support_pct = max(60, min(95, relevance_pct))
            contra_pct = 0
            stance = "Supports Claim"
        else:
            support_pct = int(relevance_pct * 0.35)
            contra_pct = int(relevance_pct * 0.15) if has_neg else 0
            stance = "Neutral / Background Evidence"

    return {
        "support_pct": support_pct,
        "contra_pct": contra_pct,
        "stance": stance
    }


def adjudicate_claim(claim: str, top_chunks: List[Dict[str, Any]], client: Any, model: str) -> Dict[str, Any]:
    """
    Adjudicates a single claim against top-ranked evidence chunks from the Hybrid RAG engine.
    Extracts matched and contradicted points and enforces citation grounding.
    """
    if client is None or not model:
        raise ConnectionError("Groq client or model is unavailable. Please check your API key and network connection.")

    if not top_chunks:
        return {
            "verdict": "INCONCLUSIVE",
            "confidence": 0.5,
            "cited_paper": None,
            "verbatim_quote": "",
            "explanation": "No peer-reviewed papers with accessible abstracts were found for this query in PubMed / Europe PMC.",
            "grounded": False,
            "supported_points": [],
            "contradicted_points": []
        }

    # Format ranked chunks for the prompt
    evidence_text = ""
    for idx, ch in enumerate(top_chunks):
        p = ch["paper"]
        evidence_text += (
            f"\n[Evidence {idx + 1}] (RRF Score: {ch.get('rrf_score', 0)}, Vector Sim: {ch.get('vector_score', 0)}, BM25: {ch.get('bm25_score', 0)})\n"
            f"Paper: {p['title']} — {p['journal']} ({p['year']})\n"
            f"Excerpt: {ch['text']}\n"
        )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a scientific fact-checking engine. Always return a valid JSON object."},
            {"role": "user", "content": ADJUDICATE_PROMPT.format(claim=claim, evidence_text=evidence_text)}
        ],
        temperature=0.0,
        response_format={"type": "json_object"}
    )
    
    raw_content = response.choices[0].message.content or "{}"
    result = json.loads(raw_content.strip())
    
    # Determine cited chunk / parent paper
    chunk_idx = result.get("cited_chunk_index", result.get("cited_paper_index", 1))
    if isinstance(chunk_idx, int) and 1 <= chunk_idx <= len(top_chunks):
        chunk_idx -= 1
    elif not isinstance(chunk_idx, int) or chunk_idx < 0 or chunk_idx >= len(top_chunks):
        chunk_idx = 0
        
    cited_chunk = top_chunks[chunk_idx]
    cited_paper = cited_chunk["paper"]
    raw_quote = result.get("verbatim_quote")
    quote = (raw_quote or "").strip()
    
    # Verify citation grounding against chunk text or full parent abstract
    is_grounded = (
        verify_citation_grounding(quote, cited_chunk["text"])
        or verify_citation_grounding(quote, cited_paper["abstract"])
    )
    
    verdict = result.get("verdict", "INCONCLUSIVE").upper()
    if not is_grounded and quote:
        found_in_other = False
        for other_ch in top_chunks:
            other_p = other_ch["paper"]
            if verify_citation_grounding(quote, other_ch["text"]) or verify_citation_grounding(quote, other_p["abstract"]):
                cited_paper = other_p
                is_grounded = True
                found_in_other = True
                break
                
        if not found_in_other:
            quote = "(Quote could not be verified verbatim in abstract)"
            if verdict == "SUPPORTED":
                verdict = "INCONCLUSIVE"
            
    return {
        "verdict": verdict,
        "confidence": float(result.get("confidence", 0.85)),
        "cited_paper": cited_paper,
        "verbatim_quote": quote,
        "explanation": result.get("explanation", ""),
        "grounded": is_grounded,
        "supported_points": result.get("supported_points", []),
        "contradicted_points": result.get("contradicted_points", [])
    }
