"""
Evidence Adjudicator & Verification Module
Compares claims against Hybrid-RAG-ranked scientific chunks, assigns verdicts,
and enforces a strict Anti-Hallucination Citation Guard.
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
2. Assign one of these three verdicts:
   - "SUPPORTED": The research excerpts directly support or prove the claim.
   - "CONTRADICTED": The research excerpts refute, disprove, or contradict the claim.
   - "INCONCLUSIVE": The excerpts lack sufficient evidence, or results are mixed/unclear.
3. If Supported or Contradicted, select the single best evidence chunk index (1-based) and extract an EXACT verbatim quotation from that excerpt. Do not paraphrase.
4. Output a STRICT JSON OBJECT with the fields specified below.

Output Schema:
{{
  "verdict": "SUPPORTED | CONTRADICTED | INCONCLUSIVE",
  "confidence": 0.95,
  "cited_chunk_index": 1,
  "verbatim_quote": "exact quote from the excerpt",
  "explanation": "Clear, concise 1-2 sentence explanation of the scientific consensus."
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


def adjudicate_claim(claim: str, top_chunks: List[Dict[str, Any]], client: Any, model: str) -> Dict[str, Any]:
    """
    Adjudicates a single claim against top-ranked evidence chunks from the Hybrid RAG engine.
    Strictly requires active Groq connection. Raises error on failure.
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
            "grounded": False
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
    
    result = json.loads(response.choices[0].message.content.strip())
    
    # Determine cited chunk / parent paper (handle 1-based or 0-based index)
    chunk_idx = result.get("cited_chunk_index", result.get("cited_paper_index", 1))
    if isinstance(chunk_idx, int) and 1 <= chunk_idx <= len(top_chunks):
        chunk_idx -= 1
    elif not isinstance(chunk_idx, int) or chunk_idx < 0 or chunk_idx >= len(top_chunks):
        chunk_idx = 0
        
    cited_chunk = top_chunks[chunk_idx]
    cited_paper = cited_chunk["paper"]
    quote = result.get("verbatim_quote", "").strip()
    
    # Verify citation grounding against chunk text or full parent abstract
    is_grounded = (
        verify_citation_grounding(quote, cited_chunk["text"])
        or verify_citation_grounding(quote, cited_paper["abstract"])
    )
    
    verdict = result.get("verdict", "INCONCLUSIVE").upper()
    if not is_grounded and quote:
        # Check if the quote exists in any other retrieved chunk/paper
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
        "grounded": is_grounded
    }
