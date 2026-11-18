"""
Hybrid RAG Engine (Built In-House)
Implements the core Retrieval-Augmented Generation pipeline:
  1. Sentence-Aware Overlapping Chunking
  2. Sparse Retrieval via BM25 (Keyword matching)
  3. Dense Vector Retrieval via Local Neural Embeddings + Cosine Similarity
  4. Reciprocal Rank Fusion (RRF) to combine both rankings
  5. Article-Level Matching & Relevance Normalization
"""

import re
from typing import List, Dict, Any, Tuple
import numpy as np
from rank_bm25 import BM25Okapi
from fastembed import TextEmbedding

# Lazy-loaded singleton for the local embedding model (~33MB, runs on CPU via ONNX)
_EMBED_MODEL = None


def get_embedding_model() -> TextEmbedding:
    """Loads the local BAAI/bge-small-en-v1.5 embedding model once and caches it."""
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        _EMBED_MODEL = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    return _EMBED_MODEL


def tokenize(text: str) -> List[str]:
    """Simple alphanumeric tokenizer for BM25."""
    return re.findall(r"\w+", text.lower())


def chunk_papers(papers: List[Dict[str, Any]], max_chars: int = 450) -> List[Dict[str, Any]]:
    """
    Step 1: Text Chunking
    Splits each paper's abstract into granular, sentence-boundary chunks
    with 1-sentence overlap so evidence is never cut mid-thought.
    """
    chunks = []
    for p_idx, paper in enumerate(papers):
        abstract = paper.get("abstract", "").strip()
        if not abstract:
            continue

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", abstract) if s.strip()]
        if not sentences:
            continue

        current_sents: List[str] = []
        current_len = 0

        for sent in sentences:
            if current_len + len(sent) > max_chars and current_sents:
                chunks.append({
                    "chunk_id": len(chunks),
                    "text": " ".join(current_sents),
                    "paper_index": p_idx,
                    "paper": paper,
                })
                current_sents = [current_sents[-1], sent]
                current_len = len(current_sents[0]) + len(sent)
            else:
                current_sents.append(sent)
                current_len += len(sent) + 1

        if current_sents:
            chunks.append({
                "chunk_id": len(chunks),
                "text": " ".join(current_sents),
                "paper_index": p_idx,
                "paper": paper,
            })

    return chunks


def compute_bm25_scores(query: str, chunks: List[Dict[str, Any]]) -> np.ndarray:
    """Step 2a: Sparse Retrieval (BM25) - scores exact medical terms."""
    tokenized_corpus = [tokenize(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    tokenized_query = tokenize(query)
    return np.array(bm25.get_scores(tokenized_query), dtype=float)


def compute_vector_scores(query: str, chunks: List[Dict[str, Any]]) -> np.ndarray:
    """Step 2b: Dense Vector Retrieval (Semantic Embeddings + Cosine Similarity)."""
    model = get_embedding_model()
    texts = [c["text"] for c in chunks]

    query_vec = next(model.embed([query]))
    chunk_vecs = np.array(list(model.embed(texts)))
    similarities = np.dot(chunk_vecs, query_vec)
    return similarities


def aggregate_article_scores(
    papers: List[Dict[str, Any]],
    scored_chunks: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Computes article-level relevance scores by aggregating the best chunk match
    for each paper. Converts raw similarity into an intuitive Match Percentage (0-100%).
    """
    article_map = {}
    for p_idx, paper in enumerate(papers):
        article_map[p_idx] = {
            "paper_index": p_idx,
            "title": paper["title"],
            "journal": paper["journal"],
            "year": paper["year"],
            "authors": paper["authors"],
            "url": paper["url"],
            "abstract": paper["abstract"],
            "max_vector_sim": 0.0,
            "max_bm25": 0.0,
            "max_rrf": 0.0,
            "best_chunk_text": "",
            "match_pct": 0,
        }

    for ch in scored_chunks:
        p_idx = ch["paper_index"]
        if p_idx in article_map:
            if ch["vector_score"] > article_map[p_idx]["max_vector_sim"]:
                article_map[p_idx]["max_vector_sim"] = ch["vector_score"]
                article_map[p_idx]["best_chunk_text"] = ch["text"]
            if ch["bm25_score"] > article_map[p_idx]["max_bm25"]:
                article_map[p_idx]["max_bm25"] = ch["bm25_score"]
            if ch["rrf_score"] > article_map[p_idx]["max_rrf"]:
                article_map[p_idx]["max_rrf"] = ch["rrf_score"]

    # Calculate calibrated Match Percentage (Vector Cosine Similarity mapped to 0-100%)
    # In bge-small-en-v1.5, scores range from ~0.2 (irrelevant) to ~0.85+ (near identical)
    for art in article_map.values():
        raw_sim = art["max_vector_sim"]
        # Normalize into clean 0-100% scale
        norm_pct = int(np.clip((raw_sim - 0.20) / (0.85 - 0.20) * 100, 5, 99))
        art["match_pct"] = norm_pct

    # Sort articles descending by match percentage
    ranked_articles = sorted(article_map.values(), key=lambda x: x["max_vector_sim"], reverse=True)
    return ranked_articles


def hybrid_retrieve(
    claim: str,
    papers: List[Dict[str, Any]],
    top_k: int = 4,
    rrf_k: int = 60,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    """
    Step 3: Hybrid Ranking via Reciprocal Rank Fusion (RRF)
    Fuses BM25 (sparse) and Vector Cosine Similarity (dense) rankings:
        RRF(d) = 1 / (60 + rank_bm25(d)) + 1 / (60 + rank_vector(d))
    Returns:
        (top_chunks, rag_stats, ranked_articles)
    """
    if not papers:
        return [], {"papers_fetched": 0, "total_chunks": 0, "top_k": 0}, []

    chunks = chunk_papers(papers)
    if not chunks:
        return [], {"papers_fetched": len(papers), "total_chunks": 0, "top_k": 0}, []

    bm25_scores = compute_bm25_scores(claim, chunks)
    vector_scores = compute_vector_scores(claim, chunks)

    # Convert raw scores into 1-based ranks (highest score = rank 1)
    bm25_order = np.argsort(-bm25_scores)
    vector_order = np.argsort(-vector_scores)

    bm25_ranks = np.empty(len(chunks), dtype=int)
    vector_ranks = np.empty(len(chunks), dtype=int)
    for rank_pos, idx in enumerate(bm25_order, start=1):
        bm25_ranks[idx] = rank_pos
    for rank_pos, idx in enumerate(vector_order, start=1):
        vector_ranks[idx] = rank_pos

    # Compute Reciprocal Rank Fusion (RRF) score for each chunk
    scored_chunks = []
    for i, chunk in enumerate(chunks):
        rrf_score = (1.0 / (rrf_k + bm25_ranks[i])) + (1.0 / (rrf_k + vector_ranks[i]))
        scored_chunks.append({
            **chunk,
            "bm25_score": round(float(bm25_scores[i]), 3),
            "vector_score": round(float(vector_scores[i]), 3),
            "rrf_score": round(float(rrf_score), 4),
            "bm25_rank": int(bm25_ranks[i]),
            "vector_rank": int(vector_ranks[i]),
        })

    # Sort descending by fused RRF score
    scored_chunks.sort(key=lambda x: x["rrf_score"], reverse=True)
    top_chunks = scored_chunks[:top_k]

    # Article-level aggregation and ranking for UI presentation
    ranked_articles = aggregate_article_scores(papers, scored_chunks)

    rag_stats = {
        "papers_fetched": len(papers),
        "total_chunks": len(chunks),
        "top_k": len(top_chunks),
        "top_vector_sim": top_chunks[0]["vector_score"] if top_chunks else 0.0,
        "top_bm25_score": top_chunks[0]["bm25_score"] if top_chunks else 0.0,
        "top_rrf_score": top_chunks[0]["rrf_score"] if top_chunks else 0.0,
        "most_relevant_article": ranked_articles[0]["title"] if ranked_articles else "N/A",
        "highest_match_pct": ranked_articles[0]["match_pct"] if ranked_articles else 0,
    }
    return top_chunks, rag_stats, ranked_articles
