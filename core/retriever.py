"""
Academic Paper Retriever (100% Free & Open-Access)
Searches Europe PMC & PubMed without requiring any API keys or paid subscriptions.
"""

import requests
from typing import List, Dict, Any
import re

EUROPE_PMC_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"


def clean_query(query: str) -> str:
    """Strip special characters and keep salient medical keywords."""
    cleaned = re.sub(r'[^\w\s]', ' ', query)
    words = cleaned.split()
    # Filter common stop words to keep search terms relevant
    stop_words = {
        "a", "an", "the", "and", "or", "in", "on", "at", "to", "for", "with", 
        "that", "this", "is", "are", "was", "were", "causes", "caused", "proven",
        "however", "additionally", "clinical", "trials", "have", "been", "one", "of",
        "can", "such", "as", "by", "from", "it", "its", "they", "their", "do", "does"
    }
    keywords = [w for w in words if w.lower() not in stop_words and len(w) > 2]
    # Keep up to 6 salient keywords
    return " ".join(keywords[:6]) if keywords else query


def generate_search_query_with_llm(claim: str, client: Any = None, model: str = "") -> str:
    """Uses LLM to convert a complex claim into optimal medical search terms."""
    if client and model:
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system", 
                        "content": "You are a biomedical search specialist. Convert the claim into 4-6 essential PubMed search keywords. Output ONLY the keywords separated by spaces, nothing else."
                    },
                    {"role": "user", "content": claim}
                ],
                max_tokens=30,
                temperature=0.0
            )
            raw_content = resp.choices[0].message.content or ""
            llm_query = raw_content.strip()
            # Clean any quotes or formatting
            llm_query = re.sub(r'[^\w\s]', ' ', llm_query).strip()
            if len(llm_query.split()) >= 2:
                return llm_query
        except Exception as e:
            print(f"Query generation fallback: {e}")
            
    return clean_query(claim)


def search_europe_pmc(query: str, max_results: int = 3) -> List[Dict[str, Any]]:
    """
    Search Europe PMC REST API for peer-reviewed medical and scientific papers.
    Returns structured metadata including titles, abstracts, journals, and links.
    """
    try:
        search_terms = clean_query(query)
        params = {
            "query": f"{search_terms} AND (HAS_ABSTRACT:y)",
            "format": "json",
            "resultType": "core",
            "pageSize": max_results
        }
        headers = {"User-Agent": "ResearchGuard-FinalYearProject/1.0"}
        
        response = requests.get(EUROPE_PMC_URL, params=params, headers=headers, timeout=20)
        if response.status_code != 200:
            return []
            
        data = response.json()
        results = data.get("resultList", {}).get("result", [])
        
        papers = []
        for item in results:
            abstract = item.get("abstractText", "")
            abstract = re.sub(r'<[^>]+>', '', abstract).strip()
            
            if not abstract:
                continue
                
            pmid = item.get("pmid", "")
            doi = item.get("doi", "")
            
            if pmid:
                paper_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            elif doi:
                paper_url = f"https://doi.org/{doi}"
            else:
                paper_url = f"https://europepmc.org/article/MED/{item.get('id', '')}"
                
            papers.append({
                "title": item.get("title", "Untitled Research Paper").rstrip("."),
                "authors": item.get("authorString", "Medical Researchers"),
                "journal": item.get("journalInfo", {}).get("journal", {}).get("title", "Peer-reviewed Medical Journal"),
                "year": str(item.get("pubYear", "Recent")),
                "abstract": abstract,
                "url": paper_url,
                "pmid": pmid,
                "doi": doi,
                "source": "Europe PMC / PubMed"
            })
            
        return papers
    except Exception as e:
        print(f"Europe PMC search error: {e}")
        return []


def search_academic_papers(query: str, max_results: int = 15, client: Any = None, model: str = "") -> List[Dict[str, Any]]:
    """
    Primary candidate retrieval entrypoint.
    Fetches a broad pool of peer-reviewed papers for the Hybrid RAG engine to chunk and rank.
    """
    # 1. First try LLM-refined keywords if client is available
    search_terms = generate_search_query_with_llm(query, client, model)
    papers = search_europe_pmc(search_terms, max_results=max_results)
    
    # 2. If 0 results, fallback to clean_query
    if not papers and search_terms != clean_query(query):
        papers = search_europe_pmc(clean_query(query), max_results=max_results)
        
    # 3. If still 0, try broader 2-3 words
    if not papers:
        words = clean_query(query).split()
        if len(words) > 2:
            broader_query = " ".join(words[:3])
            papers = search_europe_pmc(broader_query, max_results=max_results)
            
    return papers
