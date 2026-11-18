"""
Claim Extractor Module
Decomposes user input (articles, social media posts, paragraphs) into atomic, checkable claims.
Strictly requires an active Groq LLM connection (No fallbacks).
"""

import json
from typing import List, Dict, Any


DECOMPOSE_PROMPT = """You are a scientific fact-checking assistant.
Your job is to break down the following text into distinct, atomic, verifiable factual claims.

Rules:
1. Break compound sentences into standalone claims.
2. Filter out pure opinions or subjective feelings (mark checkable: false).
3. Keep factual, statistical, medical, and causal claims (mark checkable: true).
4. Output a STRICT JSON OBJECT with a "claims" key containing the list.

Input Text:
\"\"\"{text}\"\"\"

Output format:
{{
  "claims": [
    {{
      "id": 1,
      "claim": "Full standalone sentence of the claim",
      "category": "medical | statistical | factual | opinion",
      "checkable": true
    }}
  ]
}}
"""


def extract_claims(text: str, client: Any, model: str) -> List[Dict[str, Any]]:
    """
    Extracts atomic claims using Groq LLM.
    Strictly requires an active Groq client. Raises exception on failure.
    """
    text = text.strip()
    if not text:
        return []

    if client is None or not model:
        raise ConnectionError("Groq client or model is not available. Please verify your API key and network connection.")

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a precise scientific claim extractor. Always output a JSON object with a 'claims' list."},
            {"role": "user", "content": DECOMPOSE_PROMPT.format(text=text)}
        ],
        temperature=0.0,
        response_format={"type": "json_object"}
    )
    
    raw_content = response.choices[0].message.content or ""
    content = raw_content.strip()
    data = json.loads(content)
    
    if isinstance(data, dict):
        if "claims" in data and isinstance(data["claims"], list):
            return data["claims"]
        for val in data.values():
            if isinstance(val, list):
                return val
    elif isinstance(data, list):
        return data
        
    raise ValueError(f"Unexpected response format from Groq: {content}")
