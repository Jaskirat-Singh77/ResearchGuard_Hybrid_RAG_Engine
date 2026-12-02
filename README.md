# 🔬 ResearchGuard — Hybrid RAG Medical & Scientific Claim Auditor

> **Final Year Project**: An autonomous, evidence-grounded fact-checking pipeline that decomposes health and science claims, retrieves live peer-reviewed literature from **Europe PMC / PubMed**, re-ranks evidence using an **in-house Hybrid RAG engine (BM25 + BGE Vector Embeddings + RRF)**, enforces a **deterministic Anti-Hallucination Citation Guard**, and presents interactive stance analytics via **Streamlit** and **Altair**.

---

## 🎯 Problem & Motivation

Online articles, wellness blogs, and social media posts frequently spread exaggerated or scientifically false health claims. Meanwhile, asking standard LLMs directly often leads to **hallucinated citations**, outdated memory, or overly agreeable responses without verifiable clinical proof.

**ResearchGuard** bridges the gap between raw consumer claims and peer-reviewed biomedical science—ensuring every verdict is backed by real-time published abstracts, verbatim verified quotes, and direct PubMed / DOI links.

---

## ✨ Core Features

- **Atomic Claim Decomposition (`core/extractor.py`)**
  Breaks multi-sentence articles or social posts into individual, testable factual assertions using Groq JSON-mode inference while filtering out pure subjective opinions.
- **Live Biomedical Literature Retrieval (`core/retriever.py`)**
  Translates informal claims into optimal PubMed search keywords via LLM and dynamically queries the **Europe PMC REST API** (indexing 44M+ PubMed / PMC records, no paper-API key required) for up to **15 peer-reviewed studies** per claim.
- **In-House Hybrid RAG Engine (`core/rag_engine.py`)**
  Built completely in Python without external black-box vector databases:
  - **Sentence-Aware Overlapping Chunking:** Splits abstracts into `450`-character chunks along sentence boundaries with a **1-sentence sliding overlap** so clinical findings are never cut mid-thought.
  - **Sparse + Dense Retrieval:** Combines **BM25 (`rank-bm25`)** exact medical keyword scoring with **384-D local neural embeddings (`BAAI/bge-small-en-v1.5` via `fastembed`)** and cosine similarity.
  - **Reciprocal Rank Fusion (RRF):** Merges lexical and semantic rankings (`k = 60`) to narrow **15 candidate papers** down to the **top-4 high-signal chunks**, improving precision while cutting LLM prompt context.
- **Deterministic Anti-Hallucination Citation Guard (`core/adjudicator.py`)**
  Adjudicates claims at `temperature = 0.0` into `SUPPORTED`, `CONTRADICTED`, or `INCONCLUSIVE`, then programmatically verifies that every cited `verbatim_quote` physically exists inside the retrieved abstract (normalized exact substring + 6-word core phrase match across top chunks). Ungrounded quotes are suppressed and unsupported verdicts are auto-downgraded to `INCONCLUSIVE`.
- **Interactive Evidence & Stance Analytics (`app.py`)**
  - **Inline Evidence Highlighter:** Highlights the exact supporting (green) or contradicting (red) sentence directly inside the full paper abstract.
  - **Top-5 Literature Stance Chart (Altair):** Interactive dual-bar visualization showing paper-by-paper **Support %**, **Contradiction %**, and **Relevance %**, plus an expandable drawer inspecting all 15 candidate articles with direct PubMed/DOI links.
- **Auditable Trust Score & Honest Rewrite (`core/scorer.py`)**
  Computes a transparent `0–100%` Scientific Trust Index and automatically generates an **Honest Rewrite** that preserves verified facts, qualifies uncertainty, and corrects disproven myths.

---

## 🏗️ System Architecture & Two-Stage Funnel

```
 [ User Input: Article / Health Claim ]
                  │
                  ▼
 ┌────────────────────────────────────────────────────────┐
 │ 1. Claim Extraction (core/extractor.py)                │
 │    Groq JSON-mode decomposes text into atomic claims   │
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │ 2. Broad Candidate Retrieval (core/retriever.py)       │
 │    LLM medical query -> Europe PMC REST API (15 papers)│
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │ 3. In-House Hybrid RAG (core/rag_engine.py)            │
 │    450-char overlapping chunks -> BM25 + BGE Vectors   │
 │    -> Reciprocal Rank Fusion (RRF) -> Top-4 Chunks     │
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │ 4. Adjudication & Citation Guard (core/adjudicator.py) │
 │    Verdict + Verified Quote + Inline Span Highlighting │
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │ 5. Deterministic Scoring & Rewrite (core/scorer.py)    │
 │    Weighted Trust Index (0-100%) + Honest Rewrite      │
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 [ Streamlit & Altair Interactive Audit Dashboard (app.py) ]
```

### Why 15 Candidate Papers → Top-4 Chunks → 1 Decisive Proof?
1. **Stage 1 (15 Papers — High Recall):** Broad API search casts a wide net so key clinical studies aren't missed.
2. **Stage 2 (Top-4 Chunks / Top-5 Chart — High Precision):** Hybrid RAG filters out noisy/tangential abstracts locally on CPU, passing only the top-4 fused passages to the LLM to minimize token cost and "lost-in-the-middle" errors.
3. **Stage 3 (1 Decisive Paper):** Surfaces the strongest verified study with highlighted proof and direct DOI/PubMed links.

---

## 📐 Key Algorithms & Formulas

### 1. Reciprocal Rank Fusion (RRF)
For each chunk $d$, sparse rank $r_{\text{BM25}}(d)$ and dense vector rank $r_{\text{vector}}(d)$ are fused via:

$$\text{RRF}(d) = \frac{1}{60 + r_{\text{BM25}}(d)} + \frac{1}{60 + r_{\text{vector}}(d)}$$

### 2. Scientific Trust Score
Computed deterministically in Python across all audited claims:

$$\text{Trust Score} = \left(\frac{N_{\text{supported}} \times 1.0 + N_{\text{inconclusive}} \times 0.5 + N_{\text{contradicted}} \times 0.0}{N_{\text{total}}}\right) \times 100$$

| Score Range | Classification |
| :--- | :--- |
| **80 – 100%** | 🟢 Scientifically Defensible |
| **50 – 79%** | 🟡 Mixed Evidence / Needs Nuance |
| **1 – 49%** | 🔴 Low Trust / Inconclusive Evidence |
| **0%** | 🔴 Misleading / Contradicted by Research |

---

## 🛠️ Tech Stack

| Component | Technology |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **LLM Inference** | Groq API (auto-selects active account models such as `openai/gpt-oss-120b`, `llama-3.3-70b-versatile`) |
| **Sparse Retrieval** | `rank-bm25` (`BM25Okapi`) |
| **Dense Embeddings** | `fastembed` (`BAAI/bge-small-en-v1.5`, 384-D ONNX CPU runtime) |
| **Biomedical Database** | Europe PMC / PubMed Public REST API |
| **Frontend & Charts** | Streamlit, Altair (Vega-Lite), Pandas, NumPy |

---

## 📁 Project Structure

```text
final_year_project/
├── app.py                  # Streamlit dashboard, Altair charts, Groq model detection
├── requirements.txt        # Python dependencies
├── run_app.bat             # One-click Windows launcher
├── .env.example            # Template for GROQ_API_KEY
├── core/
│   ├── extractor.py        # Atomic claim decomposition via Groq JSON mode
│   ├── retriever.py        # LLM PubMed keyword generation + Europe PMC REST search
│   ├── rag_engine.py       # Overlapping chunking, BM25, BGE embeddings, RRF ranking
│   ├── adjudicator.py      # Verdict assignment, Anti-Hallucination Guard, highlights
│   └── scorer.py           # Deterministic trust index + Honest Rewrite generator
└── data/
    └── sample_claims.py    # 4 preset demo scenarios (mixed, myth, supported, nuanced)
```

---

## 🚀 Getting Started

### 1. Prerequisites
- **Python 3.10+**
- A free **Groq API Key** from [console.groq.com](https://console.groq.com/) *(no API key is needed for Europe PMC or local BGE embeddings)*

### 2. Installation
```bash
git clone https://github.com/Jaskirat-Singh77/final_year_project.git
cd final_year_project
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file in the project root (based on `.env.example`):
```env
GROQ_API_KEY=gsk_your_actual_groq_api_key_here
```

### 4. Run the App
```bash
streamlit run app.py
```
Or on Windows, double-click `run_app.bat`. Open your browser at **`http://localhost:8501`**.

---

## 🧪 Built-In Demo Scenarios

Select any of the 4 one-click presets in the sidebar to test the pipeline immediately:
1. **Creatine & Kidney Health** — Separates proven athletic benefits from common gym misinformation.
2. **Lemon Water Cancer Cure** — Refutes viral social media health myths against oncology literature.
3. **Aerobic Exercise & Heart Health** — Confirms well-established cardiovascular consensus.
4. **Intermittent Fasting & Diabetes** — Distinguishes exaggerated cure claims from modest metabolic benefits.
