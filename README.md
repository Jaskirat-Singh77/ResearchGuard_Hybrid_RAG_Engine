# ResearchGuard: Autonomous Academic & Medical Claim Auditor

> **Final Year Project**: An evidence-grounded claim auditing pipeline that cross-checks health and science claims against live peer-reviewed literature from **Europe PMC / PubMed** using **Groq (LLaMA 3.3)** and an interactive **Streamlit** dashboard.

---

## 🎯 What Problem Does This Solve?

The internet is flooded with misleading health advice, social media myths, and distorted scientific claims. 
Standard LLMs often hallucinate or answer from memory without verifiable proof.

**ResearchGuard** acts as an autonomous scientific fact-checker:
1. It decomposes complex articles into **atomic claims**.
2. It queries open-access medical repositories (**Europe PMC & PubMed**) over free REST APIs to find the actual peer-reviewed studies.
3. It evaluates the claims against the papers, assigning verdicts: `SUPPORTED`, `CONTRADICTED`, or `INCONCLUSIVE`.
4. It enforces an **Anti-Hallucination Citation Guard**: quotes must exist verbatim in the source paper abstract.
5. It computes a mathematical **Trust Score (0-100%)** and writes an **Honest, Defensible Rewrite**.

---

## 🏗️ System Architecture

```
[ User Input (Article / Post) ]
             │
             ▼
[ 1. Claim Extractor ]  ────────▶  Decomposes input into atomic claims
             │
             ▼
[ 2. Free Academic Search ] ────▶  Europe PMC / PubMed REST API (Free, no key needed)
             │
             ▼
[ 3. Evidence Adjudicator ] ────▶  Groq LLaMA 3.3 evaluates claim vs abstract
             │
             ▼
[ 4. Anti-Hallucination Guard ]─▶  Programmatic check: does the quote exist verbatim in abstract?
             │
             ▼
[ 5. Trust Scoring & Rewrite ] ─▶  Deterministic mathematical scoring + Honest Rewrite
             │
             ▼
[ 6. Streamlit Dashboard ] ─────▶  Color-coded badges, metrics & PubMed links
```

---

## 🚀 Quickstart Guide

### 1. Requirements
- Python 3.10+
- A free Groq API key from [console.groq.com](https://console.groq.com/) *(optional but recommended for LLM mode)*

### 2. Installation
```bash
# Clone or navigate to the directory
cd final_year_project

# Install dependencies
pip install -r requirements.txt
```

### 3. Run the Application
```bash
streamlit run app.py
```
The app will open automatically in your browser at `http://localhost:8501`.

---

## 🧪 Preset Viva Demonstrations

The app includes **4 pre-loaded scenarios** in the sidebar for easy, 1-click presentations:
1. **Creatine & Kidney Health:** Distinguishes an accurate benefit (strength) from a popular gym myth (kidney damage).
2. **Lemon Water Cancer Cure:** Audits viral health misinformation against oncology research.
3. **Aerobic Exercise & Heart Health:** Confirms well-established medical consensus.
4. **Intermittent Fasting & Diabetes:** Distinguishes an exaggerated claim from modest scientific findings.

---

## 🎓 Viva Questions & Answers

| Question | Your Answer |
| :--- | :--- |
| **Where does the ground truth come from?** | *"From Europe PMC and PubMed REST APIs. We fetch live, peer-reviewed biomedical abstracts dynamically with author, journal, and PMID metadata—no manual PDF downloads required."* |
| **How do you prevent the LLM from hallucinating fake quotes?** | *"We implemented a deterministic verification function (`verify_citation_grounding`). If the quotation extracted by the LLM does not exist verbatim inside the paper's abstract, the citation is stripped and the verdict is demoted."* |
| **How is the Trust Score calculated?** | *"Through deterministic mathematical weighting in Python based on supported claims vs contradicted claims and model confidence, ensuring the score is transparent and auditable."* |
| **Why Groq?** | *"Groq provides ultra-fast inference with state-of-the-art open models like LLaMA 3.3 70B with a free developer tier."* |

