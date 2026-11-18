"""
ResearchGuard: Autonomous Medical & Academic Claim Auditor
Streamlit Web Application
"""

import os
import streamlit as st
from dotenv import load_dotenv

# Set page configuration
st.set_page_config(
    page_title="ResearchGuard - Academic Claim Auditor",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .verdict-supported {
        color: #15803d;
        background-color: #dcfce7;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        display: inline-block;
    }
    .verdict-contradicted {
        color: #b91c1c;
        background-color: #fee2e2;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        display: inline-block;
    }
    .verdict-inconclusive {
        color: #b45309;
        background-color: #fef3c7;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        display: inline-block;
    }
    .quote-box {
        background-color: #f1f5f9;
        border-left: 4px solid #3b82f6;
        padding: 10px 14px;
        font-style: italic;
        margin-top: 8px;
        border-radius: 0 6px 6px 0;
    }
</style>
""", unsafe_allow_html=True)

# Load environment variables fresh from .env
load_dotenv(override=True)
api_key = os.getenv("GROQ_API_KEY", "").strip()

# Import core modules
from core.extractor import extract_claims
from core.retriever import search_academic_papers
from core.rag_engine import hybrid_retrieve
from core.adjudicator import adjudicate_claim
from core.scorer import calculate_trust_score, generate_honest_rewrite
from data.sample_claims import SAMPLE_SCENARIOS

# Verify API Key is provided in .env
if not api_key or api_key == "gsk_your_groq_api_key_here":
    st.error("🔑 **Groq API Key Required!**")
    st.markdown("""
    Please add your Groq API key to the **`.env`** file located in this project folder:
    
    ```bash
    GROQ_API_KEY=gsk_your_actual_key_here
    ```
    
    Get a free API key at [**console.groq.com**](https://console.groq.com/).
    """)
    st.stop()


def get_optimal_groq_model(groq_client) -> str:
    """Detects available models on user's Groq account and throws an error if none are accessible."""
    try:
        available = [m.id for m in groq_client.models.list().data]
        if not available:
            raise ConnectionError("No models available on this Groq account.")
            
        preferences = [
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "llama-3.3-70b-versatile",
            "llama-3.1-70b-versatile",
            "llama-3.1-8b-instant",
            "qwen/qwen3.8-27b"
        ]
        for pref in preferences:
            if pref in available:
                return pref
                
        for m in available:
            if "guard" not in m and "whisper" not in m:
                return m
                
        raise ConnectionError("No chat-compatible models found on your Groq account.")
    except Exception as e:
        raise ConnectionError(f"Failed to fetch model list from Groq: {e}")


# Initialize Groq Client strictly (No Fallback)
try:
    from groq import Groq
    client = Groq(api_key=api_key)
    ACTIVE_MODEL = get_optimal_groq_model(client)
except Exception as e:
    st.error(f"❌ **Groq Connection Failed:** {e}")
    st.info("Please verify your internet connection and ensure your `GROQ_API_KEY` in `.env` is valid.")
    st.stop()


# ==========================================
# SIDEBAR (Scenarios Only)
# ==========================================
st.sidebar.title("🔬 ResearchGuard")
st.sidebar.caption("Evidence-Grounded Scientific Fact-Checking")
st.sidebar.success(f"Groq Engine: `{ACTIVE_MODEL}` ✅")

st.sidebar.markdown("---")
st.sidebar.subheader("Sample Scenarios (Viva Demo)")
st.sidebar.write("Choose a real-world scenario to test:")

selected_scenario = st.sidebar.selectbox(
    "Choose a preset:",
    list(SAMPLE_SCENARIOS.keys())
)

if st.sidebar.button("Load Selected Scenario", use_container_width=True):
    st.session_state["input_text"] = SAMPLE_SCENARIOS[selected_scenario]["text"]
    st.session_state["scenario_desc"] = SAMPLE_SCENARIOS[selected_scenario]["description"]


# ==========================================
# MAIN INTERFACE
# ==========================================
st.title("🔬 ResearchGuard")
st.subheader("Autonomous Health & Science Claim Auditor")
st.write(
    "Cross-checks social media posts, articles, and health tips against live peer-reviewed literature "
    f"from **Europe PMC & PubMed** using **Groq ({ACTIVE_MODEL})**."
)

if "scenario_desc" in st.session_state:
    st.info(f"**Loaded Scenario:** {st.session_state['scenario_desc']}")

# Input text area
input_text = st.text_area(
    "Enter a claim, article, or social media post to audit:",
    value=st.session_state.get("input_text", ""),
    height=140,
    placeholder="e.g. Antibiotics can cure viral infections such as the common cold..."
)

col_btn, col_clear = st.columns([1, 5])
with col_btn:
    audit_clicked = st.button("Audit Claims 🚀", type="primary", use_container_width=True)
with col_clear:
    if st.button("Clear Input"):
        st.session_state["input_text"] = ""
        st.session_state.pop("scenario_desc", None)
        st.rerun()

# ==========================================
# AUDIT PIPELINE EXECUTION
# ==========================================
if audit_clicked:
    if not input_text.strip():
        st.warning("Please enter some text to audit.")
    else:
        try:
            with st.status("Auditing text against peer-reviewed literature...", expanded=True) as status:
                
                # Step 1: Decompose
                status.write(f"🔍 **Step 1/4:** Decomposing input into atomic claims with {ACTIVE_MODEL}...")
                claims = extract_claims(input_text, client=client, model=ACTIVE_MODEL)
                status.write(f"Identified **{len(claims)}** distinct claim(s).")
                
                # Step 2 & 3: Retrieve and Adjudicate
                evaluations = []
                progress_bar = st.progress(0)
                
                for i, c in enumerate(claims):
                    claim_text = c.get("claim", "")
                    is_checkable = c.get("checkable", True)
                    
                    status.write(f"📄 **Step 2/4:** Searching PubMed for literature on: *\"{claim_text}\"*...")
                    
                    if not is_checkable:
                        evaluations.append({
                            "claim_id": c.get("id", i + 1),
                            "claim": claim_text,
                            "category": c.get("category", "opinion"),
                            "verdict": "INCONCLUSIVE",
                            "confidence": 1.0,
                            "cited_paper": None,
                            "verbatim_quote": "",
                            "explanation": "Subjective opinion / personal feeling. Not scientifically falsifiable.",
                            "grounded": True
                        })
                    else:
                        # Step 2a: Fetch candidate pool from Europe PMC / PubMed
                        papers = search_academic_papers(claim_text, max_results=15, client=client, model=ACTIVE_MODEL)
                        
                        # Step 2b: Custom Hybrid RAG (Chunking + BM25 + Vector Embeddings + RRF)
                        status.write(f"🧩 **Hybrid RAG:** Chunking {len(papers)} papers & ranking via BM25 + Vector Embeddings (RRF)...")
                        top_chunks, rag_stats = hybrid_retrieve(claim_text, papers, top_k=4)
                        
                        status.write(f"⚖️ **Step 3/4:** Adjudicating claim against top {len(top_chunks)} fused evidence chunks...")
                        eval_result = adjudicate_claim(claim_text, top_chunks, client=client, model=ACTIVE_MODEL)
                        
                        evaluations.append({
                            "claim_id": c.get("id", i + 1),
                            "claim": claim_text,
                            "category": c.get("category", "medical"),
                            "verdict": eval_result["verdict"],
                            "confidence": eval_result["confidence"],
                            "cited_paper": eval_result["cited_paper"],
                            "verbatim_quote": eval_result["verbatim_quote"],
                            "explanation": eval_result["explanation"],
                            "grounded": eval_result.get("grounded", False),
                            "rag_stats": rag_stats
                        })
                        
                    progress_bar.progress((i + 1) / len(claims))
                    
                # Step 4: Scoring & Rewrite
                status.write("📊 **Step 4/4:** Calculating scientific trust index & generating honest rewrite...")
                trust_stats = calculate_trust_score(evaluations)
                honest_rewrite = generate_honest_rewrite(input_text, evaluations, client=client, model=ACTIVE_MODEL)
                
                status.update(label="✅ Audit Complete!", state="complete", expanded=False)

            # ==========================================
            # DISPLAY RESULTS
            # ==========================================
            st.markdown("---")
            st.header("📊 Scientific Audit Report")
            
            # Metrics Row
            m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
            
            score = trust_stats["score"]
            score_color = "🟢" if score >= 80 else ("🟡" if score >= 50 else "🔴")
            
            with m_col1:
                st.metric("Scientific Trust Score", f"{score_color} {score} / 100")
            with m_col2:
                st.metric("Claims Audited", trust_stats["total"])
            with m_col3:
                st.metric("Supported", trust_stats["supported"], delta=None)
            with m_col4:
                st.metric("Contradicted", trust_stats["contradicted"], delta=None)
            with m_col5:
                st.metric("Inconclusive", trust_stats["inconclusive"], delta=None)
                
            st.caption(f"**Overall Assessment:** {trust_stats['rating']}")

            # Defensible Rewrite Box
            st.markdown("### ✍️ Evidence-Grounded Honest Rewrite")
            st.info(honest_rewrite)

            # Individual Claims Breakdown
            st.markdown("### 🔍 Claim-by-Claim Verification Breakdown")
            
            for idx, ev in enumerate(evaluations):
                verdict = ev["verdict"]
                badge_class = (
                    "verdict-supported" if verdict == "SUPPORTED"
                    else ("verdict-contradicted" if verdict == "CONTRADICTED" else "verdict-inconclusive")
                )
                
                with st.container(border=True):
                    st.markdown(
                        f"<span class='{badge_class}'>{verdict}</span> &nbsp; "
                        f"**Claim {idx + 1}:** {ev['claim']}",
                        unsafe_allow_html=True
                    )
                    
                    st.write(f"**Scientific Consensus:** {ev['explanation']}")
                
                rag = ev.get("rag_stats")
                if rag and rag.get("total_chunks", 0) > 0:
                    st.caption(
                        f"🔍 **Hybrid RAG Trace:** {rag['papers_fetched']} papers → {rag['total_chunks']} chunks → "
                        f"Top {rag['top_k']} selected (Vector Sim: `{rag['top_vector_sim']}` | "
                        f"BM25: `{rag['top_bm25_score']}` | RRF: `{rag['top_rrf_score']}`)"
                    )
                    
                    paper = ev.get("cited_paper")
                    if paper:
                        with st.expander(f"📖 Cited Evidence: {paper['title']} ({paper['journal']}, {paper['year']})"):
                            st.write(f"**Authors:** {paper['authors']}")
                            st.write(f"**Journal:** *{paper['journal']}* ({paper['year']})")
                            st.markdown(f"**Link:** [View on PubMed / DOI]({paper['url']})")
                            
                            quote = ev.get("verbatim_quote")
                            if quote:
                                grounded_badge = "✅ Verbatim Verified" if ev.get("grounded") else "⚠️ Paraphrased"
                                st.markdown(f"**Direct Citation ({grounded_badge}):**")
                                st.markdown(f"<div class='quote-box'>\"{quote}\"</div>", unsafe_allow_html=True)
                                
                            with st.expander("Show Full Paper Abstract"):
                                st.write(paper["abstract"])
                    else:
                        st.caption("No specific paper citation available for this claim.")

        except Exception as e:
            st.error(f"❌ **Audit Failed:** {e}")
            st.info("Check your internet connection or verify your Groq API key and rate limits.")

st.markdown("---")
st.caption(f"ResearchGuard Final Year Project • Powered by Europe PMC, PubMed API & Groq ({ACTIVE_MODEL})")
