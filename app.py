"""
ResearchGuard: Autonomous Medical & Academic Claim Auditor
Streamlit Web Application
"""

import os
import streamlit as st
import pandas as pd
import altair as alt
from dotenv import load_dotenv

# Set page configuration
st.set_page_config(
    page_title="ResearchGuard - Academic Claim Auditor",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom High-Contrast Styling with Dedicated Light/Dark Mode Palette
st.markdown("""
<style>
    /* Global Card Base */
    .metric-card {
        background-color: var(--secondary-background-color, #f1f5f9);
        border: 1px solid rgba(148, 163, 184, 0.4);
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        color: var(--text-color, #0f172a);
    }
    
    /* High-Contrast Verdict Badges */
    .verdict-supported {
        color: #14532d !important;
        background-color: #bbf7d0 !important;
        border: 1.5px solid #16a34a !important;
        padding: 5px 12px;
        border-radius: 6px;
        font-weight: 700;
        display: inline-block;
        font-size: 0.95rem;
    }
    .verdict-contradicted {
        color: #7f1d1d !important;
        background-color: #fecaca !important;
        border: 1.5px solid #dc2626 !important;
        padding: 5px 12px;
        border-radius: 6px;
        font-weight: 700;
        display: inline-block;
        font-size: 0.95rem;
    }
    .verdict-inconclusive {
        color: #78350f !important;
        background-color: #fde68a !important;
        border: 1.5px solid #d97706 !important;
        padding: 5px 12px;
        border-radius: 6px;
        font-weight: 700;
        display: inline-block;
        font-size: 0.95rem;
    }
    
    /* Quote Callout */
    .quote-box {
        background-color: var(--secondary-background-color, #f8fafc);
        border-left: 5px solid #2563eb;
        border-top: 1px solid rgba(148, 163, 184, 0.3);
        border-right: 1px solid rgba(148, 163, 184, 0.3);
        border-bottom: 1px solid rgba(148, 163, 184, 0.3);
        color: var(--text-color, #1e293b);
        padding: 12px 16px;
        font-style: italic;
        margin-top: 8px;
        border-radius: 0 8px 8px 0;
        font-size: 0.98rem;
        line-height: 1.5;
    }
    
    /* Badges & Tags */
    .top-match-badge {
        background: linear-gradient(135deg, #2563eb, #1d4ed8);
        color: #ffffff !important;
        padding: 5px 14px;
        border-radius: 12px;
        font-size: 0.88rem;
        font-weight: 700;
        display: inline-block;
        box-shadow: 0 2px 4px rgba(37, 99, 235, 0.2);
    }
    .article-box {
        background-color: var(--secondary-background-color, #f8fafc);
        border: 1px solid rgba(148, 163, 184, 0.4);
        border-radius: 8px;
        padding: 14px;
        margin-bottom: 12px;
        color: var(--text-color, #1e293b);
    }
    .article-box a {
        color: #2563eb !important;
        font-weight: 600;
        text-decoration: underline;
    }
    
    /* Matched / Contradicted Point Indicators */
    .point-tag-support {
        background-color: rgba(34, 197, 94, 0.18);
        color: #14532d;
        border-left: 4px solid #16a34a;
        padding: 8px 12px;
        border-radius: 0 6px 6px 0;
        margin-bottom: 6px;
        font-size: 0.94rem;
        font-weight: 600;
    }
    .point-tag-contra {
        background-color: rgba(239, 68, 68, 0.18);
        color: #7f1d1d;
        border-left: 4px solid #dc2626;
        padding: 8px 12px;
        border-radius: 0 6px 6px 0;
        margin-bottom: 6px;
        font-size: 0.94rem;
        font-weight: 600;
    }
    
    /* Informational Panels */
    .info-card {
        background-color: var(--secondary-background-color, #f1f5f9);
        border: 1px solid rgba(148, 163, 184, 0.35);
        border-radius: 8px;
        padding: 14px;
        margin-bottom: 12px;
    }
    .guard-box {
        background-color: rgba(37, 99, 235, 0.08);
        border: 1.5px solid rgba(37, 99, 235, 0.35);
        border-radius: 8px;
        padding: 12px 16px;
        margin-top: 10px;
        margin-bottom: 12px;
    }
    .guide-box {
        background-color: rgba(148, 163, 184, 0.12);
        border-left: 4px solid #64748b;
        border-radius: 0 8px 8px 0;
        padding: 10px 14px;
        font-size: 0.92rem;
        margin-top: 8px;
        margin-bottom: 12px;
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
from core.adjudicator import adjudicate_claim, highlight_text_span, compute_paper_stance_score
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
# SIDEBAR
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

st.sidebar.markdown("---")
with st.sidebar.expander("📚 System Architecture & Viva Notes", expanded=True):
    st.markdown("""
    **Pipeline Architecture:**
    1. **Claim Extractor:** Decomposes multi-sentence statements into atomic verifiable claims.
    2. **Academic Candidate Search:** Queries Europe PMC / PubMed live for peer-reviewed studies (15 papers).
    3. **Hybrid RAG:** Splits abstracts into sentence chunks with overlap; indexes using **BM25** (keyword) + **BGE Vector Embeddings** (semantic); fuses rankings via **Reciprocal Rank Fusion (RRF)**.
    4. **Adjudication:** Evaluates claims against top chunks and flags matched vs contradicted points.
    5. **Citation Guard:** Confirms verbatim quotation in original text to prevent hallucination.
    6. **Deterministic Scoring:** Mathematical weighted score (100% auditable in Python).
    """)


# ==========================================
# MAIN INTERFACE
# ==========================================
st.title("🔬 ResearchGuard")
st.subheader("Autonomous Health & Science Claim Auditor")
st.write(
    "Cross-checks social media posts, articles, and health tips against live peer-reviewed literature "
    f"from **Europe PMC & PubMed** using a **Hybrid RAG Pipeline (BM25 + BGE Embeddings + RRF)** and **Groq ({ACTIVE_MODEL})**."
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
                    
                    status.write(f"📄 **Step 2/4:** Searching PubMed & Europe PMC for: *\"{claim_text}\"*...")
                    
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
                            "grounded": True,
                            "supported_points": [],
                            "contradicted_points": [],
                            "ranked_articles": [],
                            "rag_stats": {}
                        })
                    else:
                        # Step 2a: Broad candidate search from PubMed/Europe PMC (15 papers)
                        papers = search_academic_papers(claim_text, max_results=15, client=client, model=ACTIVE_MODEL)
                        
                        # Step 2b: Custom Hybrid RAG (Chunking + BM25 + Vector Embeddings + RRF)
                        status.write(f"🧩 **Hybrid RAG:** Chunking {len(papers)} papers & ranking via BM25 + Vector Cosine Sim (RRF)...")
                        top_chunks, rag_stats, ranked_articles = hybrid_retrieve(claim_text, papers, top_k=4)
                        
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
                            "supported_points": eval_result.get("supported_points", []),
                            "contradicted_points": eval_result.get("contradicted_points", []),
                            "ranked_articles": ranked_articles,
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

            # Score Formula Explanation Guide
            st.markdown(
                f"""<div class='guide-box'>
                <strong>📐 Scientific Trust Score Explanation:</strong><br>
                • <strong>Current Score:</strong> <code>{score} / 100</code> ({trust_stats['rating']})<br>
                • <strong>Mathematical Formula:</strong> <code>Score = ((Supported × 1.0) + (Inconclusive × 0.5) + (Contradicted × 0.0)) / Total Claims × 100</code><br>
                • <strong>Breakdown:</strong> {trust_stats['supported']} Supported (Full points), {trust_stats['contradicted']} Contradicted (0 points), {trust_stats['inconclusive']} Inconclusive (Neutral partial credit).
                </div>""",
                unsafe_allow_html=True
            )

            # Defensible Rewrite Box
            st.markdown("### ✍️ Evidence-Grounded Honest Rewrite")
            st.info(honest_rewrite)

            # Individual Claims Breakdown
            st.markdown("### 🔍 Claim-by-Claim Verification & Evidence Analysis")
            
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
                    
                    st.markdown(f"**Scientific Consensus:** {ev['explanation']}")
                    
                    # 1. Matched vs Contradicted Points
                    sup_pts = ev.get("supported_points", [])
                    contra_pts = ev.get("contradicted_points", [])
                    
                    if sup_pts or contra_pts:
                        p_col1, p_col2 = st.columns(2)
                        with p_col1:
                            if sup_pts:
                                st.markdown("##### 🟢 Matched / Supported Points")
                                for pt in sup_pts:
                                    st.markdown(f"<div class='point-tag-support'>✅ <strong>Agreed:</strong> {pt}</div>", unsafe_allow_html=True)
                            else:
                                st.caption("No points in this claim were verified as supported.")
                                
                        with p_col2:
                            if contra_pts:
                                st.markdown("##### 🔴 Contradicted / Refuted Points")
                                for pt in contra_pts:
                                    st.markdown(f"<div class='point-tag-contra'>❌ <strong>Disproven:</strong> {pt}</div>", unsafe_allow_html=True)
                            else:
                                st.caption("No points in this claim were refuted as false.")

                    # 2. Primary Decisive Evidence Box with Inline Highlight
                    paper = ev.get("cited_paper")
                    quote = ev.get("verbatim_quote")
                    
                    if paper:
                        grounded_badge = "✅ Verbatim Grounded" if ev.get("grounded") else "⚠️ Paraphrased"
                        verdict_agreement = (
                            "🟢 **Literature Confirms This Claim**" if verdict == "SUPPORTED"
                            else ("🔴 **Literature Refutes / Contradicts This Claim**" if verdict == "CONTRADICTED"
                                  else "🟡 **Literature Has Inconclusive / Mixed Evidence**")
                        )
                        
                        st.markdown(f"#### 🏆 Primary Decisive Evidence ({verdict_agreement})")
                        st.markdown(
                            f"**📄 Paper Title:** [{paper['title']}]({paper['url']})  \n"
                            f"**👥 Authors:** {paper['authors']} | **🏛️ Journal:** *{paper['journal']}* ({paper['year']})"
                        )
                        
                        if quote:
                            st.markdown(f"**📌 Exact Citation Quote ({grounded_badge}):**")
                            st.markdown(f"<div class='quote-box'>\"{quote}\"</div>", unsafe_allow_html=True)

                            # Programmatic Verification Proof Panel
                            is_verbatim = ev.get("grounded", False)
                            guard_title = "🛡️ Citation Verification Engine (Anti-Hallucination Guard)"
                            if is_verbatim:
                                st.markdown(
                                    f"<div class='guard-box'>"
                                    f"<strong>{guard_title}: <span style='color:#16a34a;'>VERIFIED ✅</span></strong><br>"
                                    f"<small>• <strong>Method:</strong> Deterministic substring and normalized n-gram boundary verification.<br>"
                                    f"• <strong>Proof:</strong> The cited quote was checked character-by-character against the raw abstract received from PubMed/Europe PMC. "
                                    f"The text matched word-for-word without any hallucination or fabrication by the LLM.<br>"
                                    f"• <strong>Integrity Status:</strong> Grounded (Quote is 100% authentic to the published literature).</small>"
                                    f"</div>",
                                    unsafe_allow_html=True
                                )
                            else:
                                st.markdown(
                                    f"<div class='guard-box'>"
                                    f"<strong>{guard_title}: <span style='color:#d97706;'>SYNTHESIZED / PARAPHRASED ⚠️</span></strong><br>"
                                    f"<small>• <strong>Method:</strong> Deterministic verification check.<br>"
                                    f"• <strong>Proof:</strong> The AI produced a summarized restatement rather than an exact verbatim quote. "
                                    f"To prevent hallucination, the system flagged this citation and downgraded any ungrounded supported verdict.</small>"
                                    f"</div>",
                                    unsafe_allow_html=True
                                )
                            
                        with st.expander("📖 View Full Abstract with Inline Evidence Highlight"):
                            hl_type = "contradicted" if verdict == "CONTRADICTED" else "supported"
                            highlighted_abstract = highlight_text_span(paper["abstract"], quote, hl_type)
                            st.markdown(highlighted_abstract, unsafe_allow_html=True)
                            st.markdown(f"🔗 [Direct PubMed / DOI Link]({paper['url']})")
                    else:
                        st.caption("No specific paper citation available for this statement.")

                    # 3. Hybrid RAG Trace
                    rag = ev.get("rag_stats")
                    if rag and rag.get("total_chunks", 0) > 0:
                        st.caption(
                            f"🔍 **Hybrid RAG Trace:** Evaluated {rag['papers_fetched']} candidate papers → "
                            f"{rag['total_chunks']} chunks → Top {rag['top_k']} selected "
                            f"(Top Vector Sim: `{rag['top_vector_sim']}` | BM25: `{rag['top_bm25_score']}` | RRF: `{rag['top_rrf_score']}`)"
                        )

                    # 4. Multi-Paper Stance Percentage & Visual Altair Chart
                    ranked_arts = ev.get("ranked_articles", [])
                    if ranked_arts:
                        st.markdown("---")
                        st.markdown("#### 📊 Literature Stance & Support Percentage Across Retrieved Papers")
                        
                        # Guide explaining the chart & metrics
                        st.markdown(
                            """<div class='guide-box'>
                            <strong>📖 How to Read This Chart & The Metrics:</strong><br>
                            • 🟢 <strong>Green Bar (Support %):</strong> How strongly this specific peer-reviewed study proves, agrees with, or clinically confirms the claim.<br>
                            • 🔴 <strong>Red Bar (Contradiction %):</strong> How strongly this study refutes, disproves, or finds no evidence for the claim.<br>
                            • <strong>Relevance %:</strong> Hybrid RAG score (BM25 keyword match + BGE neural vector semantic similarity). Higher % means the study is more directly focused on your topic.<br>
                            • <strong>🥇 Decisive Paper:</strong> The primary study with the highest reciprocal rank fusion (RRF) score that determined the final verdict.
                            </div>""",
                            unsafe_allow_html=True
                        )
                        
                        top_article = ranked_arts[0]
                        
                        chart_data = []
                        for rank_idx, art in enumerate(ranked_arts[:5], start=1):
                            is_primary = (paper is not None and art["title"] == paper["title"])
                            stance_info = compute_paper_stance_score(
                                art["abstract"],
                                ev["claim"],
                                verdict,
                                is_primary,
                                art["match_pct"]
                            )
                            art["support_pct"] = stance_info["support_pct"]
                            art["contra_pct"] = stance_info["contra_pct"]
                            art["stance"] = stance_info["stance"]

                            short_title = (art['title'][:40] + '...') if len(art['title']) > 40 else art['title']
                            chart_data.append({
                                "Rank": f"#{rank_idx}",
                                "Article": f"#{rank_idx}: {short_title}",
                                "Support %": stance_info["support_pct"],
                                "Contradiction %": stance_info["contra_pct"],
                                "Relevance %": art["match_pct"],
                                "Stance": stance_info["stance"],
                                "Full Title": art["title"]
                            })
                            
                        df_chart = pd.DataFrame(chart_data)

                        # Top Paper Highlight Box with Exact Support/Contradiction %
                        top_art_stance = chart_data[0]
                        stance_badge_color = "#dc2626" if top_art_stance["Contradiction %"] > 0 else "#16a34a"
                        stance_label = f"Refutes by {top_art_stance['Contradiction %']}%" if top_art_stance["Contradiction %"] > 0 else f"Supports by {top_art_stance['Support %']}%"
                        
                        st.markdown(
                            f"<span class='top-match-badge' style='background: {stance_badge_color};'>🥇 Decisive Paper Stance: {stance_label}</span> &nbsp; "
                            f"<strong>[{top_article['title']}]({top_article['url']})</strong>",
                            unsafe_allow_html=True
                        )

                        # Dual-Bar Chart: Support % (Green) vs Contradiction % (Red)
                        df_melted = df_chart.melt(
                            id_vars=["Article", "Full Title", "Stance", "Relevance %"],
                            value_vars=["Support %", "Contradiction %"],
                            var_name="Metric",
                            value_name="Percentage"
                        )

                        chart = (
                            alt.Chart(df_melted)
                            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                            .encode(
                                y=alt.Y("Article:N", sort=None, title="Candidate Articles"),
                                x=alt.X("Percentage:Q", scale=alt.Scale(domain=[0, 100]), title="Paper Stance Percentage (%)"),
                                color=alt.Color(
                                    "Metric:N",
                                    scale=alt.Scale(
                                        domain=["Support %", "Contradiction %"],
                                        range=["#16a34a", "#dc2626"]
                                    ),
                                    legend=alt.Legend(title="Literature Stance", orient="top")
                                ),
                                tooltip=["Full Title", "Metric", "Percentage", "Stance", "Relevance %"]
                            )
                            .properties(height=210)
                        )
                        st.altair_chart(chart, use_container_width=True)

                        # Detailed Cards for Every Retrieved Article showing Support %
                        with st.expander(f"📚 View All {len(ranked_arts)} Retrieved Candidate Articles (With Support & Contradiction %)"):
                            for r_idx, art in enumerate(ranked_arts, start=1):
                                is_top = (r_idx == 1)
                                border_style = "border: 2px solid #2563eb;" if is_top else "border: 1px solid rgba(148, 163, 184, 0.4);"
                                top_tag = "<span style='color:#2563eb; font-weight:bold;'>[🥇 Top Match] </span>" if is_top else ""
                                
                                if "support_pct" not in art:
                                    is_primary = (paper is not None and art["title"] == paper["title"])
                                    s_info = compute_paper_stance_score(art["abstract"], ev["claim"], verdict, is_primary, art["match_pct"])
                                    art["support_pct"] = s_info["support_pct"]
                                    art["contra_pct"] = s_info["contra_pct"]
                                    art["stance"] = s_info["stance"]

                                stance_color = "#dc2626" if art["contra_pct"] > 0 else ("#16a34a" if art["support_pct"] > 0 else "#64748b")
                                stance_display = f"<span style='color:{stance_color}; font-weight:700;'>{art['stance']}</span>"

                                st.markdown(
                                    f"<div class='article-box' style='{border_style}'>"
                                    f"<strong>{top_tag}Rank #{r_idx}: {art['title']}</strong><br>"
                                    f"<small>🏛️ <em>{art['journal']}</em> ({art['year']}) | 👥 {art['authors']}</small><br>"
                                    f"<strong>Literature Stance:</strong> {stance_display} | "
                                    f"🟢 <strong>Support:</strong> <code>{art['support_pct']}%</code> | "
                                    f"🔴 <strong>Contradiction:</strong> <code>{art['contra_pct']}%</code> | "
                                    f"Relevance: <code>{art['match_pct']}%</code><br>"
                                    f"<a href='{art['url']}' target='_blank'>🔗 Read Full Study on PubMed / DOI</a>"
                                    f"</div>",
                                    unsafe_allow_html=True
                                )
                                if art.get("best_chunk_text"):
                                    st.caption(f"**Most Relevant Excerpt:** \"{art['best_chunk_text']}\"")
                                st.markdown("<br>", unsafe_allow_html=True)

        except Exception as e:
            st.error(f"❌ **Audit Failed:** {e}")
            st.info("Check your internet connection or verify your Groq API key and rate limits.")

st.markdown("---")
st.caption(f"ResearchGuard Final Year Project • Powered by Europe PMC, PubMed API & Groq ({ACTIVE_MODEL})")
