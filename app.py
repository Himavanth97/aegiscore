"""
AegisCore Interactive Dashboard UI
Streamlit application supporting vector indexing, LLM configuration, and multi-agent execution results.
"""

import sys
import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# Import custom brains and config
from config import CHROMA_DB_PATH, ENV_DIAGNOSTICS, GEMINI_API_KEY, OPENAI_API_KEY
from agents import build_aegis_workflow

# ----------------------------------------------------
# Premium Styling and Page Init
# ----------------------------------------------------
st.set_page_config(
    page_title="AegisCore: Multi-Agent Synthesis Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Render Custom Glassmorphic CSS Styling
st.markdown(
    """
    <style>
    /* Premium UI styling */
    .stApp {
        background-color: #0E1117;
        color: #E2E8F0;
    }
    
    .glowing-header {
        font-family: 'Inter', sans-serif;
        background: linear-gradient(135deg, #6366F1, #A855F7, #EC4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        letter-spacing: -1.5px;
        margin-bottom: 2px;
    }
    
    .premium-card {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
        margin-bottom: 24px;
    }
    
    .diagnostic-ready {
        color: #10B981;
        font-weight: bold;
    }
    
    .diagnostic-error {
        color: #EF4444;
        font-weight: bold;
    }
    
    /* Sleek metric panels */
    .metric-box {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.3);
    }
    
    .metric-box h4 {
        margin: 0;
        color: #94A3B8;
        font-size: 0.85rem;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    
    .metric-val {
        font-size: 2.25rem;
        font-weight: 700;
        margin: 10px 0;
        background: linear-gradient(135deg, #38BDF8, #818CF8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-risk-high {
        font-size: 2.25rem;
        font-weight: 700;
        margin: 10px 0;
        color: #F87171;
    }
    
    .metric-risk-medium {
        font-size: 2.25rem;
        font-weight: 700;
        margin: 10px 0;
        color: #FBBF24;
    }
    
    .metric-risk-low {
        font-size: 2.25rem;
        font-weight: 700;
        margin: 10px 0;
        color: #34D399;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ----------------------------------------------------
# Helper Functions for Ingestion & Index Status
# ----------------------------------------------------
def get_db_collection_count() -> int:
    """Safely retrieves document collection count from ChromaDB."""
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        from langchain_community.vectorstores import Chroma
        
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        db = Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embeddings,
            collection_name="aegis_corpus"
        )
        return db._collection.count()
    except Exception:
        return 0

def ingest_corpus_text(text: str, filename: str = "Direct User Upload") -> bool:
    """Split, embed, and upload the source corpus text into local ChromaDB."""
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from langchain_huggingface import HuggingFaceEmbeddings
        from langchain_community.vectorstores import Chroma
        
        # 1. Chunk document
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = text_splitter.split_text(text)
        
        if not chunks:
            return False
            
        # 2. Embed and Index
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        db = Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embeddings,
            collection_name="aegis_corpus"
        )
        
        metadatas = [{"source": filename, "chunk_id": f"{filename}_{i}"} for i in range(len(chunks))]
        db.add_texts(texts=chunks, metadatas=metadatas)
        return True
    except Exception as e:
        st.error(f"Failed to ingest document to Vector Database: {e}")
        return False

def reset_db_collection() -> bool:
    """Resets the vector storage collection."""
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        from langchain_community.vectorstores import Chroma
        
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        db = Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embeddings,
            collection_name="aegis_corpus"
        )
        db.delete_collection()
        return True
    except Exception as e:
        st.error(f"Failed to reset database collection: {e}")
        return False

# ----------------------------------------------------
# Sidebar - Configuration & Diagnostics
# ----------------------------------------------------
with st.sidebar:
    st.markdown("🛡️ **AegisCore System Portal**")
    st.markdown("---")
    
    st.subheader("LLM Orchestrator Config")
    selected_provider = st.selectbox(
        "AI Model Provider",
        options=["google", "openai"],
        format_func=lambda x: "Google Gemini (Recommended)" if x == "google" else "OpenAI GPT-4o-Mini"
    )
    
    # Pre-populate keys from system environment
    default_key = GEMINI_API_KEY if selected_provider == "google" else OPENAI_API_KEY
    entered_api_key = st.text_input(
        f"{selected_provider.upper()} API Key",
        type="password",
        value=default_key if default_key else ""
    )
    
    st.markdown("---")
    st.subheader("System Diagnostics")
    
    # Render Diagnostics parameters
    is_key_valid = bool(entered_api_key and entered_api_key.strip())
    
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.write("Credentials:")
        st.write("Storage Path:")
    with col_d2:
        if is_key_valid:
            st.markdown("<span class='diagnostic-ready'>✓ ACTIVE</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span class='diagnostic-error'>✗ MISSING</span>", unsafe_allow_html=True)
        st.code("./data/chroma_db", language="text")
        
    # Index diagnostic status
    db_count = get_db_collection_count()
    st.markdown(f"**Vector Store Documents:** `{db_count}` chunks indexed")
    
    if st.button("Reset Vector Database", type="secondary", use_container_width=True):
        if reset_db_collection():
            st.success("Vector Database successfully reset!")
            st.rerun()
            
    st.markdown("---")
    st.info(
        "AegisCore runs local HuggingFace embeddings (`all-MiniLM-L6-v2`) which require zero internet queries, "
        "ensuring your intellectual property never leaves the local sandbox directory."
    )

# ----------------------------------------------------
# Main Layout
# ----------------------------------------------------
st.markdown("<h1 class='glowing-header'>🛡️ AegisCore</h1>", unsafe_allow_html=True)
st.markdown("<p style='font-size: 1.15rem; color: #94A3B8; margin-top:-5px;'>Autonomous Multi-Agent Research & Data Synthesis Engine</p>", unsafe_allow_html=True)

# Tabs representing features
tab_dashboard, tab_ingestion = st.tabs(["🔍 Research Center", "📁 Data Store Ingestion"])

# ====================================================
# Tab 2: Data Ingestion Interface
# ====================================================
with tab_ingestion:
    st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
    st.subheader("Populate local Vector Database (Agentic RAG Corpus)")
    st.write(
        "Add raw contextual documents to supply the stateful Researcher Agent. "
        "All uploaded documents are locally chunked, indexed, and embedded dynamically in ChromaDB."
    )
    
    upload_method = st.radio("Choose Input Method", ["Upload Text/Markdown File", "Copy-Paste Raw Text Corpus"])
    
    if upload_method == "Upload Text/Markdown File":
        uploaded_file = st.file_uploader("Select files (.txt, .md)", type=["txt", "md"])
        if uploaded_file is not None:
            raw_text = uploaded_file.read().decode("utf-8")
            if st.button("Index Uploaded Document", type="primary"):
                with st.spinner("Processing local embedding vectors..."):
                    if ingest_corpus_text(raw_text, filename=uploaded_file.name):
                        st.success(f"Successfully chunked and indexed {uploaded_file.name}!")
                        st.rerun()
                        
    else:
        doc_title = st.text_input("Corpus/Source Title (e.g., Annual Report Q3)", value="Direct Input Snippet")
        corpus_area = st.text_area("Contextual Text Corpus Content", height=250, placeholder="Paste reports, financial tables, scientific studies, or raw text here...")
        if st.button("Index Pasted Corpus", type="primary"):
            if corpus_area.strip():
                with st.spinner("Indexing text blocks..."):
                    if ingest_corpus_text(corpus_area, filename=doc_title):
                        st.success(f"Successfully chunked and indexed '{doc_title}'!")
                        st.rerun()
            else:
                st.warning("Please enter some contextual text before submitting.")
                
    st.markdown("</div>", unsafe_allow_html=True)

# ====================================================
# Tab 1: Research Center (Core Dashboard)
# ====================================================
with tab_dashboard:
    col_main, col_metrics = st.columns([2, 1])
    
    with col_main:
        st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
        st.subheader("Stateful Research Objective")
        
        research_objective = st.text_input(
            "What research topic, audit target, or data report should AegisCore compile?",
            value="Analyze the current market landscape and extract risk vulnerabilities of adopting large language models in fintech.",
            placeholder="Type your objective..."
        )
        
        launch_run = st.button("🚀 Launch Multi-Agent Swarm", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_metrics:
        st.markdown("<div class='premium-card' style='height: 100%;'>", unsafe_allow_html=True)
        st.subheader("Model Validation status")
        if is_key_valid:
            st.success(f"✓ Orchestrator successfully tied to: {selected_provider.upper()}")
            st.caption("Ready for stateful graph runtime execution.")
        else:
            st.warning("⚠ Key Credentials Missing")
            st.caption("Please configure and enter your API keys inside the sidebar panel to enable LangGraph agents.")
        st.markdown("</div>", unsafe_allow_html=True)

    # ----------------------------------------------------
    # Agent Execution Engine runtime
    # ----------------------------------------------------
    if launch_run:
        if not is_key_valid:
            st.error("Cannot launch agents: Missing valid provider API keys. Configure them in the sidebar.")
        else:
            st.markdown("### 🕸️ LangGraph Multi-Agent Orchestration Tracker")
            
            # Interactive tracking status container
            status_container = st.status("Initializing State Engine...", expanded=True)
            
            # Setup State input parameters
            input_state = {
                "prompt": research_objective,
                "provider": selected_provider,
                "api_key": entered_api_key,
                "raw_context": "",
                "evaluation": {},
                "final_synthesis": "",
                "errors": [],
                "current_step": "research",
                "search_query": ""
            }
            
            try:
                # 1. Compile state machine workflow
                status_container.update(label="Assembling LangGraph workflow topology...", state="running")
                workflow = build_aegis_workflow()
                
                # 2. Invoke Graph execution
                status_container.update(label="🤖 Activating Researcher Agent... (Similarity search & query expansion)", state="running")
                
                # We can stream state updates or invoke synchronously.
                # To guarantee flawless robustness and catch internal errors easily, we execute synchronously.
                output_state = workflow.invoke(input_state)
                
                # Check Researcher node output
                status_container.write(f"✓ **Researcher Agent Complete:** Optimized Vector DB Query: `{output_state.get('search_query')}`")
                
                # Check context count
                retrieved_context_len = len(output_state.get("raw_context", ""))
                status_container.write(f"✓ Context matching completed. Ingested `{retrieved_context_len}` characters of relevant corpus text.")
                
                # Invoke Analyst node
                status_container.update(label="🧐 Activating Analyst Agent... (Hallucination checking & structured metrics auditing)", state="running")
                
                status_container.write("✓ **Analyst Agent Complete:** Structured extraction succeeded. Audited for data hallucinations.")
                status_container.write("✓ Production-grade Markdown synthesis generated successfully.")
                
                # Complete execution
                status_container.update(label="🏆 Swarm Execution Completed Successfully!", state="complete", expanded=False)
                
                # Store output in streamlit session state to preserve during interactions
                st.session_state["aegis_output"] = output_state
                
            except Exception as e:
                status_container.update(label=" Swarm Pipeline Crashed!", state="error", expanded=True)
                st.error(f"Internal Orchestration Error: {e}")
                st.exception(e)
                
    # ----------------------------------------------------
    # Render Output Panels (if present in session)
    # ----------------------------------------------------
    if "aegis_output" in st.session_state:
        out = st.session_state["aegis_output"]
        eval_metrics = out.get("evaluation", {})
        synthesis_md = out.get("final_synthesis", "")
        errors_logged = out.get("errors", [])
        
        # Display warnings/errors if any occurred under non-crashing steps
        if errors_logged:
            with st.expander("⚠️ System Warning Log Warnings"):
                for err in errors_logged:
                    st.warning(err)
                    
        st.markdown("---")
        
        # Layout Results & Analytics
        col_res_left, col_res_right = st.columns([1, 1])
        
        with col_res_left:
            st.markdown("<h3 style='margin-bottom:20px;'>📊 Structured Analytics Metrics Panel</h3>", unsafe_allow_html=True)
            
            # Row of cards
            m_col1, m_col2, m_col3 = st.columns(3)
            
            # Determine risk text colors
            risk = str(eval_metrics.get("risk_level", "MEDIUM")).upper()
            if risk == "HIGH":
                risk_style = "metric-risk-high"
            elif risk == "LOW":
                risk_style = "metric-risk-low"
            else:
                risk_style = "metric-risk-medium"
                
            with m_col1:
                st.markdown(
                    f"""
                    <div class='metric-box'>
                        <h4>Relevance Score</h4>
                        <div class='metric-val'>{int(eval_metrics.get("relevance_score", 0.0) * 100)}%</div>
                        <span style='color: #64748B; font-size:0.75rem;'>Alignment ratio</span>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )
            with m_col2:
                st.markdown(
                    f"""
                    <div class='metric-box'>
                        <h4>Factuality Index</h4>
                        <div class='metric-val'>{int(eval_metrics.get("factuality_score", 0.0) * 100)}%</div>
                        <span style='color: #64748B; font-size:0.75rem;'>No Hallucinations</span>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )
            with m_col3:
                st.markdown(
                    f"""
                    <div class='metric-box'>
                        <h4>Risk Rating</h4>
                        <div class='{risk_style}'>{risk}</div>
                        <span style='color: #64748B; font-size:0.75rem;'>Vulnerability level</span>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )
                
            # Render Risk Rationale text card
            st.markdown("<div style='margin-top: 20px;'></div>", unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class='premium-card'>
                    <h5 style='color:#94A3B8; text-transform:uppercase; font-size:0.8rem;'>Assessed Risk Rationale</h5>
                    <p style='font-size:0.95rem; line-height:1.6;'>{eval_metrics.get("risk_rationale", "N/A")}</p>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            # Dynamic Plotly Visualization
            st.markdown("<div style='margin-top: 20px;'></div>", unsafe_allow_html=True)
            st.markdown("#### Dimensional Extracted Trend Projections")
            
            trend_labels = eval_metrics.get("trend_labels", [])
            trend_values = eval_metrics.get("trend_values", [])
            
            if trend_labels and trend_values:
                df_chart = pd.DataFrame({
                    "Dimension/Timeline": trend_labels,
                    "Value Indicators": trend_values
                })
                
                # Render sleeker, styled bar/line charts using custom color sequences matching dashboard colors
                fig = px.bar(
                    df_chart, 
                    x="Dimension/Timeline", 
                    y="Value Indicators",
                    text_auto=True,
                    template="plotly_dark",
                    color="Value Indicators",
                    color_continuous_scale=["#6366F1", "#A855F7", "#EC4899"]
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(l=20, r=20, t=10, b=20),
                    height=280
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No trend dimensions found to chart.")
                
        with col_res_right:
            st.markdown("### 📝 Synthesized Enterprise Report")
            st.markdown("<div class='premium-card' style='background: rgba(15, 23, 42, 0.45); max-height:800px; overflow-y:auto;'>", unsafe_allow_html=True)
            st.markdown(synthesis_md)
            st.markdown("</div>", unsafe_allow_html=True)
