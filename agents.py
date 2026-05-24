"""
AegisCore Stateful Multi-Agent Brain
Implements LangGraph workflow, custom structured outputs using Pydantic, and vector DB querying.
"""

import sys
from typing import TypedDict, List, Dict, Any, Optional
from pydantic import BaseModel, Field

# LangGraph imports
from langgraph.graph import StateGraph, START, END

# Import configurations
from config import CHROMA_DB_PATH, DEFAULT_GEMINI_MODEL, DEFAULT_OPENAI_MODEL

# Define Pydantic schema for strict Analyst output
class AnalysisReportSchema(BaseModel):
    """Structured research assessment report containing validated dimensions."""
    relevance_score: float = Field(
        ..., 
        description="Confidence score showing how aligned the context is with the prompt. Range: 0.0 to 1.0."
    )
    factuality_score: float = Field(
        ..., 
        description="Confidence index stating that no unsupported claims/hallucinations exist. Range: 0.0 to 1.0."
    )
    risk_level: str = Field(
        ..., 
        description="Enterprise risk or vulnerability classification. Must be exactly 'LOW', 'MEDIUM', or 'HIGH'."
    )
    risk_rationale: str = Field(
        ..., 
        description="Exhaustive logical reasoning justifying the designated risk level."
    )
    key_takeaways: List[str] = Field(
        ..., 
        description="List of 3 to 5 critical takeaways extracted from context."
    )
    trend_labels: List[str] = Field(
        ..., 
        description="Dimensional or timeline points (e.g. ['Q1', 'Q2', 'Q3', 'Q4'] or terms) for metric charts."
    )
    trend_values: List[float] = Field(
        ..., 
        description="Numerical metric values corresponding to the trend labels."
    )

# Define State Structure
class AgentState(TypedDict):
    """State dictionary tracking variables throughout the multi-agent graph."""
    prompt: str
    provider: str
    api_key: str
    raw_context: str
    evaluation: Dict[str, Any]
    final_synthesis: str
    errors: List[str]
    current_step: str
    search_query: str

def initialize_llm(provider: str, api_key: str, temperature: float = 0.1) -> Any:
    """
    Instantiates the target LLM dynamically matching the runtime selection.
    """
    clean_key = api_key.strip() if api_key else ""
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=DEFAULT_GEMINI_MODEL,
            google_api_key=clean_key,
            temperature=temperature
        )
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=DEFAULT_OPENAI_MODEL,
            api_key=clean_key,
            temperature=temperature
        )
    else:
        raise ValueError(f"Dynamic validation failed: Unsupported provider model: {provider}")

def query_vector_database(query: str) -> str:
    """
    Queries local ChromaDB vector storage using HuggingFace embeddings.
    Fails safely back to empty context if database collection is empty.
    """
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        from langchain_community.vectorstores import Chroma

        # Configure local embeddings - free, fast, zero-keys needed
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # Load db read-only
        db = Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embeddings,
            collection_name="aegis_corpus"
        )
        
        # Retrieve context
        docs = db.similarity_search(query, k=5)
        if not docs:
            return ""
        
        formatted_segments = []
        for idx, doc in enumerate(docs):
            src = doc.metadata.get("source", f"Document Chunk {idx+1}")
            formatted_segments.append(f"--- SOURCE: {src} ---\n{doc.page_content}")
            
        return "\n\n".join(formatted_segments)
    except Exception as e:
        # Strict boundary: do not fail execution, log standard output errors
        print(f"Error querying ChromaDB: {e}", file=sys.stderr)
        return ""

# ==========================================
# Graph Nodes
# ==========================================

def researcher_node(state: AgentState) -> AgentState:
    """
    Researcher Node: Ingests the query, crafts optimized retrieval parameters,
    queries local Chroma database context, and stores context in state.
    """
    prompt = state["prompt"]
    provider = state["provider"]
    api_key = state["api_key"]
    errors = state.get("errors", [])
    
    # 1. Expand the user query to build contextual search triggers
    try:
        llm = initialize_llm(provider, api_key, temperature=0.1)
        expansion_prompt = (
            f"You are the Researcher Agent of AegisCore. Given this search objective: '{prompt}', "
            f"formulate a single, optimized, multi-term query for matching semantic chunks inside a vector database. "
            f"Output only the optimized query terms. Do not include any greeting or introduction."
        )
        response = llm.invoke(expansion_prompt)
        optimized_query = str(response.content).strip()
    except Exception as e:
        # Safe recovery: fallback to original user prompt
        errors.append(f"Researcher Query Expansion Failed: {str(e)}")
        optimized_query = prompt
        
    # 2. Retrieve relevant document nodes
    context = query_vector_database(optimized_query)
    
    return {
        **state,
        "search_query": optimized_query,
        "raw_context": context,
        "current_step": "analyze",
        "errors": errors
    }

def analyst_node(state: AgentState) -> AgentState:
    """
    Analyst Node: Evaluates retrieved raw context relative to prompt,
    audits context for hallucinations, extracts structured Pydantic metrics,
    and crafts an exhaustive research synthesis report in Markdown.
    """
    prompt = state["prompt"]
    provider = state["provider"]
    api_key = state["api_key"]
    context = state["raw_context"]
    errors = state.get("errors", [])
    
    # Pre-check empty context to avoid hallucination triggers
    if not context.strip():
        context = "No indexed corpus documents were matching or found in ChromaDB vector repository."
        errors.append("No context matched search parameters; generating baseline report using general LLM weights.")
        
    # Initialize objects
    evaluation_data: Dict[str, Any] = {}
    synthesis_report = ""
    
    try:
        llm = initialize_llm(provider, api_key, temperature=0.1)
        
        # 1. Execute Structured Pydantic extraction
        structured_llm = llm.with_structured_output(AnalysisReportSchema)
        
        analysis_prompt = (
            f"You are the Analyst Agent of AegisCore.\n"
            f"Objective: {prompt}\n\n"
            f"Context Data:\n{context}\n\n"
            f"Perform a strict analysis on the provided context in relation to the objective. "
            f"Calculate the factuality index (0.0=hallucinated, 1.0=100% facts supported by context), "
            f"relevance score (0.0=unrelated, 1.0=fully matches objective), and identify the risk level "
            f"('LOW', 'MEDIUM', 'HIGH') with detailed rationales. Also, list 3-5 takeaways, and create "
            f"a set of trend labels and values that represent the statistical trajectory of variables in the data."
        )
        
        extracted_report: AnalysisReportSchema = structured_llm.invoke(analysis_prompt)
        evaluation_data = extracted_report.model_dump()
        
    except Exception as e:
        errors.append(f"Structured Metrics Extraction Failed: {str(e)}")
        # Safe defaults if structure fails to parse
        evaluation_data = {
            "relevance_score": 0.5,
            "factuality_score": 0.5,
            "risk_level": "MEDIUM",
            "risk_rationale": f"Structured parsing failed. Dynamic error capture: {str(e)}",
            "key_takeaways": ["Analysis completed using default parameters."],
            "trend_labels": ["Baseline"],
            "trend_values": [50.0]
        }
        
    try:
        # 2. Execute Rich Markdown Synthesis Report (using a higher temperature for natural language quality)
        synthesis_llm = initialize_llm(provider, api_key, temperature=0.3)
        
        synthesis_prompt = (
            f"You are the Lead Analyst Agent of AegisCore. Produce a highly premium, executive-grade research synthesis.\n"
            f"Target Objective: {prompt}\n\n"
            f"Retrieved Context:\n{context}\n\n"
            f"Structured Metrics Context:\n{evaluation_data}\n\n"
            f"Format a comprehensive Markdown output containing these exact structured sections:\n"
            f"# Executive Synthesis Report: [Objective Name]\n"
            f"## 1. Tactical Executive Summary\n"
            f"Provide a sleek, highly professional summary of the findings.\n"
            f"## 2. Granular Contextual Review\n"
            f"Review key items matching the original objectives. Cite specific segment elements cleanly.\n"
            f"## 3. Vulnerability & Risk Auditing\n"
            f"Justify the risk rating of {evaluation_data.get('risk_level')} based on: {evaluation_data.get('risk_rationale')}.\n"
            f"## 4. Operational Recommendations\n"
            f"Translate takeaways into strategic real-world solutions."
        )
        
        response = synthesis_llm.invoke(synthesis_prompt)
        synthesis_report = str(response.content).strip()
        
    except Exception as e:
        errors.append(f"Markdown Synthesis Generation Failed: {str(e)}")
        synthesis_report = (
            f"# Synthesis Generation Error\n"
            f"An error occurred while rendering the narrative markdown synthesis.\n"
            f"Error details: {str(e)}\n\n"
            f"### Extracted Summary Takeaways:\n" + 
            "\n".join([f"- {t}" for t in evaluation_data.get("key_takeaways", [])])
        )
        
    return {
        **state,
        "evaluation": evaluation_data,
        "final_synthesis": synthesis_report,
        "current_step": "done",
        "errors": errors
    }

# ==========================================
# State Graph Construction
# ==========================================

def build_aegis_workflow() -> Any:
    """
    Assembles the state graph flow with distinct nodes and conditional routing logic.
    """
    workflow = StateGraph(AgentState)
    
    # Register our core processing nodes
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("analyst", analyst_node)
    
    # Establish routing flow
    workflow.add_edge(START, "researcher")
    workflow.add_edge("researcher", "analyst")
    workflow.add_edge("analyst", END)
    
    # Compile workflow app
    return workflow.compile()
