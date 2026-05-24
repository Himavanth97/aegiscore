# 🛡️ AegisCore: Autonomous Multi-Agent Research & Data Synthesis Engine

AegisCore is a production-grade, recruiter-ready Generative AI showcase project demonstrating enterprise-level skills in **stateful multi-agent orchestration**, **local Agentic RAG indexing**, and **structured data synthesis dashboards**. 

Built with **LangGraph**, **LangChain**, **ChromaDB**, and **Streamlit**, it implements a resilient, decoupled state machine that coordinates a query-expanding Researcher Agent and an evaluation-auditing Analyst Agent to deliver structured insights and interactive charts.

---

## 🏗️ System Architecture Pipeline

AegisCore utilizes a stateful multi-agent system decoupled from runtime sessions, passing dynamic API secrets and credentials directly within the transactional graph state.

```
                  ┌──────────────────────────────────────────────┐
                  │          Streamlit Client Dashboard          │
                  └──────┬────────────────────────────────┬──────┘
                         │                                │
        1. Ingest Text & │                                │ 3. Submit Research
           Index Chunks  ▼                                ▼    Objective
                  ┌──────────────┐               ┌────────────────────────┐
                  │ Local Vector │               │  LangGraph Orchestration│
                  │   ChromaDB   │               └───────────┬────────────┘
                  └──────▲───────┘                           │
                         │                                   │ 4. Activate
        2. Query Context │                                   ▼
          Semantic Match │                        ┌───────────────────────┐
                         └────────────────────────┤   Researcher Agent    │
                                                  └──────────┬────────────┘
                                                             │
                                                             │ 5. Retrieve Context
                                                             ▼
                                                  ┌───────────────────────┐
                                                  │     Analyst Agent     │
                                                  └──────────┬────────────┘
                                                             │
                                        6. Output Pydantic   │ 7. Synthesis Markdown
                                           Strict Schema     ▼    Narrative Report
                                                  ┌───────────────────────┐
                                                  │   Interactive Plots   │
                                                  │ & Synthesis Dashboard │
                                                  └───────────────────────┘
```

### 1. Agentic RAG Pipeline
- **Local Embedding Vectorizer**: Employs `sentence-transformers/all-MiniLM-L6-v2` locally via HuggingFace Embeddings, enabling a completely free local index processing pipeline requiring zero API keys.
- **Recursive Character Chunking**: Partitions arbitrary user text or file uploads into 1000-character tokens with a 150-character overlapping window to retain context.
- **Vector Storage**: Persists data inside a local SQLite-backed ChromaDB directory, enabling rapid similarity searches.

### 2. Multi-Agent Orchestration Workflow
The core graph contains two stateful nodes operating on a shared, transactionally-isolated `AgentState`:
1. **Researcher Node**: Ingests user input objectives, translates them into optimized multi-term query arrays using LLM query expansion, and queries the local ChromaDB database, adding formatted sources and metadata directly into the state.
2. **Analyst Node**: Ingests the raw context, executes structured metric extraction via LangChain `with_structured_output` constrained to a Pydantic schema, conducts self-reflection checks to audit text factuality, and synthesizes a professional markdown report.

---

## 🛠️ Production Optimization Patterns

AegisCore showcases professional architecture principles to impress tech recruiters and enterprise engineering teams:

### 1. Structured Output Isolation
Rather than relying on loose JSON matching or regex parsers, AegisCore employs LangChain's native structured output interfaces tied to strict **Pydantic V2 models**. This ensures zero formatting failures and guarantees recruiters that the application is resilient against API variance.

### 2. Decoupled Secrets & Stateless Graph Architecture
Graph invocations are transactionally stateless. API keys, provider parameters, and prompt configurations are injected directly inside the `AgentState` on invoke. This avoids global thread-crossover bugs commonly found in multi-user Streamlit deployments.

### 3. Progressive Graceful Fallbacks
AegisCore features full exception boundary protections. If the vector store is empty, it falls back gracefully to a non-RAG run without crashing. If query expansion fails, it uses the baseline prompt. If structured extraction fails, it injects default metrics and logs warnings to an expandable UI diagnostics log.

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- Python 3.11+ installed.
- Streamlit and dependency tools on system.

### 2. Clone and Setup Environment
Navigate into the directory:
```bash
cd aegiscore
```

Create a virtual environment and activate it:
```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Create a `.env` file in the root directory to store your API keys:
```env
GEMINI_API_KEY="your-google-gemini-api-key-here"
OPENAI_API_KEY="your-openai-api-key-here"
```
*(Note: You can also enter API keys directly into the Streamlit Sidebar UI at runtime).*

### 3. Run the Application
Launch the local development server:
```bash
streamlit run app.py
```

The browser should automatically open the dashboard interface at: `http://localhost:8501`

---

## 📦 Directory Structure

```text
aegiscore/
├── requirements.txt   # Pinpoint version lock file
├── config.py          # Environment diagnostics & paths validation
├── agents.py          # State definitions, Pydantic schemas, & LangGraph workflow
├── app.py             # Streamlit visual interface & Plotly data charts
├── data/              # Storage directory
│   └── chroma_db/     # Local ChromaDB Vector indices
└── README.md          # Architectural showcase documentation
```

---

## 🧬 Repository Technical Standards
- **Strict Type Hinting**: Fully typed variables throughout files to ensure maximum code readability.
- **Micro-Animations**: Clean Streamlit loaders and step status widgets providing interactive user experiences.
- **Interactive Visualization**: Plots interactive radar and bar series matching current themes using Plotly Express.
