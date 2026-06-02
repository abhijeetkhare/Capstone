# Implementation Plan - Prodapt AI Operations Center

This document outlines the detailed design and implementation plan to build the **Prodapt AI Operations Center**. The system leverages a **LangGraph** supervisor router, **LlamaIndex** RAG and Semantic SQL query engine, **Google ADK** (Agent-to-Agent) microservices, and a **CrewAI** sequential communication crew. The front-end will be a rich **Streamlit** dashboard with a live system check sidebar and a detailed Agent Execution Trace panel.

---

## User Review Required

> [!IMPORTANT]
> **API Key and Env Configuration:** The `.env` file already contains keys. We must preserve them and not overwrite existing variables when setting up the database.
> **Package Installation:** The environment lacks the core libraries (`langgraph`, `llama-index`, `google-adk`, `crewai`, `streamlit`). We will create a requirements list and install them in the active environment.
> **Local Embedding Choice:** The spec recommends HuggingFace `all-MiniLM-L6-v2` for the vector search. If the local compilation of `sentence-transformers` is slow or hits conflicts, we will fall back to OpenAI Embeddings (`text-embedding-3-small`) to ensure speed and robustness, but will attempt the local HuggingFace first.

## Open Questions

> [!NOTE]
> None at this stage. The specification is extremely detailed and provides clear boundaries for each framework's role (e.g., LlamaIndex for RAG and semantic SQL retrieval only; ADK agents for stateful SQL tool execution; LangGraph for multi-agent routing; CrewAI for final customer communications).

---

## Proposed Changes

We will group our files logically by components following the requested structure.

### 1. Database Initialization

#### [NEW] [init_db.py](file:///f:/capstone-project/init_db.py)
A helper script to automatically create `data/telecom_ops.db` and execute the provided `sql/01_schema.sql` and `sql/02_seed_data.sql` scripts.

### 2. Knowledge Retrieval (LlamaIndex)

#### [NEW] [document_rag.py](file:///f:/capstone-project/llamaindex_rag/document_rag.py)
- Loads all 6 TXT documents from `data/documents/` using `SimpleDirectoryReader`.
- Builds a `VectorStoreIndex` using the HuggingFace `all-MiniLM-L6-v2` embedding model (or OpenAI embeddings fallback).
- Persists the vector storage context to `data/vector_index/`.
- Exposes `query_policy(question: str) -> str` which reads the index as a standard query engine and returns a grounded answer.

#### [NEW] [sql_semantic_search.py](file:///f:/capstone-project/llamaindex_rag/sql_semantic_search.py)
- Connects to `data/telecom_ops.db` via `SQLDatabase`.
- Creates schema definitions and context strings for the 4 core tables: `network_outages`, `network_towers`, `tower_performance`, and `customer_subscriptions`.
- Uses an `ObjectIndex` to match natural language queries to the appropriate tables and invokes `SQLTableRetrieverQueryEngine` to generate and run SQL.
- Exposes `query_analytics(question: str) -> str`.

### 3. Specialist Agent Microservices (Google ADK A2A)

#### [NEW] [agent.py (Network Diagnostics)](file:///f:/capstone-project/adk-services/network_diagnostics/agent.py)
- Implements a Google ADK agent with a system prompt detailing its role as a NOC network diagnostics expert.
- Implements three async tools using SQLite connections:
  - `check_tower_status(tower_id)`: Fetches operational status, signal strength, latency, and matching open incidents.
  - `run_connectivity_diagnostics(tower_id, symptom)`: Runs checks against performance metrics and returns diagnostic recommendations.
  - `get_regional_network_summary(region)`: Aggregates tower counts and status distributions by region.
- Exposes the agent via A2A protocol on port `8001` using `to_a2a` and `uvicorn`.

#### [NEW] [agent.py (Billing Resolution)](file:///f:/capstone-project/adk-services/billing_resolution/agent.py)
- Implements a Google ADK agent with system prompt focusing on billing billing disputes, charge lookups, and credit rules.
- Implements three async tools using SQLite:
  - `lookup_billing_account(customer_id)`: Checks balance, monthly fee, and active plan details.
  - `check_duplicate_charges(customer_id)`: Retrieves charges, highlighting those with `is_duplicate_flag = 1`.
  - `apply_billing_credit(customer_id, amount, reason)`: Inserts a credit in `billing_credits` and updates `current_balance` in `billing_accounts`. 
  - **Business logic:** If `amount > 50`, inserts as `'PENDING_APPROVAL'` status; otherwise applies it directly as `'APPLIED'`.
- Exposes the agent via A2A on port `8002`.

### 4. Orchestration & Coordination (LangGraph & CrewAI)

#### [NEW] [state.py](file:///f:/capstone-project/orchestration/state.py)
Defines the Pydantic/TypedDict `AgentState` schema:
- `messages`: List of messages (conversation history).
- `next`: The next node to call (supervisor selection).
- `user_query`: Original user query string.
- `agent_context`: Accumulation string containing outputs of all specialists.
- `execution_trace`: List of dictionaries of past steps for the Streamlit UI trace: `{"worker": str, "output": str}`.

#### [NEW] [adk_remote_client.py](file:///f:/capstone-project/orchestration/adk_remote_client.py)
- Connects to the ports `8001` and `8002` remote services via `RemoteA2aAgent`.
- Exposes async/sync wrappers to query remote ADK services inside the LangGraph worker nodes. Handles connection errors gracefully.

#### [NEW] [crew_nodes.py](file:///f:/capstone-project/orchestration/crew_nodes.py)
- Implements CrewAI sequential flow with two agents:
  - **Communications Specialist:** Drafts a response from the initial query and specialist findings (`agent_context`).
  - **Quality Reviewer:** Reviews tone, formatting, and compliance, producing a clean, ready-to-send final letter.
- Exposes `run_comms_crew(query: str, context: str) -> str`.

#### [NEW] [graph.py](file:///f:/capstone-project/orchestration/graph.py)
- Implements the `supervisor` node using `ChatOpenAI` and structured output to choose between `PolicyRAG`, `NetworkAnalytics`, `NetworkDiagnosticsADK`, `BillingResolutionADK`, `CustomerCommsCrew`, or `FINISH`.
- Implements worker nodes that invoke their respective logic (LlamaIndex, Remote ADK, CrewAI), append their outcomes to `agent_context` and `execution_trace`, and route back to the supervisor.
- Compiles the LangGraph state machine.

### 5. Streamlit User Interface

#### [NEW] [app.py](file:///f:/capstone-project/ui/app.py)
- **Sidebar:** 
  - Status indicators for DB existence, Vector index generation, and A2A service availability on ports `8001` and `8002` (via HTTP checks).
  - Framework cheat sheet and start-up CLI commands.
- **Main Area:**
  - Premium title and caption.
  - Multi-line inquiry text box.
  - Submit button with spinner.
  - Prominent Final Customer Response panel.
  - **Agent Execution Trace** (expanded by default) rendering the ordered path taken through the graph, indicating worker names and truncated outputs.

---

## Verification Plan

### Automated / Manual Test Scenarios

We will test the five key scenarios described in the specification to verify correct multi-agent routing and execution:

1. **Scenario 1 - Policy / FAQ:**
   - Query: `"What is Prodapt's roaming policy for Western Europe?"`
   - Verified path: `Supervisor -> PolicyRAG -> Supervisor -> CustomerCommsCrew -> FINISH`.
   
2. **Scenario 2 - Network Analytics:**
   - Query: `"Which region had the most CRITICAL network outages recently?"`
   - Verified path: `Supervisor -> NetworkAnalytics -> Supervisor -> CustomerCommsCrew -> FINISH`.

3. **Scenario 3 - Network Diagnostics:**
   - Query: `"My 5G keeps dropping in Austin near tower TX-512. Please diagnose."`
   - Verified path: `Supervisor -> NetworkDiagnosticsADK -> Supervisor -> CustomerCommsCrew -> FINISH`.

4. **Scenario 4 - Billing Dispute:**
   - Query: `"Customer CUST-10002 was charged twice for Unlimited Plus. Investigate and apply credit."`
   - Verified path: `Supervisor -> BillingResolutionADK -> Supervisor -> CustomerCommsCrew -> FINISH`.
   - SQLite check: Verify `billing_credits` gets a row with amount `$65.99` and status `PENDING_APPROVAL` (since it exceeds the $50 threshold).

5. **Scenario 5 - Combined Multi-Worker Flow:**
   - Query: `"We had a 6-hour outage in the Midwest. Am I eligible for an SLA credit and what does policy say?"`
   - Verified path: `Supervisor -> NetworkAnalytics -> Supervisor -> PolicyRAG -> Supervisor -> CustomerCommsCrew -> FINISH`.
