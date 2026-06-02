import os
import sys
import httpx
import streamlit as st

# Add project root to path so we can import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchestration.graph import run_telecom_assistant

# Page Config
st.set_page_config(
    page_title="Prodapt AI Operations Center",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for Premium Aesthetics
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    .title-gradient {
        background: linear-gradient(135deg, #1e40af, #2563eb, #7c3aed);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.6rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.1rem;
    }
    
    .subtitle {
        text-align: center;
        color: #475569;
        font-size: 1.05rem;
        margin-bottom: 1.8rem;
        font-weight: 500;
    }
    
    .status-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
    }
    .status-ready { background-color: #dcfce7; color: #15803d; }
    .status-down { background-color: #fee2e2; color: #b91c1c; }
    .status-warning { background-color: #fef9c3; color: #a16207; }
    
    .chat-bubble {
        padding: 1.2rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    
    .sidebar-section {
        background-color: #f8fafc;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 1rem;
        border: 1px solid #e2e8f0;
    }
    
    .stButton>button {
        width: 100%;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- STATUS CHECKS -----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "telecom_ops.db")
VECTOR_INDEX_DIR = os.path.join(BASE_DIR, "data", "vector_index")

db_exists = os.path.exists(DB_PATH)
vector_exists = os.path.exists(VECTOR_INDEX_DIR)

# ADK services status checks
network_adk_running = False
billing_adk_running = False

remote_host = os.environ.get("REMOTE_AGENT_HOST", "localhost")

try:
    resp = httpx.get(f"http://{remote_host}:8001/.well-known/agent-card.json", timeout=1.0)
    if resp.status_code == 200:
        network_adk_running = True
except Exception:
    pass

try:
    resp = httpx.get(f"http://{remote_host}:8002/.well-known/agent-card.json", timeout=1.0)
    if resp.status_code == 200:
        billing_adk_running = True
except Exception:
    pass

# ----------------- SIDEBAR -----------------
st.sidebar.markdown("<h2 style='text-align: center; color: #1e40af;'>📡 Ops Hub</h2>", unsafe_allow_html=True)
st.sidebar.write("---")

# Database Status Section
st.sidebar.subheader("🗄️ SQLite Database Status")
if db_exists:
    st.sidebar.markdown('<span class="status-badge status-ready">Ready</span> `telecom_ops.db` loaded', unsafe_allow_html=True)
else:
    st.sidebar.markdown('<span class="status-badge status-down">Down</span> Database not found', unsafe_allow_html=True)

# Vector Index Status Section
st.sidebar.subheader("🧠 Vector RAG Status")
if vector_exists:
    st.sidebar.markdown('<span class="status-badge status-ready">Ready</span> persisted index found', unsafe_allow_html=True)
else:
    st.sidebar.markdown('<span class="status-badge status-warning">Not Built</span> index will build on first RAG query', unsafe_allow_html=True)

# ADK Network Status
st.sidebar.subheader("📡 ADK Microservices")
if network_adk_running:
    st.sidebar.markdown('<span class="status-badge status-ready">Running</span> Network Diagnostics (8001)', unsafe_allow_html=True)
else:
    st.sidebar.markdown('<span class="status-badge status-down">Down</span> Network Diagnostics (8001)', unsafe_allow_html=True)

if billing_adk_running:
    st.sidebar.markdown('<span class="status-badge status-ready">Running</span> Billing Resolution (8002)', unsafe_allow_html=True)
else:
    st.sidebar.markdown('<span class="status-badge status-down">Down</span> Billing Resolution (8002)', unsafe_allow_html=True)

st.sidebar.markdown("---")

# Framework Map
st.sidebar.subheader("🗺️ Framework Mapping")
framework_data = {
    "Capability": ["Policy & FAQs", "Network Analytics", "Tower Diagnostics", "Billing Resolution", "Supervisor Router", "Customer Letter"],
    "Framework": ["LlamaIndex RAG", "LlamaIndex SQL", "ADK port 8001", "ADK port 8002", "LangGraph", "CrewAI"]
}
st.sidebar.table(framework_data)

# Reset Conversation Button
st.sidebar.write("---")
if st.sidebar.button("🧹 Clear Chat History", type="secondary"):
    st.session_state.chat_messages = []
    st.session_state.langchain_history = []
    st.session_state.preset_query = None
    st.rerun()

# ----------------- MAIN AREA -----------------
st.markdown('<div class="title-gradient">Prodapt AI Operations Center</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Stateful Multi-Agent Chatbot powered by LangGraph, LlamaIndex, Google ADK & CrewAI</div>', unsafe_allow_html=True)

# Initialize Session States
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []  # List of {"role": "user"|"assistant", "content": str, "trace": list}
if "langchain_history" not in st.session_state:
    st.session_state.langchain_history = []  # BaseMessage langchain objects
if "preset_query" not in st.session_state:
    st.session_state.preset_query = None

# Preloaded / Demo Queries for ease of testing
if not st.session_state.chat_messages:
    st.markdown("### 💡 Quick Test Inquiries")
    st.write("Click a scenario below to start the conversational session with the multi-agent operations hub:")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🗺️ Western Europe Roaming (Scenario 1)"):
            st.session_state.preset_query = "What is Prodapt's roaming policy for Western Europe?"
            st.rerun()
    with col2:
        if st.button("📊 Outages Analytics (Scenario 2)"):
            st.session_state.preset_query = "Which region had the most CRITICAL network outages recently?"
            st.rerun()
    with col3:
        if st.button("⚡ Tower Diagnostics (Scenario 3)"):
            st.session_state.preset_query = "My 5G keeps dropping in Austin near tower TX-512. Please diagnose."
            st.rerun()
            
    col4, col5, _ = st.columns(3)
    with col4:
        if st.button("💵 Billing Dispute (Scenario 4)"):
            st.session_state.preset_query = "Customer CUST-10002 was charged twice for Unlimited Plus. Investigate and apply credit."
            st.rerun()
    with col5:
        if st.button("🔗 Outage + Credit (Scenario 5)"):
            st.session_state.preset_query = "We had a 6-hour outage in the Midwest. Am I eligible for an SLA credit and what does policy say?"
            st.rerun()
            
    st.write("---")

# Render Stateful Chat Log
for msg in st.session_state.chat_messages:
    with st.chat_message(msg["role"], avatar="👤" if msg["role"] == "user" else "📡"):
        st.markdown(msg["content"])
        if msg.get("trace"):
            # Collapsed execution traces for historical turns
            with st.expander("📊 Specialist Execution Trace", expanded=False):
                for idx, step in enumerate(msg["trace"]):
                    st.markdown(f"**Step {idx+1} — {step['worker']}** (✓ Completed)")
                    st.code(step["output"], language="text")

# Chat Input Handling
user_input = st.chat_input("Ask a question (e.g. check a cell tower status, dispute billing charges, or lookup SLA policy)...")

# Capture preset buttons
if st.session_state.preset_query:
    user_input = st.session_state.preset_query
    st.session_state.preset_query = None

if user_input:
    # 1. Error Handling Checks
    if not db_exists:
        st.error("SQLite database does not exist. Please initialize the database using init_db.py.")
    elif not network_adk_running or not billing_adk_running:
        st.error("One or more ADK agent services are not running. Please start the services on ports 8001 and 8002.")
    else:
        # Append User Message to State
        st.session_state.chat_messages.append({"role": "user", "content": user_input})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)
            
        # 2. Coordinate Specialists and Render AI Response
        with st.chat_message("assistant", avatar="📡"):
            with st.spinner("Supervisor router analyzing intent and coordinating specialists..."):
                try:
                    # Run LangGraph Orchestrator with the accumulated conversation history
                    results = run_telecom_assistant(user_input, st.session_state.langchain_history)
                    
                    final_response = results.get("final_response")
                    execution_trace = results.get("execution_trace", [])
                    
                    # Update langchain state history
                    st.session_state.langchain_history = results.get("history", [])
                    
                    # Render response letter
                    st.markdown(final_response)
                    
                    # Render expanded trace panel by default for the latest turn
                    if execution_trace:
                        with st.expander("📊 Specialist Execution Trace (Latest)", expanded=True):
                            st.write("The supervisor traversed the following execution path:")
                            for idx, step in enumerate(execution_trace):
                                st.markdown(f"**Step {idx+1} — {step['worker']}** (✓ Completed)")
                                st.code(step["output"], language="text")
                                
                    # Append AI Response to State
                    st.session_state.chat_messages.append({
                        "role": "assistant",
                        "content": final_response,
                        "trace": execution_trace
                    })
                    
                    # Rerun to refresh container state
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"An unexpected error occurred during execution: {str(e)}")
