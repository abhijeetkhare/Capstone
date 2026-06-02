import os
import sys
# Add project root folder dynamically to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from typing import Literal, Dict, Any, List
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END

# Import AgentState schema
from orchestration.state import AgentState

# Import retrieval functions
from llamaindex_rag.document_rag import query_policy
from llamaindex_rag.sql_semantic_search import query_analytics

# Import ADK remote client and CrewAI communications
from orchestration.adk_remote_client import query_remote_agent
from orchestration.crew_nodes import run_comms_crew

# Load environment variables
load_dotenv()
if "GOOGLE_GENAI_USE_VERTEXAI" in os.environ:
    del os.environ["GOOGLE_GENAI_USE_VERTEXAI"]

# Structured output schema for the supervisor routing choice
class RouterOutput(BaseModel):
    next: Literal["PolicyRAG", "NetworkAnalytics", "NetworkDiagnosticsADK", "BillingResolutionADK", "CustomerCommsCrew", "FINISH"] = Field(
        description="Select the next specialist worker to invoke, or CustomerCommsCrew for final drafting, or FINISH if complete."
    )

def supervisor_node(state: AgentState):
    """
    LLM supervisor router that decides the next step based on state history and collected context.
    """
    trace = state.get("execution_trace", [])
    executed_workers = [t["worker"] for t in trace]
    
    system_prompt = f"""
    You are the Supervisor Router for the Prodapt AI Operations Center.
    Your task is to analyze the user's query and the current state of execution, and choose the next node to run.
    
    The available workers are:
    - PolicyRAG: For general telecom policy lookup, rules, FAQs (roaming zones, travel passes, upgrade timelines, SLA uptime thresholds, cancellation details).
    - NetworkAnalytics: For querying database aggregates and statistics across multiple towers or historical outages (e.g. region with most outages, latency average across region, top N towers).
    - NetworkDiagnosticsADK: For diagnosing a specific tower's operational status, performance metrics, or checking active incidents on a tower ID (e.g. tower 'TX-512' or 'MW-115').
    - BillingResolutionADK: For looking up billing balance, checking duplicate charges, and applying credits for a customer ID (e.g. customer 'CUST-10002').
    - CustomerCommsCrew: The Sequential CrewAI worker. ALWAYS route here to compose the final customer letter after you have collected all necessary facts and diagnostics.
    - FINISH: Stop execution. Choose FINISH ONLY if the CustomerCommsCrew has already run and produced the final response.
    
    CRITICAL ROUTING RULES:
    1. Review what has already been executed: {executed_workers}.
    2. If you need policy facts (e.g. international rates in Europe, travel pass activation, SLA outage requirements) and PolicyRAG has not run, route to PolicyRAG.
    3. If the query asks for regional network statistics, severity of outages, or trends across towers, and NetworkAnalytics has not run, route to NetworkAnalytics.
    4. If the query involves a specific tower ID (e.g., TX-512) and NetworkDiagnosticsADK has not run, route to NetworkDiagnosticsADK.
    5. If the query involves a customer ID (e.g., CUST-10002) and billing dispute/credit, and BillingResolutionADK has not run, route to BillingResolutionADK.
    6. If you have gathered all necessary information from the specialists (or if no databases/specialists are needed) and CustomerCommsCrew has not run, you MUST route to CustomerCommsCrew.
    7. If CustomerCommsCrew has already run, select FINISH.
    
    Original Query: "{state['user_query']}"
    Accumulated Facts: {state.get('agent_context', 'No context gathered yet.')}
    Executed Trace: {executed_workers}
    """
    
    # Use Gemini LLM with the provided Google API Key
    google_api_key = os.environ.get("GOOGLE_API_KEY")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=google_api_key, temperature=0.0)
    structured_llm = llm.with_structured_output(RouterOutput)
    
    # Let the supervisor see the full message history so it understands context/pronouns in follow-up queries
    response = structured_llm.invoke([
        SystemMessage(content=system_prompt),
    ] + list(state["messages"]))
    
    return {"next": response.next}

def policy_rag_node(state: AgentState):
    """
    Invokes LlamaIndex Vector Store index to answer policy questions.
    """
    query = state["user_query"]
    output = query_policy(query)
    
    context_update = f"\n[Policy & FAQ Retrieval]:\n{output}\n"
    new_context = state.get("agent_context", "") + context_update
    
    trace_item = {"worker": "PolicyRAG", "output": output[:500]}
    new_trace = state.get("execution_trace", []) + [trace_item]
    
    return {
        "agent_context": new_context,
        "execution_trace": new_trace
    }

def network_analytics_node(state: AgentState):
    """
    Invokes LlamaIndex SQL query engine for database aggregates.
    """
    query = state["user_query"]
    output = query_analytics(query)
    
    context_update = f"\n[Network Analytics Database Query]:\n{output}\n"
    new_context = state.get("agent_context", "") + context_update
    
    trace_item = {"worker": "NetworkAnalytics", "output": output[:500]}
    new_trace = state.get("execution_trace", []) + [trace_item]
    
    return {
        "agent_context": new_context,
        "execution_trace": new_trace
    }

def network_diagnostics_node(state: AgentState):
    """
    Invokes remote Network Diagnostics ADK agent on port 8001.
    """
    query = state["user_query"]
    output = query_remote_agent(query, port=8001)
    
    context_update = f"\n[Network Diagnostics Agent]:\n{output}\n"
    new_context = state.get("agent_context", "") + context_update
    
    trace_item = {"worker": "NetworkDiagnosticsADK", "output": output[:500]}
    new_trace = state.get("execution_trace", []) + [trace_item]
    
    return {
        "agent_context": new_context,
        "execution_trace": new_trace
    }

def billing_resolution_node(state: AgentState):
    """
    Invokes remote Billing Resolution ADK agent on port 8002.
    """
    query = state["user_query"]
    output = query_remote_agent(query, port=8002)
    
    context_update = f"\n[Billing Resolution Agent]:\n{output}\n"
    new_context = state.get("agent_context", "") + context_update
    
    trace_item = {"worker": "BillingResolutionADK", "output": output[:500]}
    new_trace = state.get("execution_trace", []) + [trace_item]
    
    return {
        "agent_context": new_context,
        "execution_trace": new_trace
    }

def customer_comms_node(state: AgentState):
    """
    Invokes sequential CrewAI to polish response to a customer-ready letter.
    """
    query = state["user_query"]
    context = state.get("agent_context", "No context gathered.")
    
    # Format the conversation history to help CrewAI understand the context of the letter
    chat_history_str = ""
    messages = state.get("messages", [])
    if len(messages) > 1:
        chat_history_str = "\n[Recent Chat History]:\n"
        for msg in messages[:-1]:
            role = "Customer" if msg.__class__.__name__ == "HumanMessage" else "Assistant"
            chat_history_str += f"- {role}: {msg.content}\n"
            
    augmented_context = context + chat_history_str
    output = run_comms_crew(query, augmented_context)
    
    trace_item = {"worker": "CustomerCommsCrew", "output": output[:500]}
    new_trace = state.get("execution_trace", []) + [trace_item]
    
    return {
        "final_response": output,
        "execution_trace": new_trace
    }

# Wire the graph
def routing_edge(state: AgentState):
    next_node = state["next"]
    if next_node == "FINISH":
        return END
    return next_node

workflow = StateGraph(AgentState)

# Add all nodes
workflow.add_node("supervisor", supervisor_node)
workflow.add_node("PolicyRAG", policy_rag_node)
workflow.add_node("NetworkAnalytics", network_analytics_node)
workflow.add_node("NetworkDiagnosticsADK", network_diagnostics_node)
workflow.add_node("BillingResolutionADK", billing_resolution_node)
workflow.add_node("CustomerCommsCrew", customer_comms_node)

# Set start node
workflow.set_entry_point("supervisor")

# Connect nodes back to the supervisor
workflow.add_edge("PolicyRAG", "supervisor")
workflow.add_edge("NetworkAnalytics", "supervisor")
workflow.add_edge("NetworkDiagnosticsADK", "supervisor")
workflow.add_edge("BillingResolutionADK", "supervisor")
workflow.add_edge("CustomerCommsCrew", "supervisor")

# Configure conditional supervisor routing
workflow.add_conditional_edges(
    "supervisor",
    routing_edge,
    {
        "PolicyRAG": "PolicyRAG",
        "NetworkAnalytics": "NetworkAnalytics",
        "NetworkDiagnosticsADK": "NetworkDiagnosticsADK",
        "BillingResolutionADK": "BillingResolutionADK",
        "CustomerCommsCrew": "CustomerCommsCrew",
        END: END
    }
)

# Compile the graph
compiled_graph = workflow.compile()

def run_telecom_assistant(query: str, history: List[Any] = None) -> Dict[str, Any]:
    """
    Runs the agent orchestration graph for the given query and returns execution results.
    Supports full conversation history for multi-turn chatbot.
    """
    if history is None:
        history = []
        
    # Append the new human message to history
    new_msg = HumanMessage(content=query)
    messages = history + [new_msg]
    
    initial_state = {
        "messages": messages,
        "user_query": query,
        "agent_context": "",
        "execution_trace": [],
        "final_response": "",
        "next": "supervisor"
    }
    
    result = compiled_graph.invoke(initial_state)
    
    # Append the AI's response to the history list
    final_resp = result.get("final_response", "Sorry, no response was generated.")
    from langchain_core.messages import AIMessage
    updated_history = messages + [AIMessage(content=final_resp)]
    
    return {
        "final_response": final_resp,
        "execution_trace": result.get("execution_trace", []),
        "agent_context": result.get("agent_context", ""),
        "history": updated_history
    }

if __name__ == "__main__":
    # Local dry-run test
    test_query = "What is Prodapt's roaming policy for Western Europe?"
    print(f"Executing: {test_query}")
    output = run_telecom_assistant(test_query)
    print("\n--- FINAL ANSWER ---")
    print(output["final_response"])
    print("\n--- TRACE ---")
    print(output["execution_trace"])
