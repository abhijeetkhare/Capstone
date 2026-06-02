from typing import TypedDict, Annotated, Sequence, List, Dict, Any
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    """
    State representing the context of our telecom operations agent center.
    """
    # Conversation history
    messages: Annotated[Sequence[BaseMessage], add_messages]
    
    # Supervisor routing choice (PolicyRAG, NetworkAnalytics, NetworkDiagnosticsADK, BillingResolutionADK, CustomerCommsCrew, FINISH)
    next: str
    
    # The original customer query
    user_query: str
    
    # Accumulated factual context from the specialist workers
    agent_context: str
    
    # Traced sequence of executed workers: [{"worker": "WorkerName", "output": "Truncated worker response"}]
    execution_trace: List[Dict[str, str]]
    
    # Final response from the CustomerCommsCrew
    final_response: str
