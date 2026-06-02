import os
import asyncio
import httpx
import nest_asyncio
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
from google.adk import Runner

# Ensure nest_asyncio is applied for environments with running loops (like Streamlit)
nest_asyncio.apply()

async def _query_remote_agent_async(message: str, port: int) -> str:
    """
    Asynchronously queries a remote ADK agent over A2A HTTP.
    """
    remote_host = os.environ.get("REMOTE_AGENT_HOST", "localhost")
    agent_card_url = f"http://{remote_host}:{port}/.well-known/agent-card.json"
    
    # Pre-flight check to see if port is alive
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.get(agent_card_url, timeout=3.0)
            if resp.status_code != 200:
                return f"Error: Remote agent A2A service at port {port} returned status {resp.status_code}."
        except Exception:
            return f"Error: ADK Agent service on port {port} is not running. Please start it from a separate terminal."
            
    try:
        from google.adk.sessions.in_memory_session_service import InMemorySessionService
        from google.genai import types

        # Define the remote agent client pointing to the card URL
        remote_agent = RemoteA2aAgent(
            name=f"remote_agent_{port}",
            agent_card=agent_card_url
        )
        
        # Instantiate the ADK runner with InMemorySessionService
        session_service = InMemorySessionService()
        runner = Runner(
            agent=remote_agent,
            app_name=f"remote_agent_app_{port}",
            session_service=session_service,
            auto_create_session=True
        )
        final_text = ""
        
        # Construct content object for the message
        new_message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=message)]
        )
        
        # Execute the agent and collect final response
        async for event in runner.run_async(
            new_message=new_message,
            user_id="telecom_staff",
            session_id=f"telecom_session_{port}"
        ):
            if event.is_final_response():
                if event.content and event.content.parts:
                    # Collect text parts
                    part_text = event.content.parts[0].text
                    final_text += part_text
                    
        if not final_text:
            return "No output was returned from the remote ADK agent."
            
        return final_text
    except Exception as e:
        return f"Error executing remote A2A query on port {port}: {str(e)}"

def query_remote_agent(message: str, port: int) -> str:
    """
    Synchronous entry point that wraps the async remote A2A runner.
    """
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
    return loop.run_until_complete(_query_remote_agent_async(message, port))

if __name__ == "__main__":
    # Test stub
    print("Testing remote agent querying (will fail if port 8001 is down):")
    res = query_remote_agent("Hello", 8001)
    print(f"Result: {res}")
