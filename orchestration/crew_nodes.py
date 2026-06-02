import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables
load_dotenv()
if "GOOGLE_GENAI_USE_VERTEXAI" in os.environ:
    del os.environ["GOOGLE_GENAI_USE_VERTEXAI"]

def run_comms_crew(query: str, context: str) -> str:
    """
    Kicks off a sequential CrewAI flow to draft and review the final response to the customer.
    """
    # Use Gemini LLM
    google_api_key = os.environ.get("GOOGLE_API_KEY")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=google_api_key, temperature=0.2)
    
    # 1. Communications Specialist
    specialist = Agent(
        role="Telecom Communications Specialist",
        goal="Draft a highly professional, polite, and empathetic customer response letter based on the investigation details.",
        backstory="""
        You are an expert customer communication writer at Prodapt. You excel at turning technical, complex
        engineering metrics and billing database logs into clear, customer-friendly, and professional letters.
        You ensure that customer issues are addressed with extreme care, clarity, and empathy.
        """,
        verbose=False,
        llm=llm
    )
    
    # 2. Quality Reviewer
    reviewer = Agent(
        role="Senior Quality Assurance and Compliance Reviewer",
        goal="Review the customer draft letter for strict accuracy, tone, compliance with policy, and ensure it lists all outcomes clearly. Output only the final approved letter.",
        backstory="""
        You are a meticulous auditor at Prodapt. Your job is to verify that the drafted customer communication
        contains no errors, matches the collected facts perfectly, adheres strictly to billing policies and SLA outage policies, and is beautifully
        formatted. You always ensure the tone is empathetic yet precise, and you output *only* the clean final text.
        """,
        verbose=False,
        llm=llm
    )
    
    # Task 1: Draft Response
    task_draft = Task(
        description=f"""
        Analyze the original customer query:
        "{query}"
        
        And the investigation facts collected by our systems/agents:
        ---
        {context}
        ---
        
        Write a professional customer response that:
        1. Acknowledges the customer's inquiry or concern with sincere empathy.
        2. Explains clearly what was found (e.g. outage facts, duplicate charge detection, tower diagnostics details).
        3. Explains the resolution actions taken (e.g. credit applied or pending approval, network diagnosis recommendations).
        4. Provides a polished, customer-ready signature.
        """,
        expected_output="A complete, professional customer letter draft.",
        agent=specialist
    )
    
    # Task 2: Review and Approve
    task_review = Task(
        description=f"""
        Review the drafted letter from the Telecom Communications Specialist for accuracy, policy alignment, and tone.
        Verify that it matches all operational data in the context:
        {context}
        
        Ensure there are no placeholders. Output the final letter in clean markdown format.
        DO NOT include any conversational text like "Here is the reviewed draft:" or other commentary before or after — only return the final customer letter.
        """,
        expected_output="The final polished and approved customer letter.",
        agent=reviewer
    )
    
    # Crew
    crew = Crew(
        agents=[specialist, reviewer],
        tasks=[task_draft, task_review],
        process=Process.sequential,
        verbose=False
    )
    
    result = crew.kickoff()
    return str(result)

if __name__ == "__main__":
    test_q = "My 5G is slow near Austin TX-512"
    test_c = "Tower TX-512 is OPERATIONAL. Avg latency: 18ms. Packet loss: 0.12%. Signal strength: -72 dBm. No outages."
    print("Testing CrewAI communication crew...")
    print(run_comms_crew(test_q, test_c))
