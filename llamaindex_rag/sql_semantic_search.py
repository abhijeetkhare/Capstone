import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
from llama_index.core import SQLDatabase, Settings
from llama_index.core.objects import ObjectIndex, SQLTableNodeMapping, SQLTableSchema
from llama_index.core.query_engine import SQLTableRetrieverQueryEngine
from llama_index.core import VectorStoreIndex
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

# Load environment variables
load_dotenv()
if "GOOGLE_GENAI_USE_VERTEXAI" in os.environ:
    del os.environ["GOOGLE_GENAI_USE_VERTEXAI"]

# Configure Google GenAI LLM and GoogleGenAIEmbedding Model
google_api_key = os.environ.get("GOOGLE_API_KEY")
Settings.llm = GoogleGenAI(model="gemini-2.5-flash", api_key=google_api_key)
Settings.embed_model = GoogleGenAIEmbedding(api_key=google_api_key)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "telecom_ops.db")

def get_sql_query_engine():
    """
    Sets up the SQL Database connection and builds the semantic SQL table retriever query engine.
    """
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"SQLite database not found at {DB_PATH}. Please run init_db.py first.")
        
    engine = create_engine(f"sqlite:///{DB_PATH}")
    sql_database = SQLDatabase(engine)
    
    # Define table node mapping
    table_node_mapping = SQLTableNodeMapping(sql_database)
    
    # Define schema objects with detailed semantic contexts for ObjectIndex
    table_schemas = [
        SQLTableSchema(
            table_name="network_towers",
            context_str="Contains telecom tower inventory and metadata. Fields: tower_id, region, city, technology (LTE, 5G), status (OPERATIONAL, DEGRADED, OUTAGE, MAINTENANCE), capacity_subscribers, last_maintenance. Use this for tower location or technology status queries."
        ),
        SQLTableSchema(
            table_name="network_outages",
            context_str="Contains historical records of network outages. Fields: outage_id, region, tower_id, start_time, end_time, severity (CRITICAL, HIGH, MEDIUM, LOW), affected_customers, root_cause, incident_id. Use this for querying outage counts, severity, root causes, and affected customers."
        ),
        SQLTableSchema(
            table_name="tower_performance",
            context_str="Contains metrics on cell tower performance. Fields: record_id, tower_id, avg_latency_ms, packet_loss_pct, throughput_mbps, signal_strength_dbm, recorded_at. Use this to analyze average latency, packet loss, throughput, or signal strength."
        ),
        SQLTableSchema(
            table_name="customer_subscriptions",
            context_str="Contains customer subscription and plan details. Fields: customer_id, account_type (Consumer, Business, Enterprise), plan_name, data_limit_gb, monthly_fee, contract_end, region. Use this for plan details and billing plan names."
        )
    ]
    
    # Build ObjectIndex to semantically match table schemas
    obj_index = ObjectIndex.from_objects(
        table_schemas,
        table_node_mapping,
        VectorStoreIndex
    )
    
    # Create the SQL table retriever query engine
    query_engine = SQLTableRetrieverQueryEngine(
        sql_database=sql_database,
        table_retriever=obj_index.as_retriever(similarity_top_k=2),
        llm=Settings.llm
    )
    
    return query_engine

def query_analytics(question: str) -> str:
    """
    Answers natural language analytics queries using semantic SQL.
    """
    try:
        query_engine = get_sql_query_engine()
        response = query_engine.query(question)
        return str(response)
    except Exception as e:
        return f"Error executing semantic SQL query: {str(e)}"

if __name__ == "__main__":
    test_query = "Which region had the most CRITICAL network outages recently?"
    print(f"Query: {test_query}")
    print(f"Response: {query_analytics(test_query)}")
