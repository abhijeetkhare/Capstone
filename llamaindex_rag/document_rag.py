import os
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, load_index_from_storage, Settings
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
DOCS_DIR = os.path.join(BASE_DIR, "data", "documents")
PERSIST_DIR = os.path.join(BASE_DIR, "data", "vector_index")

def get_policy_index():
    """
    Loads the vector index from storage if it exists, otherwise builds it from raw policy files.
    """
    docstore_path = os.path.join(PERSIST_DIR, "docstore.json")
    if not os.path.exists(docstore_path):
        print(f"Persisted index not found at {docstore_path}. Building from scratch...")
        os.makedirs(PERSIST_DIR, exist_ok=True)
        
        # Load the policy documents
        if not os.path.exists(DOCS_DIR):
            raise FileNotFoundError(f"Documents directory not found at {DOCS_DIR}")
            
        reader = SimpleDirectoryReader(DOCS_DIR)
        documents = reader.load_data()
        
        # Build vector index
        index = VectorStoreIndex.from_documents(documents)
        
        # Persist storage
        index.storage_context.persist(persist_dir=PERSIST_DIR)
        print("Vector index built and persisted successfully.")
    else:
        # Load from disk
        storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
        index = load_index_from_storage(storage_context)
        print("Vector index loaded from disk.")
        
    return index

def query_policy(question: str) -> str:
    """
    Queries the policy document store.
    """
    try:
        index = get_policy_index()
        query_engine = index.as_query_engine(similarity_top_k=3)
        response = query_engine.query(question)
        return str(response)
    except Exception as e:
        return f"Error querying policy RAG: {str(e)}"

if __name__ == "__main__":
    test_query = "What is the roaming policy for Western Europe?"
    print(f"Query: {test_query}")
    print(f"Response: {query_policy(test_query)}")
