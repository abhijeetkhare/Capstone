import os
import sqlite3
import json
import asyncio
from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.a2a.utils.agent_to_a2a import to_a2a

# Load environment variables
load_dotenv()

# Database path (relative to the project root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.join(BASE_DIR, "data", "telecom_ops.db")

async def check_tower_status(tower_id: str) -> str:
    """
    Checks the status and performance metrics of a specific network tower, including any open incident tickets.
    
    Args:
        tower_id (str): The ID of the tower (e.g., 'TX-512', 'MW-115').
    """
    if not os.path.exists(DB_PATH):
        return f"Database not found at {DB_PATH}. Please run init_db.py."
        
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT t.tower_id, t.region, t.city, t.technology, t.status, t.capacity_subscribers,
               p.avg_latency_ms, p.packet_loss_pct, p.throughput_mbps, p.signal_strength_dbm
        FROM network_towers t
        LEFT JOIN tower_performance p ON t.tower_id = p.tower_id
        WHERE t.tower_id = ?
    ''', (tower_id,))
    row = cursor.fetchone()
    
    if not row:
        conn.close()
        return f"Tower {tower_id} not found in the database."
        
    cursor.execute('''
        SELECT incident_id, severity, status, description, eta_hours, opened_at
        FROM open_incidents
        WHERE tower_id = ? AND status != 'RESOLVED'
    ''', (tower_id,))
    incidents = cursor.fetchall()
    conn.close()
    
    res = {
        "tower_id": row[0],
        "region": row[1],
        "city": row[2],
        "technology": row[3],
        "status": row[4],
        "capacity_subscribers": row[5],
        "performance": {
            "avg_latency_ms": row[6],
            "packet_loss_pct": row[7],
            "throughput_mbps": row[8],
            "signal_strength_dbm": row[9]
        },
        "open_incidents": []
    }
    
    for inc in incidents:
        res["open_incidents"].append({
            "incident_id": inc[0],
            "severity": inc[1],
            "status": inc[2],
            "description": inc[3],
            "eta_hours": inc[4],
            "opened_at": inc[5]
        })
        
    return json.dumps(res, indent=2)

async def run_connectivity_diagnostics(tower_id: str, symptom: str) -> str:
    """
    Diagnoses connectivity problems for a specific tower and symptom, returning recommendations.
    
    Args:
        tower_id (str): The ID of the tower (e.g., 'TX-512', 'MW-115').
        symptom (str): The reported customer symptom (e.g., 'slow speed', 'dropping calls').
    """
    if not os.path.exists(DB_PATH):
        return f"Database not found at {DB_PATH}."
        
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT t.status, p.avg_latency_ms, p.packet_loss_pct, p.signal_strength_dbm
        FROM network_towers t
        LEFT JOIN tower_performance p ON t.tower_id = p.tower_id
        WHERE t.tower_id = ?
    ''', (tower_id,))
    row = cursor.fetchone()
    
    if not row:
        conn.close()
        return f"Cannot run diagnostics: Tower {tower_id} not found."
        
    status, latency, packet_loss, signal = row
    
    cursor.execute('''
        SELECT incident_id, description, eta_hours
        FROM open_incidents
        WHERE tower_id = ? AND status != 'RESOLVED'
    ''', (tower_id,))
    incidents = cursor.fetchall()
    conn.close()
    
    recommendation = []
    
    if status == 'OUTAGE':
        recommendation.append(f"CRITICAL outage on Tower {tower_id}.")
        if incidents:
            inc = incidents[0]
            recommendation.append(f"There is an active NOC incident: {inc[0]} ({inc[1]}). ETA: {inc[2]} hours.")
        else:
            recommendation.append("No active NOC ticket found. Recommended action: Dispatch a field team immediately.")
    elif status == 'DEGRADED' or (packet_loss and packet_loss > 1.0) or (latency and latency > 60.0):
        recommendation.append(f"Tower {tower_id} is operating in a DEGRADED state.")
        if packet_loss and packet_loss > 1.0:
            recommendation.append(f"High packet loss detected ({packet_loss}%). This indicates backhaul congestion or antenna alignment issues.")
        if latency and latency > 60.0:
            recommendation.append(f"High packet latency detected ({latency} ms). Check routing path degradation.")
        if incidents:
            recommendation.append(f"Open incident logged: {incidents[0][0]} - {incidents[0][1]}.")
    else:
        recommendation.append(f"Tower {tower_id} is reporting OPERATIONAL status with normal metrics.")
        if signal and signal < -90:
            recommendation.append(f"Low signal strength detected ({signal} dBm). The customer's symptom '{symptom}' may be due to indoor building penetration. Recommend enabling Wi-Fi Calling.")
        else:
            recommendation.append(f"Signal strength is healthy ({signal} dBm). The customer's symptom '{symptom}' may be device-specific. Recommend device restart or checking SIM card.")
            
    return "\n".join(recommendation)

async def get_regional_network_summary(region: str) -> str:
    """
    Aggregates tower inventory status and returns a summary for a specific region.
    
    Args:
        region (str): The region to summarize (e.g., 'Southwest', 'Midwest', 'Northeast', 'West', 'Southeast').
    """
    if not os.path.exists(DB_PATH):
        return f"Database not found at {DB_PATH}."
        
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT status, COUNT(*)
        FROM network_towers
        WHERE region = ?
        GROUP BY status
    ''', (region,))
    rows = cursor.fetchall()
    conn.close()
    
    if not rows:
        return f"No network tower records found for region: {region}."
        
    summary = {r[0]: r[1] for r in rows}
    return json.dumps({
        "region": region,
        "status_distribution": summary
    }, indent=2)

# Create Google ADK LlmAgent
agent = LlmAgent(
    name="network_diagnostics",
    model="gemini-2.5-flash",
    instruction="""
    You are a Network Operations Center (NOC) diagnostics expert at Prodapt.
    Your job is to assist with diagnosing cell tower issues and answering network status queries.
    Use the provided tools to query status, run connectivity diagnostics, or get regional summaries.
    Always query the SQLite database via tools — never invent or hard-code status details.
    Be technical, accurate, and concise.
    """,
    tools=[check_tower_status, run_connectivity_diagnostics, get_regional_network_summary]
)

# Convert to A2A Starlette/FastAPI application
a2a_app = to_a2a(agent, port=8001)

if __name__ == "__main__":
    import uvicorn
    print("Starting Network Diagnostics ADK agent on port 8001...")
    bind_host = os.environ.get("AGENT_BIND_HOST", "0.0.0.0")
    uvicorn.run("agent:a2a_app", host=bind_host, port=8001, reload=False)
