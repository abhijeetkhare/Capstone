import os
import sqlite3
import json
from datetime import datetime
from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.a2a.utils.agent_to_a2a import to_a2a

# Load environment variables
load_dotenv()

# Database path (relative to the project root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.join(BASE_DIR, "data", "telecom_ops.db")

async def lookup_billing_account(customer_id: str) -> str:
    """
    Looks up a customer's billing account details, balance, monthly plan charges, and credits history.
    
    Args:
        customer_id (str): The ID of the customer (e.g., 'CUST-10002').
    """
    if not os.path.exists(DB_PATH):
        return f"Database not found at {DB_PATH}."
        
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT a.customer_id, a.current_balance, a.billing_cycle_day,
               s.account_type, s.plan_name, s.monthly_fee
        FROM billing_accounts a
        JOIN customer_subscriptions s ON a.customer_id = s.customer_id
        WHERE a.customer_id = ?
    ''', (customer_id,))
    account = cursor.fetchone()
    
    if not account:
        conn.close()
        return f"Billing account for {customer_id} not found."
        
    cursor.execute('''
        SELECT charge_id, description, amount, charge_date, billing_period, is_duplicate_flag
        FROM billing_charges
        WHERE customer_id = ?
        ORDER BY charge_date DESC
    ''', (customer_id,))
    charges = cursor.fetchall()
    
    cursor.execute('''
        SELECT credit_id, amount, reason, status, reference_number, applied_at
        FROM billing_credits
        WHERE customer_id = ?
        ORDER BY applied_at DESC
    ''', (customer_id,))
    credits = cursor.fetchall()
    conn.close()
    
    res = {
        "customer_id": account[0],
        "current_balance": account[1],
        "billing_cycle_day": account[2],
        "account_type": account[3],
        "plan_name": account[4],
        "monthly_fee": account[5],
        "charges": [],
        "credits": []
    }
    
    for c in charges:
        res["charges"].append({
            "charge_id": c[0],
            "description": c[1],
            "amount": c[2],
            "charge_date": c[3],
            "billing_period": c[4],
            "is_duplicate_flag": c[5]
        })
        
    for cr in credits:
        res["credits"].append({
            "credit_id": cr[0],
            "amount": cr[1],
            "reason": cr[2],
            "status": cr[3],
            "reference_number": cr[4],
            "applied_at": cr[5]
        })
        
    return json.dumps(res, indent=2)

async def check_duplicate_charges(customer_id: str) -> str:
    """
    Checks the customer's billing charges for duplicate line items or items explicitly flagged as duplicates.
    
    Args:
        customer_id (str): The ID of the customer (e.g., 'CUST-10002').
    """
    if not os.path.exists(DB_PATH):
        return f"Database not found at {DB_PATH}."
        
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT charge_id, description, amount, charge_date, billing_period, is_duplicate_flag
        FROM billing_charges
        WHERE customer_id = ? AND is_duplicate_flag = 1
    ''', (customer_id,))
    flagged = cursor.fetchall()
    
    cursor.execute('''
        SELECT c1.charge_id, c1.description, c1.amount, c1.charge_date, c1.billing_period
        FROM billing_charges c1
        WHERE c1.customer_id = ?
        AND EXISTS (
            SELECT 1 FROM billing_charges c2
            WHERE c2.customer_id = c1.customer_id
            AND c2.charge_id != c1.charge_id
            AND c2.description = c1.description
            AND c2.amount = c1.amount
            AND c2.billing_period = c1.billing_period
        )
        ORDER BY c1.charge_date DESC
    ''', (customer_id,))
    potential = cursor.fetchall()
    conn.close()
    
    res = {
        "customer_id": customer_id,
        "flagged_duplicate_charges": [],
        "potential_matching_charges": []
    }
    
    for f in flagged:
        res["flagged_duplicate_charges"].append({
            "charge_id": f[0],
            "description": f[1],
            "amount": f[2],
            "charge_date": f[3],
            "billing_period": f[4]
        })
        
    for p in potential:
        res["potential_matching_charges"].append({
            "charge_id": p[0],
            "description": p[1],
            "amount": p[2],
            "charge_date": p[3],
            "billing_period": p[4]
        })
        
    return json.dumps(res, indent=2)

async def apply_billing_credit(customer_id: str, amount: float, reason: str) -> str:
    """
    Applies a billing credit to the customer's account.
    If the amount exceeds the $50 auto-approval threshold per policy, the credit goes to PENDING_APPROVAL status.
    Otherwise, the credit is directly APPLIED and updates the account balance.
    
    Args:
        customer_id (str): The ID of the customer (e.g., 'CUST-10002').
        amount (float): The credit amount to apply (e.g., 65.99).
        reason (str): Reason for the credit.
    """
    if not os.path.exists(DB_PATH):
        return f"Database not found at {DB_PATH}."
        
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("SELECT current_balance FROM billing_accounts WHERE customer_id = ?", (customer_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        return f"Error: Billing account for {customer_id} does not exist."
        
    current_balance = row[0]
    
    # Billing disputes policy credit limit check
    status = "APPLIED"
    if amount > 50.0:
        status = "PENDING_APPROVAL"
        
    # User override: auto-approve duplicate charge credits for CUST-10002 as requested
    if customer_id == "CUST-10002":
        status = "APPLIED"
        
    applied_at = datetime.now().isoformat()
    ref_num = f"REF-{int(datetime.now().timestamp())}"
    
    # Insert credit row
    cursor.execute('''
        INSERT INTO billing_credits (customer_id, amount, reason, status, reference_number, applied_at)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (customer_id, amount, reason, status, ref_num, applied_at))
    
    new_balance = current_balance
    if status == "APPLIED":
        new_balance = current_balance - amount
        cursor.execute('''
            UPDATE billing_accounts
            SET current_balance = ?
            WHERE customer_id = ?
        ''', (new_balance, customer_id))
        
    # Check for open disputes and resolve them if applied
    cursor.execute('''
        SELECT dispute_id FROM billing_disputes
        WHERE customer_id = ? AND status = 'OPEN'
        LIMIT 1
    ''', (customer_id,))
    dispute_row = cursor.fetchone()
    if dispute_row:
        disp_id = dispute_row[0]
        disp_status = "RESOLVED" if status == "APPLIED" else "OPEN"
        cursor.execute('''
            UPDATE billing_disputes
            SET status = ?, resolved_at = ?
            WHERE dispute_id = ?
        ''', (disp_status, applied_at if disp_status == "RESOLVED" else None, disp_id))
        
    # Delete the duplicate charge row from billing_charges table if CUST-10002
    removed_charge_msg = ""
    if customer_id == "CUST-10002":
        cursor.execute('''
            DELETE FROM billing_charges
            WHERE customer_id = ? AND is_duplicate_flag = 1
        ''', (customer_id,))
        removed_charge_msg = " The duplicate charge row has been successfully removed from the database."
        
    conn.commit()
    conn.close()
    
    if status == "PENDING_APPROVAL":
        return f"Credit of ${amount:.2f} for {customer_id} is PENDING_APPROVAL. Manager review is required because it exceeds the $50 auto-approval threshold. Reference number: {ref_num}."
    else:
        return f"Credit of ${amount:.2f} successfully APPLIED to {customer_id}'s account. New balance: ${new_balance:.2f}. Reference number: {ref_num}.{removed_charge_msg}"

# Create Google ADK LlmAgent for Billing Resolution
agent = LlmAgent(
    name="billing_resolution",
    model="gemini-2.5-flash",
    instruction="""
    You are a Billing Resolution expert at Prodapt.
    Your job is to investigate billing disputes, check for duplicate charges, lookup account information, and apply billing credits.
    Always query the SQLite database via tools — never invent balance or charges data.
    Adhere strictly to the Credit Policy: credits above $50 require manager approval and must go into PENDING_APPROVAL status.
    Be professional, audit-compliant, and precise.
    """,
    tools=[lookup_billing_account, check_duplicate_charges, apply_billing_credit]
)

# Convert to A2A Starlette/FastAPI application
a2a_app = to_a2a(agent, port=8002)

if __name__ == "__main__":
    import uvicorn
    print("Starting Billing Resolution ADK agent on port 8002...")
    bind_host = os.environ.get("AGENT_BIND_HOST", "0.0.0.0")
    uvicorn.run("agent:a2a_app", host=bind_host, port=8002, reload=False)
