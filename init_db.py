import os
import sqlite3

def init_database():
    db_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(db_dir, exist_ok=True)
    
    db_path = os.path.join(db_dir, "telecom_ops.db")
    print(f"Connecting to database at {db_path}...")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Run schema
    schema_path = os.path.join(os.path.dirname(__file__), "sql", "01_schema.sql")
    print(f"Reading schema from {schema_path}...")
    with open(schema_path, "r", encoding="utf-8") as f:
        schema_sql = f.read()
    
    print("Executing schema...")
    cursor.executescript(schema_sql)
    
    # Run seed data
    seed_path = os.path.join(os.path.dirname(__file__), "sql", "02_seed_data.sql")
    print(f"Reading seed data from {seed_path}...")
    with open(seed_path, "r", encoding="utf-8") as f:
        seed_sql = f.read()
        
    print("Executing seed data...")
    cursor.executescript(seed_sql)
    
    conn.commit()
    conn.close()
    print("Database successfully initialized!")

if __name__ == "__main__":
    init_database()
