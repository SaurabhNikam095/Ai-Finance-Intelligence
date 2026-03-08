import sqlite3
import pandas as pd
import os

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "finance_data.db")

def get_connection():
    """Returns a connection to the SQLite database."""
    # Ensure directory exists
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return sqlite3.connect(DB_PATH)

def init_db():
    """Initializes the database schema if it doesn't exist."""
    print(f"Initializing database at: {DB_PATH}")
    conn = get_connection()
    cursor = conn.cursor()
    
    # Create transactions table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date DATE NOT NULL,
            amount REAL NOT NULL,
            category TEXT NOT NULL,
            type TEXT NOT NULL,
            description TEXT
        )
    ''')

    # Create budgets table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS budgets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            monthly_limit REAL NOT NULL,
            month_year TEXT NOT NULL,
            UNIQUE(category, month_year)
        )
    ''')
    
    conn.commit()
    conn.close()
    print("Database initialized successfully.")

def get_all_transactions():
    """Fetches all transactions and returns them as a Pandas DataFrame."""
    conn = get_connection()
    # Read using pandas
    query = "SELECT * FROM transactions ORDER BY date ASC"
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    if not df.empty:
        # Convert date string back to datetime object
        df['Date'] = pd.to_datetime(df['date'])
        
        # Rename columns to match existing ML app expectations exactly
        df = df.rename(columns={
            'amount': 'Amount', 
            'category': 'Category', 
            'type': 'Type', 
            'description': 'Description'
        })
        
        # Recreate the cumulative balance column 
        # (Balance was $5000 initially before transactions)
        df['Balance'] = 5000 + df['Amount'].cumsum()
        
    return df

def insert_transaction(date, amount, category, t_type, description):
    """Inserts a single transaction into the database."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO transactions (date, amount, category, type, description)
        VALUES (?, ?, ?, ?, ?)
    ''', (date, amount, category, t_type, description))
    conn.commit()
    conn.close()

def clear_transactions():
    """Wipes the transactions table (used for resetting synthetic data)."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM transactions")
    # Reset auto-increment counter
    cursor.execute("DELETE FROM sqlite_sequence WHERE name='transactions'")
    conn.commit()
    conn.close()

def set_budget(category, limit, month_year):
    """Inserts or updates a monthly budget limit for a category."""
    conn = get_connection()
    cursor = conn.cursor()
    # Using REPLACE to handle the UNIQUE constraint (Insert or Update)
    cursor.execute('''
        INSERT OR REPLACE INTO budgets (id, category, monthly_limit, month_year)
        VALUES ((SELECT id FROM budgets WHERE category = ? AND month_year = ?), ?, ?, ?)
    ''', (category, month_year, category, limit, month_year))
    conn.commit()
    conn.close()

def get_budgets(month_year):
    """Retrieves all budgets for a given month_year (e.g., '2023-10'). Returns a DataFrame."""
    conn = get_connection()
    query = "SELECT category, monthly_limit FROM budgets WHERE month_year = ?"
    df = pd.read_sql_query(query, conn, params=(month_year,))
    conn.close()
    return df

if __name__ == "__main__":
    init_db()
