import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os
from db_utils import init_db, insert_transaction, clear_transactions

def generate_financial_data(num_days=365):
    """Generates synthetic banking transaction data and seeds the SQLite DB."""
    
    # Initialize the absolute database schema and clear any old csvs data
    print("Initialize SQL database...")
    init_db()
    clear_transactions()
    
    start_date = datetime.now() - timedelta(days=num_days)
    dates = [start_date + timedelta(days=i) for i in range(num_days)]
    
    transactions = []
    
    # Categories and typical ranges (min, max)
    income_categories = [('Salary', 4000, 6000), ('Freelance', 500, 2000)]
    expense_categories = [
        ('Rent/Mortgage', -2500, -1500),
        ('Groceries', -150, -50),
        ('Dining Out', -100, -20),
        ('Utilities', -300, -100),
        ('Transport', -60, -20),
        ('Entertainment', -150, -30),
        ('Subscriptions', -50, -10)
    ]
    
    # Generate bi-weekly salary
    for i in range(0, num_days, 14):
        date = start_date + timedelta(days=i)
        cat, min_val, max_val = income_categories[0]
        amount = round(random.uniform(min_val, max_val), 2)
        transactions.append({'Date': date, 'Amount': amount, 'Category': cat, 'Type': 'Income', 'Description': 'Employer Direct Deposit'})

    # Generate random daily expenses
    for date in dates:
        # 1-3 transactions per day
        num_transactions = random.randint(1, 4)
        for _ in range(num_transactions):
            cat, min_val, max_val = random.choice(expense_categories)
            amount = round(random.uniform(min_val, max_val), 2)
            
            description = f"POS Debit - {cat} Vendor"
            if cat == 'Rent/Mortgage' and date.day != 1:
               continue # Rent only on the 1st
            
            transactions.append({'Date': date, 'Amount': amount, 'Category': cat, 'Type': 'Expense', 'Description': description})

    # Introduce some anomalies (fraudulent or unusual large purchases)
    anomaly_dates = random.sample(dates, 5)
    for adate in anomaly_dates:
         transactions.append({'Date': adate, 'Amount': -round(random.uniform(3000, 8000), 2), 'Category': 'Unknown/Anomaly', 'Type': 'Expense', 'Description': 'Unrecognized Large Charge'})

    # Sort all transactions chronologically before inserting them
    df = pd.DataFrame(transactions)
    df = df.sort_values(by='Date').reset_index(drop=True)
    
    # Insert chronologically into DB
    print("Writing transactions into SQLite database...")
    for index, row in df.iterrows():
         # Convert datetime to string for sqlite
         date_str = row['Date'].strftime('%Y-%m-%d %H:%M:%S')
         insert_transaction(date_str, row['Amount'], row['Category'], row['Type'], row['Description'])
         
    return len(df)

if __name__ == "__main__":
    import sys
    # Add parents to path to find db_utils
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    print("Generating synthetic financial data...")
    count = generate_financial_data(num_days=365)
    print(f"Generated and seeded {count} transactions into SQLite database.")
