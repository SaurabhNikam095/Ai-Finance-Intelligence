import pandas as pd
import datetime
from dateutil.relativedelta import relativedelta

class InsightsEngine:
    def __init__(self, df):
        """
        Initializes the Insights Engine with a raw DataFrame from the SQLite database.
        Must contain 'Date', 'Amount', 'Category', 'Type'.
        """
        # Ensure we only work on copies
        self.df = df.copy()
        if not self.df.empty:
             self.df['Date'] = pd.to_datetime(self.df['Date'])
             # Ensure index is numerical for easier filtering logic
             self.df = self.df.sort_values(by='Date').reset_index(drop=True)
             
    def generate_insights(self):
        """
        Main runner: computes categorical spending variances and generates text advice.
        Returns a list of dictionaries with { 'type': 'success'|'warning'|'info', 'message': str }
        """
        ins = []
        if self.df.empty:
            ins.append({'type': 'info', 'message': "Not enough data to generate insights yet."})
            return ins
            
        today = datetime.date.today()
        # Find start of current month and last month
        start_of_current_month = today.replace(day=1)
        start_of_last_month = (start_of_current_month - relativedelta(months=1))
        
        # 1. Filter DataFrames for Current and Last Month
        # We convert pandas timestamp to python dates for comparison
        current_month_data = self.df[self.df['Date'].dt.date >= start_of_current_month]
        last_month_data = self.df[(self.df['Date'].dt.date >= start_of_last_month) & (self.df['Date'].dt.date < start_of_current_month)]
        
        # 2. Extract ONLY Expenses
        current_expenses = current_month_data[current_month_data['Type'] == 'Expense']
        last_expenses = last_month_data[last_month_data['Type'] == 'Expense']
        
        # 3. Calculate Aggregates
        total_curr_exp = abs(current_expenses['Amount'].sum())
        total_last_exp = abs(last_expenses['Amount'].sum())

        # Global Spending Insight
        if total_curr_exp > 0 and total_last_exp > 0:
             variance = ((total_curr_exp - total_last_exp) / total_last_exp) * 100
             if variance > 15:
                  ins.append({'type': 'warning', 'message': f"⚠️ **High Spend Alert:** Your overall spending this month (${total_curr_exp:.0f}) is tracking **{variance:.1f}% higher** than last month."})
             elif variance < -10:
                   ins.append({'type': 'success', 'message': f"🏆 **Great Savings:** You have spent **{abs(variance):.1f}% less** so far this month compared to last month."})

        # 4. Categorical Breakdown Insights
        cat_curr = current_expenses.groupby('Category')['Amount'].sum().abs()
        cat_last = last_expenses.groupby('Category')['Amount'].sum().abs()
        
        # Find extreme categorical changes
        for category in cat_curr.index:
             if category in cat_last.index:
                 curr_val = cat_curr[category]
                 last_val = cat_last[category]
                 
                 # Only alert on categories we actually spent a decent amount on (e.g. over $50)
                 if curr_val > 50 or last_val > 50:
                     cat_var = ((curr_val - last_val) / last_val) * 100
                     if cat_var > 30:
                          ins.append({'type': 'warning', 'message': f"🚨 You have spent **{cat_var:.1f}% more** on **{category}** this month compared to last month. Consider reviewing these charges."})
                     elif cat_var < -20:
                          ins.append({'type': 'success', 'message': f"💡 Savings unlocked: Your **{category}** expenses decreased by **{abs(cat_var):.1f}%** from last month's baseline!"})

        # Provide a general info fallback if no strict rules triggered
        if len(ins) == 0:
            ins.append({'type': 'info', 'message': "Your spending is closely matching your historical month-over-month averages. Keep it up!"})
            
        return ins
