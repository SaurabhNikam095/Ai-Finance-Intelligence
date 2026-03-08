import streamlit as st
import pandas as pd
import os
import datetime
from ml_engine.anomaly_detection import AnomalyDetector
from ml_engine.forecasting import FinancialForecaster
from ml_engine.insights import InsightsEngine
import components.charts as viz
from db_utils import get_all_transactions, insert_transaction, set_budget, get_budgets
import json

try:
    from google import genai
    from google.genai import types
    from PIL import Image
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

# Must be the first Streamlit command
st.set_page_config(
    page_title="AI Financial Intelligence",
    page_icon="🤖",
    layout="wide",
)

# Load custom CSS for Industry-Level Premium UI
st.markdown("""
<style>
    /* Import modern Google font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main Background & Text */
    .stApp {
        background-color: #0E1117; /* Deep, professional dark theme */
        color: #E0E6ED;
    }

    /* Headers */
    h1, h2, h3 {
        font-weight: 600 !important;
        background: -webkit-linear-gradient(45deg, #00F0FF, #0080FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding-bottom: 10px;
    }
    
    h3, h4 {
        background: none;
        -webkit-text-fill-color: #E0E6ED;
        color: #E0E6ED !important;
    }

    /* Top-Level Metric Cards (Glassmorphism) */
    div[data-testid="metric-container"] {
        background: rgba(30, 41, 59, 0.6);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 20px 24px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    div[data-testid="metric-container"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 25px rgba(0, 240, 255, 0.15);
        border: 1px solid rgba(0, 240, 255, 0.3);
    }

    /* Metric Values & Labels */
    div[data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-weight: 600 !important;
        font-size: 2rem !important;
    }
    div[data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
        font-size: 0.95rem !important;
        font-weight: 500 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 8px;
    }

    /* Dataframes/Tables styling */
    .stDataFrame, .stTable {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.05);
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #CBD5E1 !important; /* Grey background */
        border-right: 1px solid rgba(0, 0, 0, 0.1) !important;
        padding-top: 2rem;
    }
    
    /* Ensure text inside sidebar is dark so it's readable on light background */
    section[data-testid="stSidebar"] * {
        color: #0E1117 !important;
    }
    
    /* Style inputs specific to sidebar so they show up dark on light */
    section[data-testid="stSidebar"] input,
    section[data-testid="stSidebar"] .stSelectbox div {
        background-color: #FFFFFF !important;
        color: #0E1117 !important;
        border-color: rgba(0, 0, 0, 0.2) !important;
    }
    
    /* Force sidebar headers to be dark and override the neon background-clip */
    section[data-testid="stSidebar"] h1, 
    section[data-testid="stSidebar"] h2, 
    section[data-testid="stSidebar"] h3 {
        background: none !important;
        -webkit-text-fill-color: #0E1117 !important;
        color: #0E1117 !important;
    }

    /* Generic Expanders / Accordions */
    .streamlit-expanderHeader {
        background-color: rgba(30, 41, 59, 0.4) !important;
        border-radius: 8px;
        font-weight: 500;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #0080FF 0%, #00F0FF 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: opacity 0.2s;
        width: 100%;
    }
    .stButton>button:hover {
        opacity: 0.9;
        box-shadow: 0 0 15px rgba(0, 240, 255, 0.4);
    }
    
    /* Input Fields */
    .stTextInput>div>div>input, .stNumberInput>div>div>input {
        background-color: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.1);
        color: white;
        border-radius: 6px;
    }
    
    /* Form Background */
    div[data-testid="stForm"] {
        background: rgba(30, 41, 59, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 20px;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent;
        padding-bottom: 5px;
        border-bottom: 2px solid rgba(255,255,255,0.05);
    }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(30, 41, 59, 0.3);
        border-radius: 8px 8px 0 0;
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-bottom: none;
        color: #94A3B8;
        font-weight: 500;
        padding: 10px 20px;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(0, 128, 255, 0.1) !important;
        color: #00F0FF !important;
        border-top: 2px solid #00F0FF !important;
    }
</style>
""", unsafe_allow_html=True)

# Remove @st.cache_data to ensure the app fetches the freshest DB entries on every reload
def load_data():
    """Load transaction data securely from the SQLite database."""
    return get_all_transactions()

def render_add_transaction_form():
    """Sidebar form to manually add transactions into SQLite."""
    st.sidebar.header("➕ Add Transaction")
    
    with st.sidebar.form("add_txn_form"):
        date = st.date_input("Date", datetime.date.today())
        
        type_choice = st.selectbox("Type", ["Expense", "Income"])
        
        # Dynamic categories based on type
        if type_choice == "Expense":
             categories = ["Groceries", "Dining Out", "Rent/Mortgage", "Utilities", "Transport", "Entertainment", "Subscriptions"]
        else:
             categories = ["Salary", "Freelance", "Investment"]
             
        category = st.selectbox("Category", categories)
        
        # Auto-handle negative amounts for expenses
        amount_input = st.number_input("Amount ($)", min_value=0.01, step=10.0)
        
        description = st.text_input("Description/Vendor")
        
        submitted = st.form_submit_button("Save Transaction")
        if submitted:
             final_amount = amount_input
             if type_choice == "Expense":
                  final_amount = -abs(amount_input)
                  
             date_str = date.strftime('%Y-%m-%d %H:%M:%S')
             
             try:
                 insert_transaction(date_str, final_amount, category, type_choice, description)
                 st.sidebar.success("✅ Transaction Added!")
                 return True # signal a refresh
             except Exception as e:
                 st.sidebar.error(f"Error saving to DB: {e}")
                 return False
    return False

def render_ai_receipt_scanner():
    """Sidebar form to upload and scan receipts using Gemini Vision."""
    st.sidebar.header("📸 AI Receipt Scanner")
    st.sidebar.markdown("Upload a receipt or invoice to extract details.")
    
    if not HAS_GENAI:
        st.sidebar.warning("Gemini AI is not configured or missing packages.")
        return False
        
    api_key = None
    try:
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        pass
    if not api_key:
        api_key = os.environ.get("GEMINI_API_KEY")
        
    if not api_key:
        st.sidebar.warning("GEMINI_API_KEY missing for scanner.")
        return False

    uploaded_file = st.sidebar.file_uploader("Upload Image", type=['png', 'jpg', 'jpeg'])
    
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file)
            st.sidebar.image(image, caption="Uploaded Receipt", use_container_width=True)
            
            if st.sidebar.button("✨ Scan Receipt with AI"):
                with st.sidebar.spinner("Analyzing Receipt..."):
                    client = genai.Client(api_key=api_key)
                    
                    prompt = '''
                    You are an expert financial data extractor. Analyze this receipt/invoice.
                    Extract the following information and return ONLY a valid JSON object.
                    Do not add any markdown formatting, backticks, or other text outside the JSON.
                    
                    Required JSON format:
                    {
                        "Date": "YYYY-MM-DD",
                        "Amount": 123.45,
                        "Vendor": "Name of the store or vendor",
                        "Category": "One of: Groceries, Dining Out, Rent/Mortgage, Utilities, Transport, Entertainment, Subscriptions, Salary, Freelance, Investment, Other",
                        "Type": "Expense"
                    }
                    
                    If a field cannot be found, use null or a reasonable guess. Amount must be a positive float. Type is almost always Expense for receipts.
                    '''
                    
                    response = client.models.generate_content(
                        model='gemini-2.5-flash',
                        contents=[image, prompt]
                    )
                    
                    text = response.text.strip()
                    if text.startswith("```json"): text = text[7:]
                    elif text.startswith("```"): text = text[3:]
                    if text.endswith("```"): text = text[:-3]
                        
                    parsed_data = json.loads(text.strip())
                    st.session_state.scanned_receipt = parsed_data
                    
        except Exception as e:
            st.sidebar.error(f"Error processing image: {e}")
            
    if "scanned_receipt" in st.session_state:
        st.sidebar.markdown("### 📋 Confirm Details")
        data = st.session_state.scanned_receipt
        with st.sidebar.form("confirm_scanned_txn"):
            try:
                parsed_date = pd.to_datetime(data.get("Date")).date()
            except:
                parsed_date = datetime.date.today()
                
            c_date = st.date_input("Date", value=parsed_date, key="scan_date")
            c_type = st.selectbox("Type", ["Expense", "Income"], index=0 if data.get("Type", "Expense") == "Expense" else 1, key="scan_type")
            
            categories = ["Groceries", "Dining Out", "Rent/Mortgage", "Utilities", "Transport", "Entertainment", "Subscriptions", "Salary", "Freelance", "Investment", "Other"]
            cat_val = data.get("Category", "Other")
            if cat_val not in categories: cat_val = "Other"
            
            c_cat = st.selectbox("Category", categories, index=categories.index(cat_val), key="scan_cat")
            
            try:
                amt = float(data.get("Amount", 0.0))
            except:
                amt = 0.0
            
            c_amount = st.number_input("Amount ($)", value=amt, min_value=0.0, step=1.0, key="scan_amount")
            c_desc = st.text_input("Description/Vendor", value=data.get("Vendor", ""), key="scan_desc")
            
            col1, col2 = st.columns(2)
            with col1:
                if st.form_submit_button("Save"):
                    final_amount = -abs(c_amount) if c_type == "Expense" else c_amount
                    date_str = c_date.strftime('%Y-%m-%d %H:%M:%S')
                    try:
                        insert_transaction(date_str, final_amount, c_cat, c_type, c_desc)
                        st.sidebar.success("✅ Saved!")
                        del st.session_state.scanned_receipt
                        return True # Trigger refresh
                    except Exception as e:
                        st.sidebar.error(f"DB Error: {e}")
            with col2:
                if st.form_submit_button("Cancel"):
                    del st.session_state.scanned_receipt
                    st.rerun()
                    
    return False

def render_filters_and_export(df):
    """Renders the global data filters and the Export Report button in the sidebar."""
    st.sidebar.header("🎛️ AI Global Filters")
    
    # 1. Date Range Filter
    min_date = df['Date'].min().date() if not df.empty else datetime.date.today()
    max_date = df['Date'].max().date() if not df.empty else datetime.date.today()
    
    date_range = st.sidebar.date_input(
        "Select Data Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    # Handle case where user hasn't selected the end date yet
    if len(date_range) == 2:
         start_date, end_date = date_range
    else:
         start_date = date_range[0]
         end_date = max_date
         
    # 2. Category Filter
    all_categories = ["All"] + list(df['Category'].unique())
    selected_category = st.sidebar.selectbox("Filter by Category", all_categories)
    
    # Apply Filters
    mask = (df['Date'].dt.date >= start_date) & (df['Date'].dt.date <= end_date)
    filtered_df = df.loc[mask]
    
    if selected_category != "All":
        filtered_df = filtered_df[filtered_df['Category'] == selected_category]
        
    st.sidebar.divider()
    
    # 3. Export Report Module
    st.sidebar.header("📥 Export Intelligence")
    st.sidebar.markdown("Download the currently filtered dataset as a CSV report.")
    
    csv_data = filtered_df.to_csv(index=False).encode('utf-8')
    st.sidebar.download_button(
        label="Download AI Report (CSV)",
        data=csv_data,
        file_name=f"finance_ai_report_{datetime.date.today()}.csv",
        mime="text/csv",
    )
    
    return filtered_df

def render_budgeting_tab(df):
    """Renders the UI for managing and tracking budgets."""
    st.header("🎯 Budgeting & Predictive Tracking")
    st.markdown("Set monthly limits for your categories and let AI predict if you will stay on track.")
    
    # 1. Budget Setting Form
    with st.expander("➕ Set or Update a Monthly Budget", expanded=False):
         with st.form("budget_form"):
             col_b1, col_b2 = st.columns(2)
             
             # Get expense categories currently in the data or some defaults
             expense_categories = ["Groceries", "Dining Out", "Rent/Mortgage", "Utilities", "Transport", "Entertainment", "Subscriptions"]
             if not df.empty:
                  # Try to get actual distinct expense categories
                  actual_expenses = df[df['Type'] == 'Expense']['Category'].unique()
                  if len(actual_expenses) > 0:
                      expense_categories = list(set(expense_categories + list(actual_expenses)))
             
             with col_b1:
                 b_category = st.selectbox("Category to Budget", expense_categories)
             with col_b2:
                 b_limit = st.number_input("Monthly Limit ($)", min_value=10.0, step=50.0, value=500.0)
                 
             b_submit = st.form_submit_button("Save Budget")
             if b_submit:
                 current_month_str = datetime.date.today().strftime('%Y-%m')
                 try:
                     set_budget(b_category, b_limit, current_month_str)
                     st.success(f"✅ Budget for {b_category} set to ${b_limit:,.2f} for {current_month_str}.")
                 except Exception as e:
                     st.error(f"Error saving budget: {e}")
                     
    st.divider()
    
    # 2. Predictive Tracking Dashboard
    current_date = datetime.date.today()
    current_month_str = current_date.strftime('%Y-%m')
    
    # Fetch budgets for this month
    budgets_df = get_budgets(current_month_str)
    
    if budgets_df.empty:
         st.info("No budgets set for this month yet. Use the form above to get started!")
         return
         
    # Filter transaction data to current month expenses
    df_current_month = df[(df['Date'].dt.year == current_date.year) & 
                          (df['Date'].dt.month == current_date.month) &
                          (df['Type'] == 'Expense')]
                          
    # Calculate days
    # (Simplified: assumes tracking starts from day 1 of current month)
    import calendar
    days_in_month = calendar.monthrange(current_date.year, current_date.month)[1]
    day_of_month = current_date.day
    
    st.subheader(f"Tracker for {current_date.strftime('%B %Y')}")
    st.caption(f"Day {day_of_month} of {days_in_month}")
    
    # Display each budget
    for _, row in budgets_df.iterrows():
         cat = row['category']
         limit = row['monthly_limit']
         
         # Actual spent (Expenses are negative in DB, so we use abs())
         spent = abs(df_current_month[df_current_month['Category'] == cat]['Amount'].sum())
         
         # Velocity (Avg spend per day)
         velocity = spent / day_of_month if day_of_month > 0 else 0
         
         # AI Prediction (Projected EOM Spend)
         projected = velocity * days_in_month
         
         # Layout
         st.markdown(f"#### {cat} *(Budget: ${limit:,.2f})*")
         
         col_metrics, col_visual = st.columns([1, 2])
         
         with col_metrics:
              st.metric("Spent So Far", f"${spent:,.2f}")
              delta_val = limit - projected
              if delta_val >= 0:
                   st.metric("AI Projected End of Month", f"${projected:,.2f}", delta=f"Safe by ${delta_val:,.2f}")
              else:
                   st.metric("AI Projected End of Month", f"${projected:,.2f}", delta=f"Over by ${abs(delta_val):,.2f}", delta_color="inverse")
                   
         with col_visual:
              # Calculate percentage for progress bar (cap at 100% for the Streamlit widget)
              pct_spent = min(spent / limit, 1.0) if limit > 0 else 1.0
              
              # Color logic based on projection
              if spent >= limit:
                  st.error(f"⚠️ Limit Exceeded! You have spent ${spent:,.2f} of your ${limit:,.2f} budget.")
              elif projected > limit:
                  st.warning(f"🚨 Projection Warning: At your current spending rate, you will exceed this budget by the end of the month.")
              else:
                  st.success(f"✅ On Track.")
                  
              st.progress(pct_spent)
              
         st.markdown("---")

def main():
    st.title("🤖 AI Personal Finance Intelligence")
    st.markdown("Unlock predictive insights, detect anomalies, and forecast your cash flow. **(Powered by SQLite)**")

    form_refreshed = render_add_transaction_form()
    st.sidebar.divider()
    scan_refreshed = render_ai_receipt_scanner()
    
    if form_refreshed or scan_refreshed:
         st.rerun() # Refresh the page completely so data is fetched immediately

    with st.spinner('Loading Financial Data from Database...'):
        raw_df = load_data()

    if raw_df.empty:
        st.warning("No transactions found in the database. Please generate synthetic data or add one manually.")
        return
        
    # --- PHASE 4: Apply Global Filters ---
    st.sidebar.divider()
    df = render_filters_and_export(raw_df)

    if df.empty:
         st.error("No data available for the selected filters.")
         return

    # Basic Preprocessing for Metrics
    current_balance = df['Balance'].iloc[-1]
    
    # Calculate YTD by filtering to current year
    current_year = datetime.date.today().year
    df_ytd = df[df['Date'].dt.year == current_year]
    
    total_income = df_ytd[df_ytd['Type'] == 'Income']['Amount'].sum()
    total_expenses = df_ytd[df_ytd['Type'] == 'Expense']['Amount'].sum()

    # --- ML Processing ---
    # 1. Anomaly Detection based on ALL fetched db data
    detector = AnomalyDetector(contamination=0.02)
    df_analyzed = detector.fit_predict(df.copy())
    anomalies = df_analyzed[df_analyzed['Is_Anomaly'] == True]

    # 2. Forecasting
    forecaster = FinancialForecaster(forecast_periods=30)
    forecast_df = forecaster.forecast_balance(df)

    # 3. AI Insights
    insights_engine = InsightsEngine(df)
    generated_insights = insights_engine.generate_insights()

    # --- UI Layout ---
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Financial Overview", 
        "🚨 Anomaly Detection", 
        "🧠 Intelligence Hub", 
        "🎯 Budgeting",
        "💬 AI Assistant"
    ])

    # --- TAB 1: Overview ---
    with tab1:
        st.header("Executive Summary")
        col1, col2, col3 = st.columns(3)
        with col1:
             st.metric("Current Balance", f"${current_balance:,.2f}", delta=None)
        with col2:
             st.metric(f"Total Income ({current_year})", f"${total_income:,.2f}", delta="Active Data", delta_color="normal")
        with col3:
             st.metric(f"Total Expenses ({current_year})", f"${abs(total_expenses):,.2f}", delta="Active Data", delta_color="inverse")
        
        st.divider()
        col_c1, col_c2 = st.columns([2, 1])
        with col_c1:
            st.plotly_chart(viz.plot_cashflow(df), use_container_width=True)
        with col_c2:
            st.plotly_chart(viz.plot_expenses_by_category(df), use_container_width=True)
        
        st.subheader("Recent Database Activity")
        # Ensure we drop internal sqlite ID if it exists for cleaner view
        view_df = df.copy()
        if 'id' in view_df.columns:
            view_df = view_df.drop('id', axis=1)
            
        st.dataframe(view_df.tail(15).sort_values(by='Date', ascending=False), use_container_width=True)

    # --- TAB 2: Anomalies ---
    with tab2:
        st.header("Security & AI Threat Detection")
        if not anomalies.empty:
             st.warning(f"**Action Required:** Found {len(anomalies)} unusual transactions based on your historical spending patterns.")
             
             col_a1, col_a2 = st.columns([1, 2])
             with col_a1:
                  st.markdown("### Flagged Transactions")
                  display_cols = ['Date', 'Description', 'Amount', 'Category']
                  st.dataframe(anomalies[display_cols].sort_values(by='Date', ascending=False), hide_index=True)
             with col_a2:
                  st.plotly_chart(viz.plot_anomalies(df_analyzed, anomalies), use_container_width=True)
        else:
             st.success("Your account is secure. No anomalous transactions detected.")

    # --- TAB 3: Intelligence Hub ---
    with tab3:
        st.header("🧠 Contextual Intelligence")
        
        # Display AI Insights first
        st.subheader("Actionable Insights")
        for insight in generated_insights:
             if insight['type'] == 'warning':
                  st.warning(insight['message'])
             elif insight['type'] == 'success':
                  st.success(insight['message'])
             else:
                  st.info(insight['message'])
                  
        st.divider()

        st.subheader("AI Future Projections (30-Day)")
        st.markdown("Using Holt-Winters Exponential Smoothing to predict your future cash flow based on DB records.")
        
        if not forecast_df.empty:
            predicted_balance_end = forecast_df['Predicted_Balance'].iloc[-1]
            diff = predicted_balance_end - current_balance
            
            # Predict color logic
            if diff > 0:
                 st.success(f"Insight: Based on your current trajectory, your balance in 30 days is estimated to be **${predicted_balance_end:,.2f}** (an increase of +${diff:,.2f}).")
            else:
                 st.warning(f"Insight: Based on your current trajectory, your balance in 30 days is estimated to be **${predicted_balance_end:,.2f}** (a decrease of ${diff:,.2f}).")
            
            st.plotly_chart(viz.plot_forecast(df, forecast_df), use_container_width=True)
            
            with st.expander("View Forecast Data"):
                 st.dataframe(forecast_df)
        else:
            st.error("Forecasting engine failed to generate predictions.")

    # --- TAB 4: Budgeting ---
    with tab4:
        # Pass the original RAW dataframe to the budgeting tab so it can analyze the whole month
        # regardless of the global Date Range filter (which might be set to just the last week).
        render_budgeting_tab(raw_df)
        
    # --- TAB 5: AI Assistant ---
    with tab5:
        st.header("💬 Talk to your Financial Data")
        st.markdown("Ask Gemini questions about your spending habits, anomalies, or future projections.")
        
        if not HAS_GENAI:
             st.error("The `google-genai` package is not installed. Please install it to use the AI Assistant.")
        else:
             # Look for API key in secrets, then environment variable
             api_key = None
             try:
                 api_key = st.secrets.get("GEMINI_API_KEY")
             except FileNotFoundError:
                 pass
             except Exception:
                 pass
                 
             if not api_key:
                 api_key = os.environ.get("GEMINI_API_KEY")
             
             if not api_key:
                  st.warning("⚠️ **Gemini API Key missing.**")
                  st.markdown('Please add your API key to `.streamlit/secrets.toml` under `GEMINI_API_KEY = "your_key"` or set it as an environment variable to activate the chat.')
             else:
                  # Initialize Chat History in session state
                  if "messages" not in st.session_state:
                      st.session_state.messages = []
                      
                  # Display chat messages from history on app rerun
                  for message in st.session_state.messages:
                      with st.chat_message(message["role"]):
                          if message["role"] == "assistant":
                              st.markdown(f"<div style='background-color: #1E293B; padding: 15px; border-radius: 10px; border: 1px solid rgba(255,255,255,0.05); margin-top: 5px;'>{message['content']}</div>", unsafe_allow_html=True)
                          else:
                              st.markdown(message["content"])
                          
                  # Accept user input
                  if prompt := st.chat_input("E.g., What was my biggest expense this month?"):
                      # Add user message to chat history
                      st.session_state.messages.append({"role": "user", "content": prompt})
                      
                      # Display user message in chat message container
                      with st.chat_message("user"):
                          st.markdown(prompt)
                          
                      # Build Context string from current filtered Data
                      context_str = f"""
                      You are an expert personal finance AI assistant. You have access to the user's current SQLite database transactions.
                      Use the following context to truthfully answer the user's questions. Do NOT make up numbers that aren't here.
                      If the context doesn't contain the answer, say you don't have enough data.
                      
                      --- CURRENT FINANCIAL CONTEXT ---
                      Current Balance: ${current_balance:.2f}
                      YTD Income: ${total_income:.2f}
                      YTD Expenses: ${abs(total_expenses):.2f}
                      
                      Recent Transactions (Last 10):
                      {df[['Date', 'Category', 'Amount', 'Description']].tail(10).to_string(index=False)}
                      
                      Total Anomalies Detected Temporally: {len(anomalies)}
                      
                      System Generated Insights:
                      {[i['message'] for i in generated_insights]}
                      
                      30-Day Predicted Balance: ${forecast_df['Predicted_Balance'].iloc[-1]:.2f} if forecast exists.
                      ---------------------------------
                      """
                      
                      # Display assistant response in chat message container
                      with st.chat_message("assistant"):
                          message_placeholder = st.empty()
                          try:
                              client = genai.Client(api_key=api_key)
                              # Gemini 2.5 Flash is fast and cheap for this kind of extraction
                              response = client.models.generate_content(
                                  model='gemini-2.5-flash',
                                  contents=[
                                      types.Part.from_text(text=context_str),
                                      types.Part.from_text(text=prompt)
                                  ]
                              )
                              full_response = response.text
                              message_placeholder.markdown(f"<div style='background-color: #1E293B; padding: 15px; border-radius: 10px; border: 1px solid rgba(255,255,255,0.05); margin-top: 5px;'>{full_response}</div>", unsafe_allow_html=True)
                              
                              # Add assistant response to chat history
                              st.session_state.messages.append({"role": "assistant", "content": full_response})
                              
                          except Exception as e:
                              st.error(f"Error communicating with Gemini: {e}")

if __name__ == "__main__":
    main()
