# AI Personal Finance Intelligence System

## Overview
The AI Personal Finance Intelligence System is a comprehensive platform designed to provide actionable, plain-text financial advice based on a user's spending habits. By blending robust data engineering, machine learning anomalies/forecasting, and a clean user dashboard, it helps individuals securely track, analyze, and optimize their financial lives.

## Problem Statement
Personal finance management is often tedious, relying on disconnected spreadsheets, manual receipt tracking, or apps that provide little proactive guidance. Many users struggle to recognize long-term spending trends or identify unusual transactions within their day-to-day purchases. This project solves that by automating anomaly detection, projecting future expenses, and delivering concise, AI-generated financial insights customized to the user's actual behavior. 

## Core Features
1. **Interactive Dashboard**: A sleek, modern Streamlit UI (with custom CSS for refined aesthetics) that visualizes income vs. expenses, categorical breakdowns, and historical trends.
2. **AI Insights Engine**: Dynamically generates tailored, plain-text financial tips using LLM integration based on recent transactions and overall history.
3. **Anomaly Detection**: Leverages machine learning (Isolation Forest) to flag highly unusual spending patterns, alerting users to potential fraud or out-of-character splurges.
4. **Time-Series Forecasting**: Projects future spending trends to assist users in proactive budget planning.
5. **Secure Local Data Storage**: Utilizes an integrated SQLite database for fast, private, and localized storage of financial records.
6. **Dynamic Entry**: Users can manually input new transactions, which immediately update data visualizations and AI insights.

## System Architecture
The application runs entirely locally, bridging a Python-based processing backend with a Streamlit frontend UI.
1. **Frontend (UI Layer)**: Handles user inputs, renders charts, and displays AI insights.
2. **Processing Layer**: Cleanses data, runs ML anomaly models, and structures prompt contexts for the LLM API.
3. **Data Layer**: A local SQLite schema holding tables for users, transactions, and categories.

## Program Structure
```text
ai_finance_intelligence/
│
├── data/                      # Local storage for CSV datasets and SQLite DB
│   └── finance.db             
│
├── src/                       # Source Code
│   ├── app.py                 # Main application entry point (Streamlit UI)
│   ├── db_utils.py            # SQLite database connection and query functions
│   └── components/            # Modular dashboard elements 
│       └── charts.py          # Functions for generating Plotly/Altair charts
│
├── .streamlit/                
│   └── secrets.toml           # (Ignored) API Keys and environment secrets 
│
├── .gitignore                 # Excludes environments, caches, and secrets
├── requirements.txt           # Python dependency list
└── Readme.md                  # Project documentation
```

## Backend
The backend logic is heavily reliant on **Python** and **Pandas** for high-performance data manipulation.
- **Data Engineering**: Data is ingested (either manually via UI or via CSV loads), cleaned, and persisted using the `sqlite3` library. Custom query utilities in `src/db_utils.py` ensure safe CRUD operations.
- **Machine Learning Execution**: Core anomaly checking runs via `scikit-learn` algorithms integrated directly into the transaction processing pipeline. 

## Frontend
The user interface is built entirely using **Streamlit**.
- Employs a custom styling approach to override default Streamlit themes, delivering a premium, polished dashboard aesthetic.
- Uses dynamic layout columns and metric cards to make financial data immediately digestible.

## Models
- **Isolation Forest (Scikit-Learn)**: An unsupervised learning algorithm used specifically for identifying anomalous transactions based on transaction amounts, categories, and frequency.
- **Generative LLM (via API)**: Utilized to parse user context (recent spending data) and return natural language advice.

## Security
- **Local Data Guarantee**: All transaction data is stored locally in an SQLite database, preventing sensitive financial records from being exposed on cloud servers.
- **Secret Management**: API keys (specifically for the AI Insights engine) are strongly siloed within `.streamlit/secrets.toml`, which is explicitly `.gitignore`'d to prevent accidental leakage in version control.

---

## How to Run the Program
python -m venv venv
venv\Scripts\activate
streamlit run src/app.py

### 3. Install Dependencies
pip install -r requirements.txt

### 4. Configure Secrets (Required for AI Insights)
You must create a `secrets.toml` file to hold your LLM API Key.
1. Create a `.streamlit` folder if it doesn't exist: `mkdir .streamlit`
2. Create the secrets file: `touch .streamlit/secrets.toml`
3. Add your key to the file (example):
   ```toml
   # .streamlit/secrets.toml
   [API_KEYS]
   llm_api_key = "sk-your-actual-api-key-here"
   ```
