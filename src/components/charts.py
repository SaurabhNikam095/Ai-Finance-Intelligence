import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

def plot_cashflow(df):
    """Line chart showing cumulative balance over time."""
    fig = px.line(df, x='Date', y='Balance', title='Cumulative Balance Over Time')
    fig.update_layout(
         xaxis_title="Date",
         yaxis_title="Balance ($)",
         plot_bgcolor="rgba(0,0,0,0)",
         paper_bgcolor="rgba(0,0,0,0)",
         font=dict(family="Inter, sans-serif", color="#94A3B8"),
         title_font=dict(size=18, color="#E0E6ED"),
         xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', zeroline=False),
         yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', zeroline=False),
         margin=dict(l=40, r=20, t=60, b=40)
    )
    # Add a smooth line and gradient fill
    fig.update_traces(
        line=dict(color='#00F0FF', width=3),
        fill='tozeroy',
        fillcolor='rgba(0, 240, 255, 0.1)'
    )
    return fig

def plot_expenses_by_category(df):
    """Pie chart showing breakdown of expenses."""
    expenses = df[df['Type'] == 'Expense'].copy()
    # expenses are negative, so we take absolute value for the pie chart
    expenses['Amount_Abs'] = abs(expenses['Amount'])
    
    category_sums = expenses.groupby('Category')['Amount_Abs'].sum().reset_index()
    
    # Custom color palette for categories
    colors = ['#00F0FF', '#0080FF', '#8A2BE2', '#FF3366', '#FFD700', '#00FF7F', '#FFA500']
    
    fig = px.pie(category_sums, values='Amount_Abs', names='Category', hole=0.6, title='Expense Breakdown')
    fig.update_traces(
        textposition='inside', 
        textinfo='percent',
        marker=dict(colors=colors, line=dict(color='#0E1117', width=2)),
        hoverinfo='label+percent+value'
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#94A3B8"),
        title_font=dict(size=18, color="#E0E6ED"),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=60, b=20)
    )
    return fig

def plot_anomalies(df, anomalies_df):
    """Scatter plot highlighting anomalous transactions."""
    fig = go.Figure()

    # Normal transactions
    fig.add_trace(go.Scatter(
        x=df['Date'],
        y=df['Amount'],
        mode='markers',
        name='Normal',
        marker=dict(color='rgba(128, 128, 128, 0.5)', size=6)
    ))

    # Anomalies
    if not anomalies_df.empty:
        fig.add_trace(go.Scatter(
            x=anomalies_df['Date'],
            y=anomalies_df['Amount'],
            mode='markers',
            name='Anomaly',
            marker=dict(
                color='#FF3366', 
                size=12, 
                symbol='circle',
                line=dict(color='white', width=1)
            )
        ))

    fig.update_layout(
        title='Transaction Amounts (Anomalies Highlighted)',
        xaxis_title='Date',
        yaxis_title='Transaction Amount ($)',
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#94A3B8"),
        title_font=dict(size=18, color="#E0E6ED"),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', zeroline=False),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', zeroline=False),
    )
    return fig

def plot_forecast(historical_df, forecast_df):
    """Line chart showing historical balance and forecasted future balance."""
    fig = go.Figure()

    # Historical
    fig.add_trace(go.Scatter(
        x=historical_df['Date'],
        y=historical_df['Balance'],
        mode='lines',
        name='Historical Balance',
        line=dict(color='#00F0FF', width=3)
    ))

    # Forecast
    fig.add_trace(go.Scatter(
        x=forecast_df['Date'],
        y=forecast_df['Predicted_Balance'],
        mode='lines',
        name='Forecasted Balance',
        line=dict(color='#FFD700', width=3, dash='dot')
    ))

    fig.update_layout(
        title='Balance Forecast (Next 30 Days)',
        xaxis_title='Date',
        yaxis_title='Balance ($)',
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#94A3B8"),
        title_font=dict(size=18, color="#E0E6ED"),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', zeroline=False),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
    )
    return fig
