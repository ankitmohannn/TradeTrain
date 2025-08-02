"""
Dash Dashboard for AI Trading Bot
Real-time monitoring and control interface for training and performance
"""

import dash
from dash import dcc, html, Input, Output, State, callback_context
import plotly.graph_objs as go
import plotly.express as px
import requests
import json
import logging
from datetime import datetime, timedelta
import pandas as pd

from config.settings import API_HOST, API_PORT

# Setup logging
logger = logging.getLogger(__name__)

# API base URL
API_BASE_URL = f"http://{API_HOST}:{API_PORT}"

def create_dashboard():
    """Create and configure the Dash dashboard application"""
    
    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    
    app.layout = html.Div([
        # Header
        html.Div([
            html.H1("AI Trading Bot - Training Dashboard", 
                   className="text-center mb-4",
                   style={'color': '#2c3e50', 'font-weight': 'bold'})
        ], className="container-fluid bg-light py-3"),
        
        # Main content
        html.Div([
            # Control Panel
            html.Div([
                html.H3("Training Control", className="mb-3"),
                html.Div([
                    html.Div([
                        html.Label("Symbol:", className="form-label"),
                        dcc.Dropdown(
                            id='symbol-dropdown',
                            options=[
                                {'label': 'NIFTY', 'value': 'NIFTY'},
                                {'label': 'BANKNIFTY', 'value': 'BANKNIFTY'}
                            ],
                            value='NIFTY',
                            className="mb-2"
                        )
                    ], className="col-md-4"),
                    
                    html.Div([
                        html.Label("Timeframe:", className="form-label"),
                        dcc.Dropdown(
                            id='timeframe-dropdown',
                            options=[
                                {'label': '15 minutes', 'value': '15m'},
                                {'label': '30 minutes', 'value': '30m'},
                                {'label': '1 hour', 'value': '1h'}
                            ],
                            value='15m',
                            className="mb-2"
                        )
                    ], className="col-md-4"),
                    
                    html.Div([
                        html.Label("Epochs:", className="form-label"),
                        dcc.Input(
                            id='epochs-input',
                            type='number',
                            value=100,
                            min=1,
                            max=1000,
                            className="form-control mb-2"
                        )
                    ], className="col-md-4")
                ], className="row"),
                
                html.Div([
                    html.Button(
                        "Start Training",
                        id="start-btn",
                        className="btn btn-success me-2",
                        n_clicks=0
                    ),
                    html.Button(
                        "Stop Training",
                        id="stop-btn",
                        className="btn btn-danger me-2",
                        n_clicks=0
                    ),
                    html.Div(id="control-status", className="d-inline-block ms-3")
                ], className="mt-3")
            ], className="card p-4 mb-4"),
            
            # Status and Metrics
            html.Div([
                html.Div([
                    html.H4("Training Status", className="card-title"),
                    html.Div(id="training-status")
                ], className="card p-3"),
            ], className="col-md-6 mb-4"),
            
            html.Div([
                html.Div([
                    html.H4("Model Performance", className="card-title"),
                    html.Div(id="performance-metrics")
                ], className="card p-3"),
            ], className="col-md-6 mb-4"),
            
            # Training Metrics Chart
            html.Div([
                html.H4("Training Progress", className="mb-3"),
                dcc.Graph(id="training-chart")
            ], className="card p-4 mb-4"),
            
            # Trade Analysis Chart
            html.Div([
                html.H4("Trade Detection Analysis", className="mb-3"),
                dcc.Graph(id="trade-analysis-chart")
            ], className="card p-4 mb-4"),
            
            # Auto-refresh interval
            dcc.Interval(
                id='interval-component',
                interval=2000,  # Update every 2 seconds
                n_intervals=0
            )
            
        ], className="container-fluid px-4")
    ])
    
    # Callbacks
    @app.callback(
        Output('control-status', 'children'),
        [Input('start-btn', 'n_clicks'),
         Input('stop-btn', 'n_clicks')],
        [State('symbol-dropdown', 'value'),
         State('timeframe-dropdown', 'value'),
         State('epochs-input', 'value')]
    )
    def handle_training_control(start_clicks, stop_clicks, symbol, timeframe, epochs):
        """Handle training start/stop controls"""
        ctx = callback_context
        if not ctx.triggered:
            return ""
        
        button_id = ctx.triggered[0]['prop_id'].split('.')[0]
        
        try:
            if button_id == 'start-btn' and start_clicks > 0:
                config = {
                    'symbol': symbol,
                    'timeframe': timeframe,
                    'epochs': epochs,
                    'batch_size': 32,
                    'learning_rate': 0.001
                }
                response = requests.post(f"{API_BASE_URL}/training/start", json=config)
                if response.status_code == 200:
                    return html.Div("Training started successfully!", 
                                  className="alert alert-success")
                else:
                    return html.Div(f"Error: {response.json().get('detail', 'Unknown error')}", 
                                  className="alert alert-danger")
            
            elif button_id == 'stop-btn' and stop_clicks > 0:
                response = requests.post(f"{API_BASE_URL}/training/stop")
                if response.status_code == 200:
                    return html.Div("Training stopped successfully!", 
                                  className="alert alert-info")
                else:
                    return html.Div(f"Error: {response.json().get('detail', 'Unknown error')}", 
                                  className="alert alert-danger")
        
        except requests.exceptions.RequestException as e:
            return html.Div(f"Connection error: {str(e)}", 
                          className="alert alert-warning")
        
        return ""
    
    @app.callback(
        Output('training-status', 'children'),
        [Input('interval-component', 'n_intervals')]
    )
    def update_training_status(n):
        """Update training status display"""
        try:
            response = requests.get(f"{API_BASE_URL}/status")
            if response.status_code == 200:
                data = response.json()['data']
                status_items = [
                    html.P(f"Status: {'Training' if data.get('is_training') else 'Idle'}", 
                          className="mb-1"),
                    html.P(f"Current Epoch: {data.get('current_epoch', 'N/A')}", 
                          className="mb-1"),
                    html.P(f"Total Epochs: {data.get('total_epochs', 'N/A')}", 
                          className="mb-1"),
                    html.P(f"Last Updated: {data.get('last_update', 'N/A')}", 
                          className="mb-1")
                ]
                return status_items
            else:
                return [html.P("Error fetching status", className="text-danger")]
        except requests.exceptions.RequestException:
            return [html.P("API connection error", className="text-warning")]
    
    @app.callback(
        Output('performance-metrics', 'children'),
        [Input('interval-component', 'n_intervals')]
    )
    def update_performance_metrics(n):
        """Update performance metrics display"""
        try:
            response = requests.get(f"{API_BASE_URL}/performance")
            if response.status_code == 200:
                data = response.json()['data']
                metrics = [
                    html.P(f"Sharpe Ratio: {data.get('sharpe_ratio', 'N/A'):.4f}" if isinstance(data.get('sharpe_ratio'), (int, float)) else "Sharpe Ratio: N/A", 
                          className="mb-1"),
                    html.P(f"Win Rate: {data.get('win_rate', 'N/A'):.2%}" if isinstance(data.get('win_rate'), (int, float)) else "Win Rate: N/A", 
                          className="mb-1"),
                    html.P(f"Total Return: {data.get('total_return', 'N/A'):.2%}" if isinstance(data.get('total_return'), (int, float)) else "Total Return: N/A", 
                          className="mb-1"),
                    html.P(f"Max Drawdown: {data.get('max_drawdown', 'N/A'):.2%}" if isinstance(data.get('max_drawdown'), (int, float)) else "Max Drawdown: N/A", 
                          className="mb-1")
                ]
                return metrics
            else:
                return [html.P("Error fetching metrics", className="text-danger")]
        except requests.exceptions.RequestException:
            return [html.P("API connection error", className="text-warning")]
    
    @app.callback(
        Output('training-chart', 'figure'),
        [Input('interval-component', 'n_intervals')]
    )
    def update_training_chart(n):
        """Update training progress chart"""
        try:
            response = requests.get(f"{API_BASE_URL}/training/metrics")
            if response.status_code == 200:
                data = response.json()['data']
                
                fig = go.Figure()
                
                if 'loss_history' in data and data['loss_history']:
                    epochs = list(range(1, len(data['loss_history']) + 1))
                    fig.add_trace(go.Scatter(
                        x=epochs,
                        y=data['loss_history'],
                        mode='lines',
                        name='Training Loss',
                        line=dict(color='red')
                    ))
                
                if 'accuracy_history' in data and data['accuracy_history']:
                    epochs = list(range(1, len(data['accuracy_history']) + 1))
                    fig.add_trace(go.Scatter(
                        x=epochs,
                        y=data['accuracy_history'],
                        mode='lines',
                        name='Training Accuracy',
                        yaxis='y2',
                        line=dict(color='blue')
                    ))
                
                fig.update_layout(
                    title="Training Progress",
                    xaxis_title="Epoch",
                    yaxis=dict(title="Loss", side="left"),
                    yaxis2=dict(title="Accuracy", side="right", overlaying="y"),
                    legend=dict(x=0.7, y=1),
                    height=400
                )
                
                return fig
            else:
                # Return empty figure on error
                return go.Figure().add_annotation(
                    text="No training data available",
                    xref="paper", yref="paper",
                    x=0.5, y=0.5, showarrow=False
                )
        except requests.exceptions.RequestException:
            return go.Figure().add_annotation(
                text="API connection error",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
    
    @app.callback(
        Output('trade-analysis-chart', 'figure'),
        [Input('interval-component', 'n_intervals')]
    )
    def update_trade_analysis_chart(n):
        """Update trade analysis chart"""
        try:
            response = requests.get(f"{API_BASE_URL}/trades/analysis")
            if response.status_code == 200:
                data = response.json()['data']
                
                categories = ['Detected Trades', 'Missed Trades', 'False Positives']
                values = [
                    data.get('detected_trades', 0),
                    data.get('missed_trades', 0),
                    data.get('false_positives', 0)
                ]
                
                fig = go.Figure(data=[
                    go.Bar(
                        x=categories,
                        y=values,
                        marker_color=['green', 'red', 'orange']
                    )
                ])
                
                fig.update_layout(
                    title="Trade Detection Analysis",
                    xaxis_title="Trade Type",
                    yaxis_title="Count",
                    height=400
                )
                
                return fig
            else:
                return go.Figure().add_annotation(
                    text="No trade data available",
                    xref="paper", yref="paper",
                    x=0.5, y=0.5, showarrow=False
                )
        except requests.exceptions.RequestException:
            return go.Figure().add_annotation(
                text="API connection error",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
    
    return app
