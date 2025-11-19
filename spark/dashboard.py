import streamlit as st
import pandas as pd
import glob
import os
import time
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

st.set_page_config(page_title="Stock Predictor", layout="wide")
st.title("📈 Real-Time Stock Predictions Dashboard")

# Sidebar controls
auto_refresh = st.sidebar.checkbox("Auto Refresh", value=True)
refresh_rate = st.sidebar.slider("Refresh rate (seconds)", 5, 60, 10)

# Cache financial data to avoid repeated API calls
@st.cache_data(ttl=3600)  # Cache for 1 hour
def get_financial_ratios(symbol):
    """Fetch financial ratios using yfinance."""
    try:
        debug_info(f"\n{'='*50}\nFetching data for symbol: {symbol}")
        ticker = yf.Ticker(symbol)
        
        # Get detailed info with timeout
        try:
            info = ticker.info
            debug_info(f"Available keys: {', '.join(sorted(info.keys()))}")
            
            # Log some important keys for debugging
            for key in ['longName', 'shortName', 'exchange', 'quoteType', 'market']:
                if key in info:
                    debug_info(f"{key}: {info[key]}")
                    
        except Exception as e:
            debug_info(f"Error getting ticker info: {str(e)}")
            info = {}
        
        # Try different keys for ratios (yfinance sometimes changes these)
        pb_ratio = info.get('priceToBook') or info.get('priceToBookTTM')
        pe_ratio = info.get('trailingPE') or info.get('trailingEps') or info.get('forwardPE')
        de_ratio = info.get('debtToEquity') or info.get('debtToEquityQuarterly')
        
        # Calculate ROE if P/B and P/E are available
        roe = None
        if pb_ratio is not None and pe_ratio is not None and pe_ratio != 0:
            roe = (pb_ratio / pe_ratio) * 100  # Convert to percentage
        
        # Get market cap and format it
        market_cap = info.get('marketCap') or info.get('totalAssets')
        
        # Get dividend yield (convert from decimal to percentage)
        div_yield = info.get('dividendYield') or info.get('yield')
        if div_yield is not None and isinstance(div_yield, (int, float)):
            div_yield = div_yield * 100  # Convert to percentage
        else:
            div_yield = 0
            
        # Get profit margins (if available)
        profit_margins = info.get('profitMargins') or info.get('netProfitMargin')
        
        result = {
            'roe': roe,
            'debt_to_equity': de_ratio,
            'pb_ratio': pb_ratio,
            'pe_ratio': pe_ratio,
            'market_cap': market_cap,
            'dividend_yield': div_yield,
            'profit_margins': profit_margins,
            'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'symbol': symbol,
            'info_keys': list(info.keys())  # For debugging
        }
        
        debug_info(f"Fetched data: {result}")
        return result
        
    except Exception as e:
        error_msg = f"Error fetching financial data for {symbol}: {str(e)}"
        debug_info(error_msg)
        st.sidebar.error(error_msg)
        return None

# Path must match Spark OUTPUT_PATH
PREDICTIONS_DIR = "predictions_raw"

def debug_info(message):
    if 'debug' in st.session_state and st.session_state.debug:
        st.sidebar.write(f"🔍 {message}")

@st.cache_data(ttl=30, show_spinner="Loading prediction data...")
def load_predictions():
    merged_file = os.path.join(PREDICTIONS_DIR, "merged.csv")

    if not os.path.exists(merged_file) or os.path.getsize(merged_file) == 0:
        return pd.DataFrame()

    df = pd.read_csv(merged_file, on_bad_lines="skip")

    df = df.rename(columns={
        "event_time": "timestamp",
        "predicted_price": "predicted_close"
    })

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])

    df = df.sort_values("timestamp").drop_duplicates()
    df = df.drop_duplicates(subset=["timestamp", "symbol"], keep="last")

    return df

# Debug and display options
if 'debug' not in st.session_state:
    st.session_state.debug = False

# Sidebar controls
st.sidebar.subheader("Display Options")
st.sidebar.checkbox("Debug Mode", key="debug", help="Show debug information")
show_raw_data = st.sidebar.checkbox("Show Raw Data", False)
auto_scale = st.sidebar.checkbox("Auto-scale Predictions", True)
show_error_metrics = st.sidebar.checkbox("Show Error Metrics", True)
show_error_chart = st.sidebar.checkbox("Show Error Analysis", True)

# Load and display data
with st.spinner("Loading data..."):
    df = load_predictions()

if df.empty:
    st.warning("⚠️ No prediction data available. Waiting for data...")
    st.stop()

# Get unique symbols
if "symbol" not in df.columns:
    st.error(f"Missing 'symbol' column in data. Columns found: {df.columns.tolist()}")
    st.stop()

# Show data summary in debug mode
if st.session_state.debug:
    st.sidebar.subheader("Data Summary")
    st.sidebar.write(f"Total rows: {len(df)}")
    st.sidebar.write(f"Time range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    st.sidebar.write(f"Unique symbols: {df['symbol'].nunique()}")
    st.sidebar.write(f"Latest timestamp: {df['timestamp'].max()}")
    st.sidebar.write(f"Sample data:")
    st.sidebar.dataframe(df.head(3)[['timestamp', 'symbol', 'close', 'predicted_close']])

# Get unique symbols and sort them
raw_symbols = sorted(df["symbol"].unique().tolist())

# Map display names to actual symbols with .NS suffix
display_to_symbol = {sym: f"{sym}.NS" if not sym.endswith(('.NS', '.BO')) else sym for sym in raw_symbols}

# Sidebar controls
st.sidebar.subheader("Stock Selection")
display_symbol = st.sidebar.selectbox("Select Stock Symbol", list(display_to_symbol.keys()))

# Get the actual symbol with .NS suffix for API calls
symbol = display_to_symbol[display_symbol]

# Filter data for selected symbol (use the display symbol without .NS for filtering)
display_symbol_no_suffix = display_symbol.split('.')[0]
filtered = df[df["symbol"].str.contains(display_symbol_no_suffix, case=False, na=False)].copy()


# Ensure we have data for the selected symbol
if filtered.empty:
    st.warning(f"No data available for {symbol}")
    st.stop()

# Ensure timestamp is in datetime format and sort
filtered = filtered.sort_values('timestamp')

# Check if we have enough data points
if len(filtered) < 2:
    st.warning(f"Not enough data points for {symbol}. At least 2 points are needed for a line chart.")
    st.stop()

# Calculate error metrics
def calculate_metrics(actual, predicted):
    mask = (actual > 0) & (predicted > 0)  # Avoid division by zero and negative values
    if len(actual[mask]) == 0:
        return None, None, None, None
    
    mae = mean_absolute_error(actual[mask], predicted[mask])
    mape = mean_absolute_percentage_error(actual[mask], predicted[mask]) * 100
    
    # Calculate scale factor if needed
    scale_factor = 1
    if auto_scale and len(actual) > 0 and len(predicted) > 0:
        scale_factor = np.median(actual) / np.median(predicted)
        if not (0.1 < scale_factor < 10):  # Only apply if there's a significant scale difference
            scale_factor = 1
    
    return mae, mape, scale_factor

# Calculate metrics and scale factor
mae, mape, scale_factor = calculate_metrics(filtered['close'], filtered['predicted_close'])
scaled_predictions = filtered['predicted_close'] * scale_factor

# Display metrics
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    latest = filtered.iloc[-1]
    st.metric("Latest Price", f"₹{latest['close']:.2f}")
    
with col2:
    st.metric("Predicted Price", f"₹{scaled_predictions.iloc[-1]:.2f}")
    
with col3:
    price_change = ((latest['close'] / filtered.iloc[0]['close']) - 1) * 100
    st.metric("Price Change", f"{price_change:+.2f}%")

with col4:
    if mae is not None and mape is not None:
        st.metric("Prediction Error", f"MAE: ₹{mae:.2f}", f"MAPE: {mape:.1f}%")
    else:
        st.metric("Prediction Error", "N/A")

with col5:
    st.metric("Last Updated", datetime.now().strftime("%H:%M:%S"))

# Fetch and display financial ratios
st.subheader("Financial Ratios")

# Add a loading spinner while fetching financial data
with st.spinner("Fetching financial data..."):
    # For Indian stocks, we'll try multiple formats
    symbol_variants = [
        f"{symbol}.NS",  # Try with .NS suffix first (NSE)
        symbol,           # Then try as-is
        symbol.replace('.NS', ''),  # Then without .NS if it was there
        f"{symbol}.BO"   # Try BSE as fallback
    ]
    
    financials = None
    for sym in symbol_variants:
        debug_info(f"Trying symbol: {sym}")
        financials = get_financial_ratios(sym)
        if financials and any(v is not None for k, v in financials.items() 
                            if k not in ['last_updated', 'symbol', 'info_keys']):
            debug_info(f"Successfully got data for {sym}")
            break
    
    # If still no data, try with a known working symbol to test the connection
    if not financials or all(v is None for k, v in financials.items() 
                           if k not in ['last_updated', 'symbol', 'info_keys']):
        debug_info("Trying with a known working symbol (RELIANCE.NS) for testing")
        test_financials = get_financial_ratios("RELIANCE.NS")
        if test_financials and any(v is not None for k, v in test_financials.items() 
                                 if k not in ['last_updated', 'symbol', 'info_keys']):
            debug_info("Successfully got test data for RELIANCE.NS")
            st.sidebar.warning("Could not fetch data for the selected symbol, but connection to Yahoo Finance is working.")
        else:
            st.sidebar.error("Could not fetch any financial data. Please check your internet connection.")

if financials and any(v is not None for k, v in financials.items() if k not in ['last_updated', 'symbol', 'info_keys']):
    # Debug info
    if st.session_state.debug:
        with st.expander("Debug: Financial Data"):
            st.json(financials)
    
    # Create columns for financial metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "ROE",
            f"{financials['roe']:.2f}%" if financials['roe'] is not None else "N/A",
            help="Return on Equity (Net Income / Shareholder's Equity)"
        )
    
    with col2:
        st.metric(
            "Debt/Equity",
            f"{financials['debt_to_equity']:.2f}" if financials['debt_to_equity'] is not None else "N/A",
            help="Debt to Equity Ratio (Total Liabilities / Shareholder's Equity)"
        )
    
    with col3:
        st.metric(
            "P/B Ratio",
            f"{financials['pb_ratio']:.2f}" if financials['pb_ratio'] is not None else "N/A",
            help="Price to Book Ratio (Market Price per Share / Book Value per Share)"
        )
    
    with col4:
        st.metric(
            "P/E Ratio",
            f"{financials['pe_ratio']:.2f}" if financials['pe_ratio'] is not None else "N/A",
            help="Price to Earnings Ratio (Market Price per Share / Earnings per Share)"
        )
    
    # Add additional metrics in a second row
    col5, col6, col7 = st.columns(3)
    
    with col5:
        # Format market cap
        market_cap = financials.get('market_cap')
        if market_cap:
            if market_cap >= 1e12:
                market_cap_str = f"₹{market_cap/1e12:.2f}T"
            elif market_cap >= 1e9:
                market_cap_str = f"₹{market_cap/1e9:.2f}B"
            elif market_cap >= 1e6:
                market_cap_str = f"₹{market_cap/1e6:.2f}M"
            else:
                market_cap_str = f"₹{market_cap:,.2f}"
        else:
            market_cap_str = "N/A"
            
        st.metric("Market Cap", market_cap_str)
    
    with col6:
        st.metric(
            "Dividend Yield",
            f"{financials['dividend_yield']:.2f}%" if financials['dividend_yield'] else "N/A"
        )
    
    with col7:
        st.metric(
            "Profit Margin",
            f"{financials['profit_margins']*100:.2f}%" if financials['profit_margins'] else "N/A"
        )
    
    st.caption(f"*Financial data as of {financials['last_updated']}. Data provided by Yahoo Finance.")
else:
    st.warning("Could not fetch financial data. Please check your internet connection or try again later.")

# Create main price chart
st.subheader(f"Price vs Predicted Price - {symbol}")

# Create figure with secondary y-axis
fig = make_subplots(specs=[[{"secondary_y": False}]])

# Add traces for actual and predicted prices
fig.add_trace(
    go.Scatter(
        x=filtered['timestamp'], 
        y=filtered['close'], 
        name="Actual Price", 
        line=dict(color='#1f77b4'),
        hovertemplate='%{y:.2f}<extra></extra>'
    ),
    secondary_y=False,
)

fig.add_trace(
    go.Scatter(
        x=filtered['timestamp'], 
        y=scaled_predictions, 
        name="Predicted Price", 
        line=dict(color='#ff7f0e', dash='dash'),
        hovertemplate='%{y:.2f}<extra></extra>',
        visible=True  # Always show predicted price by default
    ),
    secondary_y=False,
)

# Add error metrics as annotation
if mae is not None and mape is not None:
    fig.add_annotation(
        x=0.02, y=0.98,
        xref="paper", yref="paper",
        text=f"MAE: {mae:.2f} | MAPE: {mape:.1f}%",
        showarrow=False,
        bgcolor="white",
        bordercolor="black",
        borderwidth=1,
        font=dict(size=12)
    )

# Add scale factor note if scaled
if scale_factor != 1 and auto_scale:
    fig.add_annotation(
        x=0.98, y=0.02,
        xref="paper", yref="paper",
        text=f"Predictions scaled by {scale_factor:.6f}",
        showarrow=False,
        bgcolor="white",
        bordercolor="black",
        borderwidth=1,
        font=dict(size=10)
    )

# Update layout
fig.update_layout(
    title=dict(
        text=f"{symbol} - Actual vs Predicted Prices",
        x=0.5,
        xanchor='center',
        font=dict(size=16)
    ),
    xaxis_title="Time",
    yaxis_title="Price (INR)",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    ),
    hovermode="x unified",
    template="plotly_white",
    height=500,
    margin=dict(t=50, b=20, l=50, r=20),
    showlegend=True
)

# Show the figure
st.plotly_chart(fig, use_container_width=True)

# Show error analysis if enabled
if show_error_metrics and mae is not None and mape is not None:
    st.subheader("Prediction Error Analysis")
    
    # Calculate error metrics over time
    filtered['error'] = filtered['close'] - scaled_predictions
    filtered['abs_error'] = np.abs(filtered['error'])
    
    # Create error chart with two y-axes
    fig_error = make_subplots(specs=[[{"secondary_y": True}]])
    
    # Add error trace (centered around zero)
    fig_error.add_trace(
        go.Scatter(
            x=filtered['timestamp'],
            y=filtered['error'],
            name="Prediction Error",
            line=dict(color='#2ca02c'),
            hovertemplate='Error: %{y:.2f}<extra></extra>',
            yaxis="y2"  # Use secondary y-axis
        ),
        secondary_y=True,
    )
    
    # Add rolling mean of absolute error
    window_size = min(7, len(filtered) // 2)
    if window_size > 0:
        filtered['rolling_mae'] = filtered['abs_error'].rolling(window=window_size).mean()
        
        fig_error.add_trace(
            go.Scatter(
                x=filtered['timestamp'],
                y=filtered['rolling_mae'],
                name=f"{window_size}-period MAE",
                line=dict(color='#d62728', width=2, dash='dot'),
                hovertemplate='%{y:.2f}<extra></extra>'
            ),
            secondary_y=True,
        )
    
    # Update error chart layout
    fig_error.update_layout(
        title=dict(
            text="Prediction Error Over Time",
            x=0.5,
            xanchor='center',
            font=dict(size=14)
        ),
        xaxis_title="Time",
        yaxis_title=f"{window_size}-period MAE",
        yaxis2=dict(
            title="Error (Actual - Predicted)",
            overlaying="y",
            side="right"
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        hovermode="x unified",
        template="plotly_white",
        height=400,
        margin=dict(t=40, b=20, l=50, r=50),
        showlegend=True
    )
    
    # Add a horizontal line at y=0 for reference
    fig_error.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    
    st.plotly_chart(fig_error, use_container_width=True)

# Display recent data with more context
if show_raw_data:
    st.subheader("Recent Data")
    
    # Prepare data for display
    display_cols = ['timestamp', 'open', 'high', 'low', 'close', 'predicted_close']
    if 'volume' in filtered.columns:
        display_cols.append('volume')
        
    recent_data = filtered[display_cols].tail(20).sort_values('timestamp', ascending=False)
    
    # Calculate differences
    recent_data['prediction_diff'] = recent_data['predicted_close'] - recent_data['close']
    recent_data['prediction_diff_pct'] = (recent_data['prediction_diff'] / recent_data['close']) * 100
    
    # Add scaled predictions
    if scale_factor != 1 and auto_scale:
        recent_data['scaled_prediction'] = recent_data['predicted_close'] * scale_factor
        recent_data['scaled_diff'] = recent_data['scaled_prediction'] - recent_data['close']
        recent_data['scaled_diff_pct'] = (recent_data['scaled_diff'] / recent_data['close']) * 100
    
    # Configure columns
    column_config = {
        'timestamp': st.column_config.DatetimeColumn("Time"),
        'open': st.column_config.NumberColumn("Open", format="%.2f"),
        'high': st.column_config.NumberColumn("High", format="%.2f"),
        'low': st.column_config.NumberColumn("Low", format="%.2f"),
        'close': st.column_config.NumberColumn("Close", format="%.2f"),
        'predicted_close': st.column_config.NumberColumn("Predicted (Raw)", format="%.2f"),
        'scaled_prediction': st.column_config.NumberColumn("Predicted (Scaled)", format="%.2f"),
        'prediction_diff': st.column_config.NumberColumn("Raw Diff", format="%.2f"),
        'prediction_diff_pct': st.column_config.NumberColumn("Raw Diff %", format="%.2f%%"),
        'scaled_diff': st.column_config.NumberColumn("Scaled Diff", format="%.2f"),
        'scaled_diff_pct': st.column_config.NumberColumn("Scaled Diff %", format="%.2f%%"),
    }
    
    if 'volume' in recent_data.columns:
        column_config['volume'] = st.column_config.NumberColumn("Volume", format="%d")
    
    st.dataframe(
        recent_data,
        column_config=column_config,
        use_container_width=True,
        hide_index=True,
        height=min(400, 35 * len(recent_data) + 3)  # Dynamic height based on rows
    )

# Add auto-refresh if enabled
if auto_refresh:
    time.sleep(refresh_rate)
    st.rerun()

# Add a button to manually refresh the data
if st.sidebar.button("🔄 Refresh Data"):
    st.cache_data.clear()
    st.rerun()
