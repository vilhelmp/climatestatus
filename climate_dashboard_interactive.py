import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import datetime as dt
import warnings

# Configure warnings
warnings.filterwarnings(action="ignore")

# Page config
st.set_page_config(
    page_title="Global Sea Surface Temperature Dashboard - Interactive",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

def compose_date(years, months=1, days=1, weeks=None, hours=None, minutes=None,
                 seconds=None, milliseconds=None, microseconds=None, nanoseconds=None):
    """Helper function to compose dates from components"""
    years = np.asarray(years) - 1970
    months = np.asarray(months) - 1
    days = np.asarray(days) - 1
    types = ('<M8[Y]', '<m8[M]', '<m8[D]', '<m8[W]', '<m8[h]',
             '<m8[m]', '<m8[s]', '<m8[ms]', '<m8[us]', '<m8[ns]')
    vals = (years, months, days, weeks, hours, minutes, seconds,
            milliseconds, microseconds, nanoseconds)
    return sum(np.asarray(v, dtype=t) for t, v in zip(types, vals)
               if v is not None)

@st.cache_data
def load_and_process_data():
    """Load and process climate data"""
    # Load raw data
    df_raw = pd.read_json('https://climatereanalyzer.org/clim/sst_daily/json_2clim/oisst2.1_world2_sst_day.json')
    
    # Process data
    dfs = []
    dfs2 = []
    for i, d in df_raw.iterrows():
        try:
            year = int(d['name'])
            df = pd.DataFrame(data=dict(temp=d.data, day=np.arange(366)))
            df['year'] = year
            dfs.append(df)
        except Exception as e:
            year = d['name']
            df = pd.DataFrame(data=dict(temp=d.data, day=np.arange(366)))
            df['year'] = year
            dfs2.append(df)
    
    df_data = pd.concat(dfs, axis=0)
    df_mean = pd.concat(dfs2, axis=0)
    
    # Data preparation
    df_data_4_mean = df_data.ffill().bfill()
    
    # Calculate climatology (1981-2011 mean)
    all_years = [int(i) for i in np.arange(1981,2012)]
    df_data_mean = df_data_4_mean.query(f"year in {all_years}").groupby('day').temp.apply(np.nanmean)
    df_data_mean = df_data_mean.to_frame().assign(
        twosig=df_data.query(f"year in {all_years}").groupby('day').temp.apply(lambda x: np.nanstd(x)*2)
    )
    df_data_mean['twosig_pos'] = df_data_mean['temp'] + df_data_mean['twosig']
    df_data_mean['twosig_neg'] = df_data_mean['temp'] - df_data_mean['twosig']
    
    # Calculate temperature anomalies
    df_data_normed = pd.melt(
        df_data.groupby('year').apply(lambda x: x.temp - df_data_mean.loc[:, 'temp']).T.reset_index().rename(columns={'temp': 'day'}),
        id_vars=['day'],
    ).rename(columns={'value': 'temp'})
    
    # Add date columns
    df_data_normed['date'] = compose_date(df_data_normed.year, days=df_data_normed.day)
    df_data_normed['date2000'] = compose_date(2000, days=df_data_normed.day)
    
    df_data['date'] = compose_date(df_data.year, days=df_data.day)
    df_data['date2000'] = compose_date(2000, days=df_data.day)
    
    df_data_mean['date2000'] = compose_date(2000, days=df_data_mean.reset_index().day)
    
    return df_data, df_data_normed, df_data_mean

def create_interactive_anomaly_timeseries(df_data_normed):
    """Create interactive temperature anomaly time series plot"""
    # Prepare data
    df_plot = df_data_normed.dropna().copy()
    df_plot['date_str'] = df_plot['date'].dt.strftime('%Y-%m-%d')
    
    # Create 6-month moving average
    df_ma = df_plot.set_index('date')['temp'].resample('6ME').mean().reset_index()
    
    fig = go.Figure()
    
    # Add daily data
    fig.add_trace(go.Scatter(
        x=df_plot['date'],
        y=df_plot['temp'],
        mode='lines',
        name='Daily Temperature Anomaly',
        line=dict(color='lightblue', width=1),
        opacity=0.7,
        hovertemplate='<b>Date:</b> %{x}<br><b>Anomaly:</b> %{y:.3f}°C<extra></extra>'
    ))
    
    # Add moving average
    fig.add_trace(go.Scatter(
        x=df_ma['date'],
        y=df_ma['temp'],
        mode='lines',
        name='6-Month Moving Average',
        line=dict(color='indianred', width=3),
        hovertemplate='<b>Date:</b> %{x}<br><b>6-Month Avg:</b> %{y:.3f}°C<extra></extra>'
    ))
    
    # Add reference line
    fig.add_hline(y=0, line_dash="dot", line_color="gray", 
                  annotation_text="Baseline (1981-2011 mean)")
    
    fig.update_layout(
        title='Global Sea Surface Temperature Anomalies (1981-2024)',
        xaxis_title='Year',
        yaxis_title='Temperature Anomaly (°C)',
        height=600,
        hovermode='x unified',
        showlegend=True,
        template='plotly_white'
    )
    
    fig.update_xaxes(range=[dt.date(1981, 1, 1), dt.date(2024, 12, 31)])
    fig.update_yaxes(range=[-0.5, 1.0])
    
    return fig

def create_interactive_temperature_timeseries(df_data):
    """Create interactive actual temperature time series plot"""
    # Prepare data
    df_plot = df_data.dropna().copy()
    
    # Create 6-month moving average
    df_ma = df_plot.set_index('date')['temp'].resample('6ME').mean().reset_index()
    
    fig = go.Figure()
    
    # Add daily data
    fig.add_trace(go.Scatter(
        x=df_plot['date'],
        y=df_plot['temp'],
        mode='lines',
        name='Daily Temperature',
        line=dict(color='lightblue', width=1),
        opacity=0.7,
        hovertemplate='<b>Date:</b> %{x}<br><b>Temperature:</b> %{y:.3f}°C<extra></extra>'
    ))
    
    # Add moving average
    fig.add_trace(go.Scatter(
        x=df_ma['date'],
        y=df_ma['temp'],
        mode='lines',
        name='6-Month Moving Average',
        line=dict(color='indianred', width=3),
        hovertemplate='<b>Date:</b> %{x}<br><b>6-Month Avg:</b> %{y:.3f}°C<extra></extra>'
    ))
    
    fig.update_layout(
        title='Global Sea Surface Temperature (1981-2024)',
        xaxis_title='Year',
        yaxis_title='Temperature (°C)',
        height=600,
        hovermode='x unified',
        showlegend=True,
        template='plotly_white'
    )
    
    fig.update_xaxes(range=[dt.date(1981, 1, 1), dt.date(2024, 12, 31)])
    fig.update_yaxes(range=[19, 21.5])
    
    return fig

def create_interactive_seasonal_comparison(df_data_normed, df_data_mean):
    """Create interactive seasonal comparison plot"""
    fig = go.Figure()
    
    # Add historical years (before 2023) in gray
    historical_data = df_data_normed[~df_data_normed.temp.isnull()].query("year<2023")
    for year in sorted(historical_data.year.unique()):
        year_data = historical_data[historical_data.year == year]
        fig.add_trace(go.Scatter(
            x=year_data['date2000'],
            y=year_data['temp'],
            mode='lines',
            name=f'{int(year)}',
            line=dict(color='lightgray', width=1),
            opacity=0.3,
            showlegend=False,
            hovertemplate=f'<b>Year:</b> {int(year)}<br><b>Day:</b> %{{x}}<br><b>Anomaly:</b> %{{y:.3f}}°C<extra></extra>'
        ))
    
    # Add confidence bands
    fig.add_trace(go.Scatter(
        x=df_data_mean['date2000'],
        y=df_data_mean['twosig_pos'],
        mode='lines',
        name='+2σ',
        line=dict(color='green', width=2, dash='dash'),
        hovertemplate='<b>+2σ bound:</b> %{y:.3f}°C<extra></extra>'
    ))
    
    fig.add_trace(go.Scatter(
        x=df_data_mean['date2000'],
        y=df_data_mean['twosig_neg'],
        mode='lines',
        name='-2σ',
        line=dict(color='green', width=2, dash='dash'),
        fill='tonexty',
        fillcolor='rgba(0,128,0,0.1)',
        hovertemplate='<b>-2σ bound:</b> %{y:.3f}°C<extra></extra>'
    ))
    
    # Add recent years with distinct colors
    recent_years = [
        (2023, 'orange', '2023'),
        (2024, 'goldenrod', '2024')
    ]
    
    for year, color, label in recent_years:
        year_data = df_data_normed[~df_data_normed.temp.isnull()].query(f"year=={year}")
        if not year_data.empty:
            fig.add_trace(go.Scatter(
                x=year_data['date2000'],
                y=year_data['temp'],
                mode='lines',
                name=label,
                line=dict(color=color, width=4),
                hovertemplate=f'<b>Year:</b> {label}<br><b>Day:</b> %{{x}}<br><b>Anomaly:</b> %{{y:.3f}}°C<extra></extra>'
            ))
    
    # Add future years if available
    future_data = df_data_normed[~df_data_normed.temp.isnull()].query("year>=2025")
    if not future_data.empty:
        for year in sorted(future_data.year.unique()):
            year_data = future_data[future_data.year == year]
            fig.add_trace(go.Scatter(
                x=year_data['date2000'],
                y=year_data['temp'],
                mode='lines',
                name=f'{int(year)}',
                line=dict(color='indianred', width=4),
                hovertemplate=f'<b>Year:</b> {int(year)}<br><b>Day:</b> %{{x}}<br><b>Anomaly:</b> %{{y:.3f}}°C<extra></extra>'
            ))
    
    # Add reference line
    fig.add_hline(y=0, line_dash="solid", line_color="indianred", opacity=0.7)
    
    fig.update_layout(
        title='Seasonal Temperature Anomalies by Year',
        xaxis_title='Month',
        yaxis_title='Temperature Anomaly (°C)',
        height=600,
        hovermode='x unified',
        template='plotly_white'
    )
    
    # Format x-axis to show months
    fig.update_xaxes(
        tickformat='%b',
        range=[dt.date(2000, 1, 1), dt.date(2000, 12, 31)]
    )
    fig.update_yaxes(range=[-0.7, 1.0])
    
    return fig

def create_interactive_heatmap(df_data_normed):
    """Create interactive heatmap showing temperature anomalies by year and day"""
    # Prepare data for heatmap
    df_pivot = df_data_normed.pivot(index='year', columns='day', values='temp')
    
    # Filter to recent years for better visualization
    df_pivot = df_pivot.loc[df_pivot.index >= 2010]
    
    fig = go.Figure(data=go.Heatmap(
        z=df_pivot.values,
        x=df_pivot.columns,
        y=df_pivot.index,
        colorscale='RdBu_r',
        zmid=0,
        colorbar=dict(title="Temperature Anomaly (°C)"),
        hovertemplate='<b>Year:</b> %{y}<br><b>Day:</b> %{x}<br><b>Anomaly:</b> %{z:.3f}°C<extra></extra>'
    ))
    
    fig.update_layout(
        title='Temperature Anomaly Heatmap by Year and Day (2010-2024)',
        xaxis_title='Day of Year',
        yaxis_title='Year',
        height=600,
        template='plotly_white'
    )
    
    return fig

def create_interactive_distribution_plot(df_data_normed):
    """Create interactive violin/box plot showing temperature distributions by year"""
    # Filter to recent years
    recent_years = df_data_normed.query("year >= 2010").dropna()
    
    fig = go.Figure()
    
    # Create violin plot
    years = sorted(recent_years.year.unique())
    colors = px.colors.diverging.RdBu_r
    
    for i, year in enumerate(years):
        year_data = recent_years[recent_years.year == year]
        
        fig.add_trace(go.Violin(
            y=year_data['temp'],
            x=[str(int(year))] * len(year_data),
            name=str(int(year)),
            box_visible=True,
            meanline_visible=True,
            fillcolor=colors[i % len(colors)],
            opacity=0.7,
            hovertemplate=f'<b>Year:</b> {int(year)}<br><b>Anomaly:</b> %{{y:.3f}}°C<extra></extra>'
        ))
    
    fig.add_hline(y=0, line_dash="dash", line_color="gray", 
                  annotation_text="Baseline")
    
    fig.update_layout(
        title='Temperature Anomaly Distributions by Year (2010-2024)',
        xaxis_title='Year',
        yaxis_title='Temperature Anomaly (°C)',
        height=600,
        showlegend=False,
        template='plotly_white'
    )
    
    return fig

def main():
    # Header
    st.title("🌊 Global Sea Surface Temperature Dashboard - Interactive")
    st.markdown("""
    This interactive dashboard visualizes global sea surface temperature data from NOAA's OISST dataset.
    Use the pan, zoom, and hover features to explore the data in detail.
    """)
    
    # Sidebar
    st.sidebar.header("Dashboard Controls")
    st.sidebar.markdown("""
    **Data Source:** NOAA OISST v2.1  
    **Baseline Period:** 1981-2011  
    **Update Frequency:** Daily  
    
    **Interactive Features:**
    - 🔍 **Zoom:** Click and drag to zoom in
    - 👆 **Pan:** Hold Shift + drag to pan
    - 📍 **Hover:** Hover for detailed values
    - 🔄 **Reset:** Double-click to reset view
    """)
    
    # Load data
    with st.spinner("Loading climate data..."):
        df_data, df_data_normed, df_data_mean = load_and_process_data()
    
    st.success("Data loaded successfully!")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        latest_temp = df_data_normed['temp'].iloc[-1] if not df_data_normed.empty else 0
        st.metric("Latest Anomaly", f"{latest_temp:.2f}°C")
    
    with col2:
        max_temp = df_data_normed['temp'].max() if not df_data_normed.empty else 0
        st.metric("Record High Anomaly", f"{max_temp:.2f}°C")
    
    with col3:
        current_year = 2024
        current_year_data = df_data_normed.query(f"year == {current_year}")
        if not current_year_data.empty:
            yearly_mean = current_year_data['temp'].mean()
            st.metric("2024 Mean Anomaly", f"{yearly_mean:.2f}°C")
        else:
            st.metric("2024 Mean Anomaly", "N/A")
    
    with col4:
        years_span = df_data['year'].max() - df_data['year'].min()
        st.metric("Data Span", f"{years_span} years")
    
    # Create tabs for different visualizations
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔥 Temperature Anomalies", 
        "🌡️ Actual Temperatures", 
        "📅 Seasonal Patterns", 
        "🗂️ Heatmap View",
        "📊 Distributions"
    ])
    
    with tab1:
        st.markdown("""
        **Temperature Anomaly Time Series**
        
        This plot shows global sea surface temperature anomalies over time relative to the 1981-2011 baseline.
        The thin line shows daily values, while the thick line shows the 6-month moving average.
        """)
        
        fig1 = create_interactive_anomaly_timeseries(df_data_normed)
        st.plotly_chart(fig1, use_container_width=True)
    
    with tab2:
        st.markdown("""
        **Actual Temperature Time Series**
        
        This plot shows the actual global sea surface temperatures (not anomalies).
        The baseline temperature range is typically 19-21.5°C.
        """)
        
        fig2 = create_interactive_temperature_timeseries(df_data)
        st.plotly_chart(fig2, use_container_width=True)
    
    with tab3:
        st.markdown("""
        **Seasonal Temperature Patterns**
        
        This plot compares temperature anomalies throughout the year. Gray lines show historical years,
        green dashed lines show the ±2σ confidence bounds, and colored lines highlight recent years.
        """)
        
        fig3 = create_interactive_seasonal_comparison(df_data_normed, df_data_mean)
        st.plotly_chart(fig3, use_container_width=True)
    
    with tab4:
        st.markdown("""
        **Temperature Anomaly Heatmap**
        
        This heatmap shows temperature anomalies by year and day of year since 2010.
        Darker red indicates warmer anomalies, darker blue indicates cooler anomalies.
        """)
        
        fig4 = create_interactive_heatmap(df_data_normed)
        st.plotly_chart(fig4, use_container_width=True)
    
    with tab5:
        st.markdown("""
        **Temperature Distribution by Year**
        
        This violin plot shows the distribution of temperature anomalies for each year since 2010.
        The width of each violin represents the frequency of values, and the box shows quartiles.
        """)
        
        fig5 = create_interactive_distribution_plot(df_data_normed)
        st.plotly_chart(fig5, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **Data Source:** [Climate Reanalyzer](https://climatereanalyzer.org/)  
    **Dataset:** NOAA OISST v2.1 Global Sea Surface Temperature  
    **Last Updated:** Real-time data from NOAA
    """)

if __name__ == "__main__":
    main()
