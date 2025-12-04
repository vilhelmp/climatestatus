import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns
import matplotlib.dates as mdates
import datetime as dt
import warnings

# Configure warnings
warnings.filterwarnings(action="ignore")

# Page config
st.set_page_config(
    page_title="Global Sea Surface Temperature Dashboard",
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
    df_data_mean = df_data_mean.eval("twosig_pos = temp+twosig").eval("twosig_neg = temp-twosig")
    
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

def create_anomaly_timeseries(df_data_normed):
    """Create temperature anomaly time series plot"""
    sns.set_theme('talk')
    sns.set_style('ticks')
    fig, ax = plt.subplots(figsize=(12, 9))
    
    ax = df_data_normed.set_index('date').temp.plot(ax=ax, alpha=0.7)
    df_data_normed.set_index('date').resample('6ME').mean().temp.plot(color='IndianRed', ax=ax, linewidth=2)
    
    plt.ylim(-0.5, 1)
    left = dt.date(1981, 1, 1)
    right = dt.date(2024, 4, 30)
    ax.set_xbound(left, right)
    plt.ylabel('Temperature Anomaly (°C)')
    plt.xlabel('Year')
    plt.title('Global Sea Surface Temperature Anomalies (1981-2024)')
    plt.tight_layout()
    ax.axhline(0, color='gray', ls='dotted')
    sns.despine(left=True, bottom=True)
    
    return fig

def create_temperature_timeseries(df_data):
    """Create actual temperature time series plot"""
    sns.set_theme('talk')
    sns.set_style('ticks')
    fig, ax = plt.subplots(figsize=(12, 9))
    
    ax = df_data.set_index('date').temp.plot(ax=ax, alpha=0.7)
    df_data.set_index('date').resample('6ME').mean().temp.plot(color='IndianRed', ax=ax, linewidth=2)
    
    left = dt.date(1981, 1, 1)
    right = dt.date(2024, 4, 30)
    ax.set_xbound(left, right)
    plt.ylabel('Temperature (°C)')
    plt.xlabel('Year')
    plt.title('Global Sea Surface Temperature (1981-2024)')
    plt.tight_layout()
    plt.ylim(19, 21.5)
    sns.despine(left=True, bottom=True)
    
    return fig

def create_seasonal_comparison(df_data_normed, df_data_mean):
    """Create seasonal comparison plot with confidence bands"""
    sns.set_theme('talk')
    sns.set_style('ticks')
    fig, ax = plt.subplots(figsize=(12, 9))
    
    # Plot historical years in gray
    historical_data = df_data_normed[~df_data_normed.temp.isnull()].query("year<2023")
    palette = [str(i) for i in np.flipud(np.linspace(0.5, 0.9, len(historical_data.year.unique())))]
    
    sns.lineplot(data=historical_data, x='date2000', y='temp', 
                hue='year', palette=palette, ax=ax, alpha=0.3, legend=False)
    
    # Add confidence bands
    sns.lineplot(data=df_data_mean.eval('twosig_pos = twosig'), x='date2000', y='twosig_pos', 
                ax=ax, ls='--', color='Green', lw=4, label='±2σ bounds')
    sns.lineplot(data=df_data_mean.eval('twosig_neg = -1*twosig'), x='date2000', y='twosig_neg', 
                ax=ax, ls='--', color='Green', lw=4)
    
    # Highlight recent years
    recent_years = [
        (2023, 'Orange', '2023'),
        (2024, 'goldenrod', '2024')
    ]
    
    for year, color, label in recent_years:
        year_data = df_data_normed[~df_data_normed.temp.isnull()].query(f"year=={year}")
        if not year_data.empty:
            sns.lineplot(data=year_data, x='date2000', y='temp', 
                        color=color, ax=ax, linewidth=3, label=label)
    
    # Add future years if available
    future_data = df_data_normed[~df_data_normed.temp.isnull()].query("year>=2025")
    if not future_data.empty:
        sns.lineplot(data=future_data, x='date2000', y='temp', 
                    color='IndianRed', ax=ax, linewidth=3, label='2025+')
    
    ax.axhline(0, c='IndianRed', alpha=0.7)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    
    plt.ylim(-0.7, 1)
    left = dt.date(2000, 1, 1)
    right = dt.date(2000, 12, 31)
    ax.set_xbound(left, right)
    plt.ylabel('Temperature Anomaly (°C)')
    plt.xlabel('Month')
    plt.title('Seasonal Temperature Anomalies by Year')
    plt.legend()
    plt.tight_layout()
    sns.despine(left=True, bottom=True)
    
    return fig

def create_ridge_plot(df_data_normed):
    """Create ridge plot showing temperature distribution by year"""
    sns.set_theme(style="white", rc={"axes.facecolor": (0, 0, 0, 0)})
    
    # Filter to recent years for better visualization
    recent_years = df_data_normed.query("year >= 2010")
    
    # Create color palette (blue to red)
    pal = sns.diverging_palette(240, 10, n=len(recent_years.year.unique()))
    
    g = sns.FacetGrid(recent_years, row="year", hue="year", aspect=15, height=.5, palette=pal)
    
    # Draw the densities
    g.map(sns.kdeplot, "temp", bw_adjust=.5, clip_on=False, fill=True, alpha=1, linewidth=1.5)
    g.map(sns.kdeplot, "temp", clip_on=False, color="w", lw=2, bw_adjust=.5)
    
    # Add reference line
    g.refline(y=0, linewidth=2, linestyle="-", color=None, clip_on=False)
    
    # Label function
    def label(x, color, label):
        ax = plt.gca()
        ax.text(0, .2, label, fontweight="bold", color=color,
                ha="left", va="center", transform=ax.transAxes)
    
    g.map(label, "temp")
    
    # Adjust layout
    g.figure.subplots_adjust(hspace=-.2)
    g.set_titles("")
    g.set(yticks=[], ylabel="")
    g.despine(bottom=True, left=True)
    
    plt.suptitle('Temperature Anomaly Distributions by Year (2010-2024)', y=0.98)
    
    return g.fig

def main():
    # Header
    st.title("🌊 Global Sea Surface Temperature Dashboard")
    st.markdown("""
    This dashboard visualizes global sea surface temperature data from NOAA's OISST dataset.
    The data shows temperature anomalies relative to the 1981-2011 climatological mean.
    """)
    
    # Sidebar
    st.sidebar.header("Dashboard Controls")
    st.sidebar.markdown("""
    **Data Source:** NOAA OISST v2.1  
    **Baseline Period:** 1981-2011  
    **Update Frequency:** Daily  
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
    
    # Temperature Anomaly Time Series
    st.header("🔥 Temperature Anomaly Time Series")
    st.markdown("""
    This plot shows the global sea surface temperature anomalies over time. 
    The thin line shows daily values, while the thick red line shows the 6-month moving average.
    """)
    
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        fig1 = create_anomaly_timeseries(df_data_normed)
        st.pyplot(fig1)
    
    # Actual Temperature Time Series
    st.header("🌡️ Actual Temperature Time Series")
    st.markdown("""
    This plot shows the actual global sea surface temperatures (not anomalies).
    The baseline temperature range is typically 19-21.5°C.
    """)
    
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        fig2 = create_temperature_timeseries(df_data)
        st.pyplot(fig2)
    
    # Seasonal Comparison
    st.header("📅 Seasonal Temperature Patterns")
    st.markdown("""
    This plot compares temperature anomalies throughout the year. Gray lines show historical years,
    green dashed lines show the ±2σ confidence bounds, and colored lines highlight recent years.
    """)
    
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        fig3 = create_seasonal_comparison(df_data_normed, df_data_mean)
        st.pyplot(fig3)
    
    # Ridge Plot
    st.header("📊 Temperature Distribution by Year")
    st.markdown("""
    This ridge plot shows the distribution of temperature anomalies for each year since 2010.
    The color gradient from blue to red helps visualize the warming trend.
    """)
    
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        fig4 = create_ridge_plot(df_data_normed)
        st.pyplot(fig4)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **Data Source:** [Climate Reanalyzer](https://climatereanalyzer.org/)  
    **Dataset:** NOAA OISST v2.1 Global Sea Surface Temperature  
    **Last Updated:** Real-time data from NOAA
    """)

if __name__ == "__main__":
    main()
