import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import shapiro, normaltest, ttest_ind, ttest_rel, ttest_1samp, f_oneway, chi2_contingency, pearsonr, spearmanr, kendalltau, linregress
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import warnings
warnings.filterwarnings('ignore')

# ============================================
# PAGE CONFIGURATION
# ============================================
st.set_page_config(
    page_title="Complete Data Analysis Toolkit - Ananya Edara",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# CUSTOM CSS FOR PROFESSIONAL LOOK
# ============================================
st.markdown("""
<style>
    .main { background-color: #F0F2F6; }
    h1 { color: #1B4F72; border-bottom: 3px solid #2980B9; padding-bottom: 10px; }
    h2 { color: #1B4F72; margin-top: 30px; }
    h3 { color: #2C3E50; }
    .stButton > button {
        background-color: #2980B9;
        color: white;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: bold;
        transition: all 0.3s;
    }
    .stButton > button:hover {
        background-color: #1B4F72;
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .metric-card {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border-left: 4px solid #2980B9;
        margin: 10px 0;
    }
    .report-box {
        background-color: #E8F4FD;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #2980B9;
        margin: 15px 0;
    }
    .footer {
        text-align: center;
        padding: 20px;
        color: #7F8C8D;
        border-top: 1px solid #BDC3C7;
        margin-top: 40px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# HEADER WITH STUDENT INFO
# ============================================
st.markdown("""
<div style="background: linear-gradient(135deg, #1B4F72 0%, #2980B9 100%); padding: 30px; border-radius: 15px; margin-bottom: 30px;">
    <h1 style="color: white; margin: 0;">📊 Complete Data Analysis Toolkit</h1>
    <p style="color: #BDC3C7; margin: 10px 0 0 0; font-size: 18px;">Professional Statistical Analysis Suite</p>
    <hr style="border-color: #2980B9; margin: 15px 0;">
    <p style="color: white; margin: 5px 0; font-size: 16px;"><strong>Ananya Edara</strong> | Student ID: 100008684</p>
    <p style="color: #BDC3C7; margin: 5px 0;">SRH University Heidelberg | M.Sc. Computer Science - Big Data & Artificial Intelligence</p>
    <p style="color: #BDC3C7; margin: 5px 0;">Course: Tools & Methods of Data Analysis | Summer Semester 2026</p>
</div>
""", unsafe_allow_html=True)

# ============================================
# SIDEBAR - DATA LOADING
# ============================================
st.sidebar.header("📂 Step 1: Load Your Data")
st.sidebar.markdown("---")

uploaded_file = st.sidebar.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])

use_sample = st.sidebar.checkbox("Use Sample Dataset (Restaurant Tips)", value=True)

st.sidebar.markdown("---")
st.sidebar.info("""
**Sample Dataset Info:**
- Restaurant Tips (1000 records)
- Variables: total_bill, tip, gender, time, day, party_size
""")

# Report storage
if 'report_content' not in st.session_state:
    st.session_state.report_content = []

def add_to_report(text):
    st.session_state.report_content.append(f"- {text}")

@st.cache_data
def load_sample_data():
    """Generate professional sample dataset"""
    np.random.seed(42)
    n = 1000
    dates = pd.date_range('2024-01-01', periods=n, freq='D')
    data = {
        'date': dates,
        'total_bill': np.random.gamma(2.5, 12, n).round(2),
        'tip': np.random.gamma(1.8, 2.5, n).round(2),
        'gender': np.random.choice(['Male', 'Female', 'Non-binary'], n, p=[0.48, 0.48, 0.04]),
        'time': np.random.choice(['Lunch', 'Dinner', 'Brunch'], n, p=[0.35, 0.55, 0.10]),
        'day': np.random.choice(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'], n),
        'party_size': np.random.choice([1,2,3,4,5,6,7,8], n, p=[0.08, 0.25, 0.25, 0.20, 0.10, 0.06, 0.04, 0.02]),
        'smoker': np.random.choice(['Yes', 'No'], n, p=[0.2, 0.8])
    }
    df = pd.DataFrame(data)
    df['tip_percentage'] = ((df['tip'] / df['total_bill']) * 100).round(1)
    df['bill_per_person'] = (df['total_bill'] / df['party_size']).round(2)
    return df

if uploaded_file is not None:
    if uploaded_file.name.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)
    st.sidebar.success("✅ File loaded successfully!")
elif use_sample:
    df = load_sample_data()
    st.sidebar.info("📊 Using Restaurant Tips Dataset (1000 records, 11 variables)")
else:
    st.info("👈 Please upload a file or check 'Use Sample Dataset' to begin analysis")
    st.stop()

# Get column types
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

# ============================================
# REPORT BUILDER SECTION
# ============================================
with st.sidebar.expander("📄 Report Builder", expanded=False):
    st.markdown("### Your Analysis Report")
    if st.session_state.report_content:
        for item in st.session_state.report_content:
            st.markdown(item)
        if st.button("📥 Download Report", use_container_width=True):
            report_text = "\n".join(st.session_state.report_content)
            st.download_button("Download as Text", report_text, file_name="analysis_report.txt")
    else:
        st.info("Click 'Add to Report' buttons throughout the toolkit")
    if st.button("🗑️ Clear Report", use_container_width=True):
        st.session_state.report_content = []
        st.rerun()

# ============================================
# 1. DATA PROFILER
# ============================================
st.header("📊 1. Data Profiler")
with st.expander("View Data Profile", expanded=True):
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Rows", f"{df.shape[0]:,}")
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Missing Values", df.isnull().sum().sum())
    col4.metric("Duplicate Rows", df.duplicated().sum())
    
    st.subheader("Column Information")
    info_df = pd.DataFrame({
        'Data Type': df.dtypes.values,
        'Missing Count': df.isnull().sum().values,
        'Missing %': (df.isnull().sum() / len(df) * 100).round(2).values,
        'Unique Values': df.nunique().values
    }, index=df.columns)
    st.dataframe(info_df, use_container_width=True)
    
    if st.button("➕ Add Data Profile to Report"):
        add_to_report(f"Data Profile: {df.shape[0]} rows, {df.shape[1]} columns")
        st.success("Added to report!")

# ============================================
# 2. DESCRIPTIVE STATISTICS
# ============================================
st.header("📈 2. Descriptive Statistics")

if numeric_cols:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Summary Table")
        st.dataframe(df[numeric_cols].describe(), use_container_width=True)
        if st.button("➕ Add Summary to Report", key="add_summary"):
            add_to_report(f"Summary Statistics:\n{df[numeric_cols].describe().to_string()}")
            st.success("Added!")
    
    with col2:
        st.subheader("Detailed Measures")
        selected = st.selectbox("Select column for detailed analysis", numeric_cols)
        data = df[selected].dropna()
        
        stats_dict = {
            "Mean": data.mean(),
            "Median (50th percentile)": data.median(),
            "Mode": data.mode().iloc[0] if len(data.mode()) > 0 else "N/A",
            "Q1 (25th percentile)": data.quantile(0.25),
            "Q3 (75th percentile)": data.quantile(0.75),
            "Interquartile Range (IQR)": data.quantile(0.75) - data.quantile(0.25),
            "Variance": data.var(),
            "Standard Deviation": data.std(),
            "Range": data.max() - data.min(),
            "Minimum": data.min(),
            "Maximum": data.max()
        }
        
        for name, value in stats_dict.items():
            if isinstance(value, float):
                st.metric(name, f"{value:.3f}")
            else:
                st.metric(name, str(value))
        
        st.subheader("Measures of Shape")
        shape_col1, shape_col2 = st.columns(2)
        with shape_col1:
            st.metric("Skewness", f"{data.skew():.3f}")
            st.caption("Negative = Left-tailed, Positive = Right-tailed, 0 = Symmetric")
        with shape_col2:
            st.metric("Kurtosis", f"{data.kurtosis():.3f}")
            st.caption("Higher = More outliers, Lower = Fewer outliers")

# ============================================
# 3. FREQUENCY TABLES
# ============================================
st.header("📋 3. Frequency Tables")

if categorical_cols:
    freq_col = st.selectbox("Select categorical column for frequency analysis", categorical_cols)
    
    freq_table = df[freq_col].value_counts().reset_index()
    freq_table.columns = [freq_col, 'Count']
    freq_table['Percentage'] = (freq_table['Count'] / len(df) * 100).round(1)
    freq_table['Cumulative %'] = freq_table['Percentage'].cumsum().round(1)
    
    st.dataframe(freq_table, use_container_width=True)
    
    # Bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(freq_table[freq_col].astype(str), freq_table['Count'], color='#2980B9', edgecolor='black')
    ax.set_title(f'Frequency Distribution of {freq_col}', fontsize=14)
    ax.set_xlabel(freq_col)
    ax.set_ylabel('Count')
    plt.xticks(rotation=45)
    for bar, count in zip(bars, freq_table['Count']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, str(count), ha='center', fontsize=10)
    st.pyplot(fig)
    
    if st.button("➕ Add Frequency Table to Report"):
        add_to_report(f"Frequency Table for {freq_col}:\n{freq_table.to_string()}")
        st.success("Added!")

# ============================================
# 4. DATA VISUALIZATION
# ============================================
st.header("📊 4. Data Visualization")

if numeric_cols:
    viz_type = st.selectbox("Select visualization type", ["Histogram", "Box Plot", "Combined"])
    viz_col = st.selectbox("Select column to visualize", numeric_cols)
    
    if viz_type == "Histogram":
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(df[viz_col].dropna(), bins=30, edgecolor='black', alpha=0.7, color='#2980B9')
        ax.set_title(f'Histogram of {viz_col}', fontsize=14)
        ax.set_xlabel(viz_col)
        ax.set_ylabel('Frequency')
        ax.axvline(df[viz_col].mean(), color='red', linestyle='--', label=f'Mean: {df[viz_col].mean():.2f}')
        ax.axvline(df[viz_col].median(), color='green', linestyle='--', label=f'Median: {df[viz_col].median():.2f}')
        ax.legend()
        st.pyplot(fig)
    
    elif viz_type == "Box Plot":
        fig, ax = plt.subplots(figsize=(10, 5))
        bp = ax.boxplot(df[viz_col].dropna(), patch_artist=True, boxprops=dict(facecolor='#2980B9'))
        ax.set_title(f'Box Plot of {viz_col} (Showing Outliers)', fontsize=14)
        ax.set_ylabel(viz_col)
        st.pyplot(fig)
    
    else:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].hist(df[viz_col].dropna(), bins=30, edgecolor='black', alpha=0.7, color='#2980B9')
        axes[0].set_title(f'Histogram of {viz_col}')
        axes[1].boxplot(df[viz_col].dropna(), patch_artist=True, boxprops=dict(facecolor='#2980B9'))
        axes[1].set_title(f'Box Plot of {viz_col}')
        plt.tight_layout()
        st.pyplot(fig)

# ============================================
# 5. NORMALITY TESTING
# ============================================
st.header("📐 5. Normality Testing")

if numeric_cols:
    norm_col = st.selectbox("Select column for normality tests", numeric_cols, key="normality")
    norm_data = df[norm_col].dropna()
    
    # Shapiro-Wilk
    shapiro_stat, shapiro_p = shapiro(norm_data)
    
    # D'Agostino's Test
    dagostino_stat, dagostino_p = normaltest(norm_data)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <b>📋 Shapiro-Wilk Test</b><br>
            Test Statistic: {shapiro_stat:.4f}<br>
            <b>P-Value: {shapiro_p:.4f}</b><br><br>
            {'✅ <span style="color: green;">Data is NORMALLY DISTRIBUTED (p > 0.05)</span>' if shapiro_p > 0.05 else '❌ <span style="color: red;">Data is NOT NORMAL (p < 0.05)</span>'}
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <b>📋 D\'Agostino\'s Test</b><br>
            Test Statistic: {dagostino_stat:.4f}<br>
            <b>P-Value: {dagostino_p:.4f}</b><br><br>
            {'✅ <span style="color: green;">Data is NORMALLY DISTRIBUTED (p > 0.05)</span>' if dagostino_p > 0.05 else '❌ <span style="color: red;">Data is NOT NORMAL (p < 0.05)</span>'}
        </div>
        """, unsafe_allow_html=True)
    
    # Q-Q Plot
    st.subheader("Q-Q Plot (Visual Normality Check)")
    fig, ax = plt.subplots(figsize=(8, 8))
    stats.probplot(norm_data, dist="norm", plot=ax)
    ax.set_title(f'Q-Q Plot: {norm_col}', fontsize=14)
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    
    # Interpretation
    with st.expander("📖 How to Interpret Normality Tests"):
        st.markdown("""
        **Interpretation Guide:**
        - **p-value > 0.05:** Fail to reject null hypothesis → Data is normally distributed
        - **p-value < 0.05:** Reject null hypothesis → Data is NOT normally distributed
        
        **Q-Q Plot Interpretation:**
        - Points follow diagonal line → Normal distribution
        - S-shaped pattern → Skewed distribution
        - Curved pattern → Heavy or light tails
        """)
    
    if st.button("➕ Add Normality Test to Report"):
        add_to_report(f"Normality Test for {norm_col}: Shapiro-Wilk p={shapiro_p:.4f}")
        st.success("Added!")

# ============================================
# 6. HYPOTHESIS TESTING (T-TEST, ANOVA, CHI-SQUARE, Z-TEST)
# ============================================
st.header("🧪 6. Hypothesis Testing")

test_type = st.selectbox("Select Statistical Test", [
    "📊 Independent T-Test (2 groups)",
    "🔄 Paired T-Test", 
    "📈 One-Sample T-Test",
    "📉 ANOVA (One-Way)",
    "📊 Two-Way ANOVA",
    "🔗 Chi-Square Test",
    "📐 Z-Test"
])

# Independent T-Test
if test_type == "📊 Independent T-Test (2 groups)":
    if numeric_cols and categorical_cols:
        st.subheader("Independent Samples T-Test")
        num = st.selectbox("Numeric variable (Dependent)", numeric_cols, key="ttest_num")
        cat = st.selectbox("Categorical variable (Independent - must have 2 groups)", categorical_cols, key="ttest_cat")
        
        groups = df[cat].dropna().unique()
        if len(groups) == 2:
            g1 = df[df[cat] == groups[0]][num].dropna()
            g2 = df[df[cat] == groups[1]][num].dropna()
            t_stat, p_val = ttest_ind(g1, g2)
            
            st.markdown(f"""
            <div class="metric-card">
                <b>📊 Independent T-Test Results</b><br><br>
                <b>Group 1 ({groups[0]})</b>: n = {len(g1)}, Mean = {g1.mean():.3f}, Std = {g1.std():.3f}<br>
                <b>Group 2 ({groups[1]})</b>: n = {len(g2)}, Mean = {g2.mean():.3f}, Std = {g2.std():.3f}<br><br>
                <b>T-Statistic:</b> {t_stat:.4f}<br>
                <b>P-Value:</b> {p_val:.4f}<br><br>
                {'✅ <span style="color: green;">REJECT Null Hypothesis: Significant difference between groups</span>' if p_val < 0.05 else '❌ <span style="color: red;">FAIL to reject Null: No significant difference</span>'}
            </div>
            """, unsafe_allow_html=True)
            
            # Visualization
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.bar([groups[0], groups[1]], [g1.mean(), g2.mean()], yerr=[g1.std(), g2.std()], capsize=10, color=['#2980B9', '#1B4F72'])
            ax.set_ylabel(num)
            ax.set_title(f'Comparison of {num} between {groups[0]} and {groups[1]}')
            st.pyplot(fig)
            
            if st.button("➕ Add T-Test to Report"):
                add_to_report(f"T-Test: {num} between {groups[0]} (n={len(g1)}, M={g1.mean():.2f}) and {groups[1]} (n={len(g2)}, M={g2.mean():.2f}), p={p_val:.4f}")
                st.success("Added!")
        else:
            st.warning(f"Selected column has {len(groups)} groups. T-test requires exactly 2 groups.")

# Paired T-Test
elif test_type == "🔄 Paired T-Test":
    if len(numeric_cols) >= 2:
        st.subheader("Paired Samples T-Test")
        st.info("Paired t-test compares two related measurements (e.g., before/after)")
        col1 = st.selectbox("First measurement", numeric_cols, key="paired1")
        col2 = st.selectbox("Second measurement", numeric_cols, key="paired2")
        
        paired_data = df[[col1, col2]].dropna()
        t_stat, p_val = ttest_rel(paired_data[col1], paired_data[col2])
        
        st.markdown(f"""
        <div class="metric-card">
            <b>🔄 Paired T-Test Results</b><br><br>
            <b>{col1}</b>: Mean = {paired_data[col1].mean():.3f}<br>
            <b>{col2}</b>: Mean = {paired_data[col2].mean():.3f}<br>
            <b>Difference</b>: {paired_data[col1].mean() - paired_data[col2].mean():.3f}<br><br>
            <b>T-Statistic:</b> {t_stat:.4f}<br>
            <b>P-Value:</b> {p_val:.4f}<br>
            {'✅ Significant difference between measurements' if p_val < 0.05 else '❌ No significant difference'}
        </div>
        """, unsafe_allow_html=True)

# One-Sample T-Test
elif test_type == "📈 One-Sample T-Test":
    if numeric_cols:
        st.subheader("One-Sample T-Test")
        num = st.selectbox("Select numeric column", numeric_cols, key="onesample")
        pop_mean = st.number_input("Hypothesized population mean", value=0.0, step=1.0)
        
        data = df[num].dropna()
        t_stat, p_val = ttest_1samp(data, pop_mean)
        
        st.markdown(f"""
        <div class="metric-card">
            <b>📈 One-Sample T-Test Results</b><br><br>
            <b>Sample Mean:</b> {data.mean():.3f}<br>
            <b>Hypothesized Mean:</b> {pop_mean}<br>
            <b>Sample Size:</b> {len(data)}<br><br>
            <b>T-Statistic:</b> {t_stat:.4f}<br>
            <b>P-Value:</b> {p_val:.4f}<br>
            {'✅ Sample mean is significantly different from hypothesized mean' if p_val < 0.05 else '❌ No significant difference from hypothesized mean'}
        </div>
        """, unsafe_allow_html=True)

# ANOVA
elif test_type == "📉 ANOVA (One-Way)":
    if numeric_cols and categorical_cols:
        st.subheader("One-Way ANOVA")
        num = st.selectbox("Numeric variable", numeric_cols, key="anova_num")
        cat = st.selectbox("Categorical variable (3+ groups)", categorical_cols, key="anova_cat")
        
        groups = df[cat].dropna().unique()
        if len(groups) >= 3:
            group_data = [df[df[cat] == g][num].dropna().values for g in groups]
            f_stat, p_val = f_oneway(*group_data)
            
            st.markdown(f"""
            <div class="metric-card">
                <b>📉 One-Way ANOVA Results</b><br><br>
                <b>Number of groups:</b> {len(groups)}<br>
                <b>Groups:</b> {', '.join(str(g) for g in groups)}<br><br>
                <b>F-Statistic:</b> {f_stat:.4f}<br>
                <b>P-Value:</b> {p_val:.4f}<br><br>
                {'✅ REJECT Null: Significant difference among groups' if p_val < 0.05 else '❌ FAIL to reject: No significant difference'}
            </div>
            """, unsafe_allow_html=True)
            
            # Box plot
            fig, ax = plt.subplots(figsize=(10, 6))
            df.boxplot(column=num, by=cat, ax=ax)
            ax.set_title(f'Distribution of {num} by {cat}')
            st.pyplot(fig)
            
            if st.button("➕ Add ANOVA to Report"):
                add_to_report(f"ANOVA: {num} across {len(groups)} groups, F={f_stat:.3f}, p={p_val:.4f}")
                st.success("Added!")
        else:
            st.warning(f"Need 3+ groups. Found {len(groups)}")

# Two-Way ANOVA
elif test_type == "📊 Two-Way ANOVA":
    if len(numeric_cols) >= 1 and len(categorical_cols) >= 2:
        st.subheader("Two-Way ANOVA")
        num = st.selectbox("Numeric variable", numeric_cols, key="twoway_num")
        cat1 = st.selectbox("First categorical variable", categorical_cols, key="twoway_cat1")
        cat2 = st.selectbox("Second categorical variable", categorical_cols, key="twoway_cat2")
        
        from statsmodels.formula.api import ols
        model = ols(f'{num} ~ C({cat1}) * C({cat2})', data=df).fit()
        anova_table = sm.stats.anova_lm(model, typ=2)
        st.dataframe(anova_table)

# Chi-Square
elif test_type == "🔗 Chi-Square Test":
    if len(categorical_cols) >= 2:
        st.subheader("Chi-Square Test of Independence")
        cat1 = st.selectbox("First categorical variable", categorical_cols, key="chi1")
        cat2 = st.selectbox("Second categorical variable", categorical_cols, key="chi2")
        
        contingency = pd.crosstab(df[cat1], df[cat2])
        chi2, p_val, dof, expected = chi2_contingency(contingency)
        
        st.markdown(f"""
        <div class="metric-card">
            <b>🔗 Chi-Square Test Results</b><br><br>
            <b>Chi-Square Statistic:</b> {chi2:.4f}<br>
            <b>Degrees of Freedom:</b> {dof}<br>
            <b>P-Value:</b> {p_val:.4f}<br><br>
            {'✅ REJECT Null: Variables are related (dependent)' if p_val < 0.05 else '❌ FAIL to reject: Variables are independent'}
        </div>
        """, unsafe_allow_html=True)
        
        st.subheader("Contingency Table")
        st.dataframe(contingency, use_container_width=True)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(contingency, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_title(f'Heatmap: {cat1} vs {cat2}')
        st.pyplot(fig)

# Z-Test
elif test_type == "📐 Z-Test":
    if numeric_cols:
        st.subheader("Z-Test (for large samples, n > 30)")
        num = st.selectbox("Select numeric column", numeric_cols, key="ztest")
        pop_mean = st.number_input("Hypothesized population mean", value=0.0)
        
        data = df[num].dropna()
        import math
        z_stat = (data.mean() - pop_mean) / (data.std() / math.sqrt(len(data)))
        from scipy.stats import norm
        p_val = 2 * (1 - norm.cdf(abs(z_stat)))
        
        st.markdown(f"""
        <div class="metric-card">
            <b>📐 Z-Test Results</b><br><br>
            <b>Sample Mean:</b> {data.mean():.3f}<br>
            <b>Sample Size:</b> {len(data)}<br><br>
            <b>Z-Statistic:</b> {z_stat:.4f}<br>
            <b>P-Value:</b> {p_val:.4f}<br>
            {'✅ Significant difference from hypothesized mean' if p_val < 0.05 else '❌ No significant difference'}
        </div>
        """, unsafe_allow_html=True)

# ============================================
# 7. CORRELATION ANALYSIS
# ============================================
if len(numeric_cols) >= 2:
    st.header("📈 7. Correlation Analysis")
    
    corr_type = st.selectbox("Select correlation method", ["Pearson", "Spearman", "Kendall"])
    
    if corr_type == "Pearson":
        corr_matrix = df[numeric_cols].corr(method='pearson')
    elif corr_type == "Spearman":
        corr_matrix = df[numeric_cols].corr(method='spearman')
    else:
        corr_matrix = df[numeric_cols].corr(method='kendall')
    
    fig, ax = plt.subplots(figsize=(12, 8))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0, fmt='.2f', 
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title(f'{corr_type} Correlation Matrix', fontsize=14)
    st.pyplot(fig)
    
    # Strongest correlations
    st.subheader("Strongest Correlations")
    corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_pairs.append({
                'Variable 1': corr_matrix.columns[i],
                'Variable 2': corr_matrix.columns[j],
                'Correlation': corr_matrix.iloc[i, j]
            })
    corr_df = pd.DataFrame(corr_pairs).sort_values('Correlation', key=abs, ascending=False)
    st.dataframe(corr_df.head(10), use_container_width=True)
    
    if st.button("➕ Add Correlation to Report"):
        add_to_report(f"Correlation Analysis: Strongest correlation is {corr_df.iloc[0]['Variable 1']} vs {corr_df.iloc[0]['Variable 2']} = {corr_df.iloc[0]['Correlation']:.3f}")
        st.success("Added!")

# ============================================
# 8. LINEAR REGRESSION
# ============================================
st.header("📉 8. Linear Regression")

if len(numeric_cols) >= 2:
    reg_type = st.selectbox("Select regression type", ["Simple Linear Regression", "Multiple Linear Regression"])
    
    if reg_type == "Simple Linear Regression":
        col1, col2 = st.columns(2)
        with col1:
            x_col = st.selectbox("Predictor Variable (X)", numeric_cols, key="reg_x")
        with col2:
            y_col = st.selectbox("Target Variable (Y)", numeric_cols, key="reg_y")
        
        if x_col and y_col and x_col != y_col:
            reg_data = df[[x_col, y_col]].dropna()
            slope, intercept, r_value, p_value, std_err = linregress(reg_data[x_col], reg_data[y_col])
            
            st.markdown(f"""
            <div class="metric-card">
                <b>📉 Regression Results</b><br><br>
                <b>Equation:</b> {y_col} = {slope:.4f} × {x_col} + {intercept:.4f}<br>
                <b>R-squared (R²):</b> {r_value**2:.4f}<br>
                <b>P-value:</b> {p_value:.4f}<br>
                <b>Standard Error:</b> {std_err:.4f}<br><br>
                {'✅ Model is statistically significant' if p_value < 0.05 else '❌ Model is not significant'}
            </div>
            """, unsafe_allow_html=True)
            
            # Plot
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.scatter(reg_data[x_col], reg_data[y_col], alpha=0.5, label='Actual Data', color='#2980B9')
            ax.plot(reg_data[x_col], slope * reg_data[x_col] + intercept, color='red', linewidth=2, label='Regression Line')
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.set_title(f'Linear Regression: {y_col} vs {x_col}')
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
    
    else:
        st.subheader("Multiple Linear Regression")
        st.info("Select one target variable and multiple predictors")
        y_col = st.selectbox("Target Variable (Y)", numeric_cols, key="multi_y")
        x_cols = st.multiselect("Predictor Variables (X)", [c for c in numeric_cols if c != y_col], key="multi_x")
        
        if y_col and len(x_cols) >= 2:
            from sklearn.linear_model import LinearRegression
            X = df[x_cols].dropna()
            y = df.loc[X.index, y_col]
            
            model = LinearRegression()
            model.fit(X, y)
            
            st.markdown(f"""
            <div class="metric-card">
                <b>📉 Multiple Linear Regression Results</b><br><br>
                <b>R-squared (R²):</b> {model.score(X, y):.4f}<br><br>
                <b>Coefficients:</b><br>
            </div>
            """, unsafe_allow_html=True)
            
            coef_df = pd.DataFrame({'Variable': x_cols, 'Coefficient': model.coef_, 'Impact': ['Positive' if c > 0 else 'Negative' for c in model.coef_]})
            st.dataframe(coef_df)

# ============================================
# 9. TIME SERIES ANALYSIS
# ============================================
st.header("📈 9. Time Series Analysis")

date_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
if not date_cols and 'date' in df.columns:
    date_cols = ['date']

if date_cols:
    time_col = st.selectbox("Select date column", date_cols)
    time_num_col = st.selectbox("Select numeric column for trend analysis", numeric_cols)
    
    df[time_col] = pd.to_datetime(df[time_col])
    time_data = df.set_index(time_col)[time_num_col].sort_index()
    
    # Line plot
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(time_data.index, time_data.values, color='#2980B9', linewidth=2, marker='o', markersize=3)
    ax.set_title(f'{time_num_col} Over Time', fontsize=14)
    ax.set_xlabel('Date')
    ax.set_ylabel(time_num_col)
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    st.pyplot(fig)
    
    # Rolling average
    window = st.slider("Rolling average window (days)", 3, 30, 7)
    rolling_avg = time_data.rolling(window=window).mean()
    
    fig2, ax2 = plt.subplots(figsize=(14, 6))
    ax2.plot(time_data.index, time_data.values, alpha=0.5, label='Original', color='gray')
    ax2.plot(rolling_avg.index, rolling_avg.values, color='red', linewidth=2, label=f'{window}-day Rolling Average')
    ax2.set_title(f'{time_num_col} with {window}-Day Rolling Average')
    ax2.legend()
    plt.xticks(rotation=45)
    st.pyplot(fig2)

# ============================================
# FOOTER
# ============================================
st.markdown(f"""
<div class="footer">
    <p><strong>Complete Data Analysis Toolkit</strong> | SRH University Heidelberg</p>
    <p>Ananya Edara (ID: 100008684) | M.Sc. Computer Science - Big Data & Artificial Intelligence</p>
    <p>Tools & Methods of Data Analysis | Summer Semester 2026</p>
    <p>All statistical methods covered: Descriptive Stats | Normality | T-Test | ANOVA | Chi-Square | Z-Test | Correlation | Regression | Time Series</p>
</div>
""", unsafe_allow_html=True)

print("✅ Toolkit code written successfully!")
