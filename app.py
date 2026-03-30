import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MaternAI · Risk Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CUSTOM CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@300;400;500;600;700&family=Share+Tech+Mono&display=swap');

/* ── Root Variables ── */
:root {
    --neon-cyan:    #00f5ff;
    --neon-pink:    #ff007f;
    --neon-green:   #39ff14;
    --neon-purple:  #bf5fff;
    --bg-dark:      #020814;
    --bg-card:      #040d1a;
    --bg-panel:     #071428;
    --border-glow:  rgba(0,245,255,0.25);
    --text-primary: #e8f4ff;
    --text-muted:   #5a8a9f;
}

/* ── Global Reset ── */
.stApp {
    background: var(--bg-dark);
    background-image:
        radial-gradient(ellipse 80% 50% at 50% -20%, rgba(0,245,255,0.06) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 80% 80%, rgba(191,95,255,0.04) 0%, transparent 50%),
        linear-gradient(180deg, #020814 0%, #030a16 100%);
    font-family: 'Rajdhani', sans-serif;
    color: var(--text-primary);
}

/* ── Hide Streamlit Branding ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--bg-panel) !important;
    border-right: 1px solid var(--border-glow);
    box-shadow: 4px 0 30px rgba(0,245,255,0.05);
}
[data-testid="stSidebar"]::before {
    content: '';
    position: absolute;
    top: 0; right: 0; width: 1px; height: 100%;
    background: linear-gradient(180deg, transparent, var(--neon-cyan), transparent);
}

/* ── Titles ── */
h1, h2, h3 {
    font-family: 'Orbitron', sans-serif !important;
    letter-spacing: 0.05em;
}

/* ── Hero Header ── */
.hero-header {
    text-align: center;
    padding: 2.5rem 1rem 2rem;
    position: relative;
}
.hero-header h1 {
    font-family: 'Orbitron', sans-serif;
    font-size: clamp(2rem, 5vw, 3.5rem);
    font-weight: 900;
    background: linear-gradient(135deg, var(--neon-cyan) 0%, #ffffff 50%, var(--neon-purple) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    text-shadow: none;
    filter: drop-shadow(0 0 30px rgba(0,245,255,0.4));
}
.hero-header .subtitle {
    font-family: 'Share Tech Mono', monospace;
    color: var(--text-muted);
    font-size: 0.9rem;
    letter-spacing: 0.2em;
    margin-top: 0.5rem;
}
.hero-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--neon-cyan), var(--neon-purple), transparent);
    margin: 1rem auto;
    max-width: 600px;
    box-shadow: 0 0 10px rgba(0,245,255,0.5);
}

/* ── Metric Cards ── */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border-glow);
    border-radius: 12px;
    padding: 1.5rem;
    text-align: center;
    position: relative;
    overflow: hidden;
    transition: all 0.3s ease;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--neon-cyan), var(--neon-purple));
}
.metric-card:hover {
    border-color: rgba(0,245,255,0.5);
    box-shadow: 0 0 25px rgba(0,245,255,0.15);
    transform: translateY(-2px);
}
.metric-value {
    font-family: 'Orbitron', sans-serif;
    font-size: 2.2rem;
    font-weight: 700;
    color: var(--neon-cyan);
    text-shadow: 0 0 15px rgba(0,245,255,0.6);
}
.metric-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.75rem;
    color: var(--text-muted);
    letter-spacing: 0.15em;
    margin-top: 0.3rem;
    text-transform: uppercase;
}

/* ── Section Headers ── */
.section-header {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin: 2rem 0 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid rgba(0,245,255,0.15);
}
.section-header h2 {
    font-family: 'Orbitron', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--neon-cyan);
    margin: 0;
    letter-spacing: 0.1em;
}
.section-tag {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    color: var(--neon-purple);
    background: rgba(191,95,255,0.1);
    border: 1px solid rgba(191,95,255,0.3);
    padding: 2px 8px;
    border-radius: 3px;
    letter-spacing: 0.1em;
}

/* ── Glass Panel ── */
.glass-panel {
    background: rgba(4,13,26,0.8);
    border: 1px solid var(--border-glow);
    border-radius: 16px;
    padding: 1.5rem;
    backdrop-filter: blur(10px);
    margin-bottom: 1rem;
}

/* ── Risk Prediction Result ── */
.risk-high {
    background: linear-gradient(135deg, rgba(255,0,127,0.1), rgba(255,0,0,0.05));
    border: 1px solid rgba(255,0,127,0.4);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    box-shadow: 0 0 40px rgba(255,0,127,0.15), inset 0 1px 0 rgba(255,255,255,0.05);
}
.risk-mid {
    background: linear-gradient(135deg, rgba(255,165,0,0.1), rgba(255,100,0,0.05));
    border: 1px solid rgba(255,165,0,0.4);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    box-shadow: 0 0 40px rgba(255,165,0,0.15), inset 0 1px 0 rgba(255,255,255,0.05);
}
.risk-low {
    background: linear-gradient(135deg, rgba(57,255,20,0.1), rgba(0,200,100,0.05));
    border: 1px solid rgba(57,255,20,0.4);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    box-shadow: 0 0 40px rgba(57,255,20,0.15), inset 0 1px 0 rgba(255,255,255,0.05);
}
.risk-label {
    font-family: 'Orbitron', sans-serif;
    font-size: 2.5rem;
    font-weight: 900;
    margin: 0.5rem 0;
    letter-spacing: 0.1em;
}
.risk-description {
    font-family: 'Rajdhani', sans-serif;
    font-size: 1rem;
    color: var(--text-muted);
    margin-top: 0.5rem;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, rgba(0,245,255,0.15), rgba(191,95,255,0.15)) !important;
    border: 1px solid var(--neon-cyan) !important;
    color: var(--neon-cyan) !important;
    font-family: 'Orbitron', sans-serif !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.1em !important;
    border-radius: 8px !important;
    transition: all 0.3s ease !important;
    text-transform: uppercase !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, rgba(0,245,255,0.3), rgba(191,95,255,0.3)) !important;
    box-shadow: 0 0 20px rgba(0,245,255,0.3) !important;
    transform: translateY(-1px) !important;
}

/* ── Sliders ── */
.stSlider [data-baseweb="slider"] {
    padding: 0 0.5rem;
}

/* ── Select boxes ── */
.stSelectbox [data-baseweb="select"] > div {
    background: var(--bg-card) !important;
    border-color: var(--border-glow) !important;
    color: var(--text-primary) !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-panel);
    border-bottom: 1px solid var(--border-glow);
    gap: 0;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Orbitron', sans-serif !important;
    font-size: 0.7rem !important;
    letter-spacing: 0.08em !important;
    color: var(--text-muted) !important;
    background: transparent !important;
    border-bottom: 2px solid transparent !important;
}
.stTabs [aria-selected="true"] {
    color: var(--neon-cyan) !important;
    border-bottom-color: var(--neon-cyan) !important;
}

/* ── Dataframe ── */
.stDataFrame {
    border: 1px solid var(--border-glow) !important;
    border-radius: 8px !important;
}

/* ── Sidebar labels ── */
.stSidebar label, [data-testid="stSidebar"] .stMarkdown p {
    font-family: 'Rajdhani', sans-serif !important;
    color: var(--text-primary) !important;
    font-size: 0.95rem !important;
}

/* ── Accuracy Badge ── */
.accuracy-badge {
    display: inline-block;
    font-family: 'Orbitron', sans-serif;
    font-size: 1.8rem;
    font-weight: 900;
    padding: 0.5rem 1.5rem;
    border-radius: 8px;
    background: rgba(0,245,255,0.08);
    border: 1px solid rgba(0,245,255,0.3);
    color: var(--neon-cyan);
    text-shadow: 0 0 20px rgba(0,245,255,0.5);
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-dark); }
::-webkit-scrollbar-thumb { background: rgba(0,245,255,0.3); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--neon-cyan); }

/* ── Animated scan line ── */
@keyframes scanline {
    0%   { top: -10%; }
    100% { top: 110%; }
}
.scanline-overlay {
    position: fixed; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, rgba(0,245,255,0.15), transparent);
    animation: scanline 8s linear infinite;
    pointer-events: none;
    z-index: 9999;
}
</style>

<div class="scanline-overlay"></div>
""", unsafe_allow_html=True)


# ─── LOAD & CACHE DATA ────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("Maternal_Health_Risk_Data_Set.csv")
    return df

@st.cache_resource
def train_models(df):
    X = df[['Age','SystolicBP','DiastolicBP','BS','BodyTemp','HeartRate']]
    y = df['RiskLevel']

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    results = {}

    for test_size in [0.2, 0.3, 0.4]:
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_enc, test_size=test_size, random_state=0)

        # Logistic Regression
        lr = LogisticRegression(max_iter=1000)
        lr.fit(X_train, y_train)
        lr_acc = accuracy_score(y_test, lr.predict(X_test))

        # Decision Tree
        dt = DecisionTreeClassifier(random_state=0)
        dt.fit(X_train, y_train)
        dt_acc = accuracy_score(y_test, dt.predict(X_test))

        results[test_size] = {'LR': lr_acc, 'DT': dt_acc}

    # Final models with best split (0.2)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_enc, test_size=0.2, random_state=0)

    rf = RandomForestClassifier(n_estimators=100, random_state=0)
    rf.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_test))

    lr_final = LogisticRegression(max_iter=1000)
    lr_final.fit(X_train, y_train)

    dt_final = DecisionTreeClassifier(random_state=0)
    dt_final.fit(X_train, y_train)

    # Confusion matrix for DT
    dt_preds = dt_final.predict(X_test)
    cm = confusion_matrix(y_test, dt_preds)

    return {
        'results': results,
        'rf_acc': rf_acc,
        'le': le,
        'scaler': scaler,
        'lr': lr_final,
        'dt': dt_final,
        'rf': rf,
        'cm': cm,
        'X_test': X_test,
        'y_test': y_test,
        'feature_importance': rf.feature_importances_
    }


# ─── PLOTLY THEME ─────────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(4,13,26,0.8)',
    font=dict(family='Rajdhani', color='#5a8a9f', size=12),
    xaxis=dict(gridcolor='rgba(0,245,255,0.06)', linecolor='rgba(0,245,255,0.15)', tickfont_color='#5a8a9f'),
    yaxis=dict(gridcolor='rgba(0,245,255,0.06)', linecolor='rgba(0,245,255,0.15)', tickfont_color='#5a8a9f'),
    margin=dict(l=20, r=20, t=40, b=20),
)


# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 1.5rem;">
        <div style="font-family:'Orbitron',sans-serif; font-size:1.1rem; font-weight:900;
                    background:linear-gradient(135deg,#00f5ff,#bf5fff);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                    background-clip:text;">
            🧬 MaternAI
        </div>
        <div style="font-family:'Share Tech Mono',monospace; font-size:0.65rem;
                    color:#3a6a7f; letter-spacing:0.2em; margin-top:0.3rem;">
            RISK · PREDICTION · SYSTEM
        </div>
        <div style="height:1px; background:linear-gradient(90deg,transparent,#00f5ff,transparent);
                    margin:1rem 0; opacity:0.4;"></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**📂 Data Source**")
    data_source = st.radio("", ["Use Built-in Dataset", "Upload CSV"], label_visibility="collapsed")

    df = None
    if data_source == "Upload CSV":
        uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
        if uploaded:
            df = pd.read_csv(uploaded)
            st.success(f"✓ Loaded {len(df)} records")
    else:
        try:
            df = load_data()
            st.success(f"✓ {len(df)} records loaded")
        except:
            st.error("Place CSV in app directory")

    st.markdown("---")
    st.markdown("**⚙️ Model Selection**")
    selected_model = st.selectbox("", ["Decision Tree", "Logistic Regression", "Random Forest"],
                                   label_visibility="collapsed")

    st.markdown("**🔬 Train/Test Split**")
    test_split = st.select_slider("", options=[0.2, 0.3, 0.4],
                                   value=0.2, label_visibility="collapsed")

    st.markdown("---")
    st.markdown("""
    <div style="font-family:'Share Tech Mono',monospace; font-size:0.65rem;
                color:#3a6a7f; text-align:center; letter-spacing:0.1em; padding: 0.5rem 0;">
        FEATURES USED<br>
        <span style="color:#00f5ff; margin-top:0.3rem; display:block;">
        AGE · SYSTOLICBP · DIASTOLICBP<br>
        BLOODSUGAR · BODYTEMP · HEARTRATE
        </span>
    </div>
    """, unsafe_allow_html=True)


# ─── HERO HEADER ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <h1>MATERNAL HEALTH RISK ANALYSIS</h1>
    <div class="hero-divider"></div>
    <div class="subtitle">⬡ MACHINE LEARNING · PREDICTIVE DIAGNOSTICS · CLINICAL INTELLIGENCE ⬡</div>
</div>
""", unsafe_allow_html=True)


# ─── MAIN CONTENT ─────────────────────────────────────────────────────────────
if df is None:
    st.warning("⚠️ No data loaded. Place `Maternal_Health_Risk_Data_Set.csv` in the app directory or upload via sidebar.")
    st.stop()

models_data = train_models(df)
le = models_data['le']
scaler = models_data['scaler']


# ─── KPI METRICS ──────────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)

risk_counts = df['RiskLevel'].value_counts()
high_risk = risk_counts.get('high risk', 0)
mid_risk  = risk_counts.get('mid risk', 0)
low_risk  = risk_counts.get('low risk', 0)

dt_best_acc = models_data['results'][0.2]['DT']
rf_acc      = models_data['rf_acc']

metrics = [
    (str(len(df)), "TOTAL PATIENTS"),
    (str(high_risk), "HIGH RISK"),
    (str(mid_risk), "MID RISK"),
    (f"{dt_best_acc:.1%}", "DT ACCURACY"),
    (f"{rf_acc:.1%}", "RF ACCURACY"),
]

for col, (val, label) in zip([col1,col2,col3,col4,col5], metrics):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{val}</div>
            <div class="metric-label">{label}</div>
        </div>
        """, unsafe_allow_html=True)


# ─── TABS ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊  DATASET EXPLORER",
    "🤖  MODEL PERFORMANCE",
    "🔮  RISK PREDICTOR",
    "📈  FEATURE ANALYSIS"
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — DATASET EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header"><h2>DATA OVERVIEW</h2><span class="section-tag">EDA</span></div>', unsafe_allow_html=True)

    col_a, col_b = st.columns([1, 1])

    with col_a:
        # Risk Distribution Donut
        risk_df = df['RiskLevel'].value_counts().reset_index()
        risk_df.columns = ['Risk Level', 'Count']
        colors = ['#ff007f', '#ff8c00', '#39ff14']

        fig_donut = go.Figure(go.Pie(
            labels=risk_df['Risk Level'],
            values=risk_df['Count'],
            hole=0.65,
            marker=dict(colors=colors, line=dict(color='#020814', width=3)),
            textfont=dict(family='Rajdhani', size=13),
            hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>'
        ))
        fig_donut.add_annotation(text="RISK<br>DIST.", x=0.5, y=0.5,
                                  font=dict(family='Orbitron', size=12, color='#5a8a9f'),
                                  showarrow=False)
        fig_donut.update_layout(**PLOTLY_LAYOUT, title=dict(
            text="Risk Level Distribution", font=dict(family='Orbitron', color='#00f5ff', size=13)))
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_b:
        # Age distribution by risk
        fig_age = px.violin(df, x='RiskLevel', y='Age', color='RiskLevel',
                             color_discrete_map={'high risk': '#ff007f', 'mid risk': '#ff8c00', 'low risk': '#39ff14'},
                             box=True)
        fig_age.update_layout(**PLOTLY_LAYOUT, showlegend=False,
                               title=dict(text="Age Distribution by Risk Level",
                                          font=dict(family='Orbitron', color='#00f5ff', size=13)))
        st.plotly_chart(fig_age, use_container_width=True)

    # Correlation Heatmap
    st.markdown('<div class="section-header"><h2>CORRELATION MATRIX</h2><span class="section-tag">STATS</span></div>', unsafe_allow_html=True)

    num_df = df[['Age','SystolicBP','DiastolicBP','BS','BodyTemp','HeartRate']]
    corr = num_df.corr()

    fig_heat = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.columns,
        colorscale=[[0,'#0d0d2b'],[0.5,'#00f5ff'],[1,'#bf5fff']],
        text=np.round(corr.values, 2),
        texttemplate='%{text}',
        textfont=dict(size=11, family='Share Tech Mono'),
        hovertemplate='%{x} × %{y}: %{z:.2f}<extra></extra>',
        zmin=-1, zmax=1
    ))
    fig_heat.update_layout(**PLOTLY_LAYOUT,
                            title=dict(text="Feature Correlation Heatmap",
                                       font=dict(family='Orbitron', color='#00f5ff', size=13)),
                            height=380)
    st.plotly_chart(fig_heat, use_container_width=True)

    # Raw Data
    with st.expander("🗃️  VIEW RAW DATA"):
        st.dataframe(df, use_container_width=True, height=300)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header"><h2>ACCURACY COMPARISON</h2><span class="section-tag">METRICS</span></div>', unsafe_allow_html=True)

    # Accuracy across splits
    splits = [0.2, 0.3, 0.4]
    lr_accs = [models_data['results'][s]['LR'] for s in splits]
    dt_accs = [models_data['results'][s]['DT'] for s in splits]
    split_labels = ['80/20', '70/30', '60/40']

    fig_acc = go.Figure()
    fig_acc.add_trace(go.Scatter(
        x=split_labels, y=[v*100 for v in lr_accs],
        mode='lines+markers', name='Logistic Regression',
        line=dict(color='#bf5fff', width=2.5),
        marker=dict(size=10, color='#bf5fff', line=dict(width=2, color='white')),
    ))
    fig_acc.add_trace(go.Scatter(
        x=split_labels, y=[v*100 for v in dt_accs],
        mode='lines+markers', name='Decision Tree',
        line=dict(color='#00f5ff', width=2.5),
        marker=dict(size=10, color='#00f5ff', line=dict(width=2, color='white')),
    ))
    fig_acc.add_hline(y=models_data['rf_acc']*100, line_dash='dot',
                       line_color='#39ff14', annotation_text=f"RF: {models_data['rf_acc']:.1%}",
                       annotation_font=dict(color='#39ff14', family='Share Tech Mono'))
    fig_acc.update_layout(**PLOTLY_LAYOUT, height=350,
                           yaxis_title='Accuracy (%)', xaxis_title='Train/Test Split',
                           legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#e8f4ff')),
                           title=dict(text="Model Accuracy Across Different Splits",
                                      font=dict(family='Orbitron', color='#00f5ff', size=13)))
    st.plotly_chart(fig_acc, use_container_width=True)

    # Current model performance
    col_m1, col_m2, col_m3 = st.columns(3)
    model_accs = {
        'Decision Tree':      models_data['results'][test_split]['DT'],
        'Logistic Regression': models_data['results'][test_split]['LR'],
        'Random Forest':      models_data['rf_acc'],
    }
    selected_acc = model_accs[selected_model]

    with col_m1:
        st.markdown(f"""
        <div class="glass-panel" style="text-align:center">
            <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#5a8a9f;letter-spacing:0.15em;">SELECTED MODEL</div>
            <div style="font-family:'Orbitron',sans-serif;font-size:1.1rem;color:#00f5ff;margin:0.5rem 0;">{selected_model.upper()}</div>
        </div>
        """, unsafe_allow_html=True)
    with col_m2:
        st.markdown(f"""
        <div class="glass-panel" style="text-align:center">
            <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#5a8a9f;letter-spacing:0.15em;">TEST SPLIT</div>
            <div style="font-family:'Orbitron',sans-serif;font-size:1.1rem;color:#bf5fff;margin:0.5rem 0;">{int(test_split*100)}% TEST</div>
        </div>
        """, unsafe_allow_html=True)
    with col_m3:
        st.markdown(f"""
        <div class="glass-panel" style="text-align:center">
            <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#5a8a9f;letter-spacing:0.15em;">ACCURACY</div>
            <div class="accuracy-badge">{selected_acc:.2%}</div>
        </div>
        """, unsafe_allow_html=True)

    # Confusion Matrix
    st.markdown('<div class="section-header"><h2>CONFUSION MATRIX</h2><span class="section-tag">DECISION TREE · 80/20</span></div>', unsafe_allow_html=True)

    cm = models_data['cm']
    class_names = le.classes_

    fig_cm = go.Figure(go.Heatmap(
        z=cm, x=class_names, y=class_names,
        text=cm, texttemplate='<b>%{text}</b>',
        textfont=dict(size=16, family='Orbitron'),
        colorscale=[[0,'#020814'],[0.5,'rgba(0,245,255,0.3)'],[1,'#00f5ff']],
        hovertemplate='Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>',
        showscale=False
    ))
    fig_cm.update_layout(**PLOTLY_LAYOUT, height=350,
                          xaxis_title='Predicted', yaxis_title='Actual',
                          title=dict(text="Decision Tree Confusion Matrix",
                                     font=dict(family='Orbitron', color='#00f5ff', size=13)))
    st.plotly_chart(fig_cm, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — RISK PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header"><h2>PATIENT RISK ASSESSMENT</h2><span class="section-tag">LIVE INFERENCE</span></div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="font-family:'Share Tech Mono',monospace; font-size:0.75rem; color:#3a6a7f;
                letter-spacing:0.1em; margin-bottom:1.5rem;">
        ▶ ENTER PATIENT VITALS TO GENERATE RISK PREDICTION
    </div>
    """, unsafe_allow_html=True)

    col_p1, col_p2 = st.columns([1.2, 0.8])

    with col_p1:
        c1, c2 = st.columns(2)
        with c1:
            age         = st.slider("🗓️ Age (years)",      10, 70, 25)
            systolic_bp = st.slider("💉 Systolic BP",      70, 180, 120)
            diastolic_bp= st.slider("💉 Diastolic BP",     40, 120, 80)
        with c2:
            bs          = st.slider("🩸 Blood Sugar (mmol/L)", 4.0, 20.0, 7.0, 0.1)
            body_temp   = st.slider("🌡️ Body Temp (°F)",   96.0, 104.0, 98.0, 0.1)
            heart_rate  = st.slider("💓 Heart Rate (bpm)", 50, 100, 70)

        predict_btn = st.button("⬡  ANALYZE RISK LEVEL  ⬡", use_container_width=True)

    with col_p2:
        if predict_btn:
            input_data = np.array([[age, systolic_bp, diastolic_bp, bs, body_temp, heart_rate]])
            input_scaled = scaler.transform(input_data)

            model_map = {
                'Decision Tree':       models_data['dt'],
                'Logistic Regression': models_data['lr'],
                'Random Forest':       models_data['rf'],
            }
            model = model_map[selected_model]
            pred_enc = model.predict(input_scaled)[0]
            pred_label = le.inverse_transform([pred_enc])[0]

            proba = None
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(input_scaled)[0]

            if pred_label == 'high risk':
                css_cls = 'risk-high'
                icon = '🔴'
                color = '#ff007f'
                desc = "Immediate clinical attention recommended."
            elif pred_label == 'mid risk':
                css_cls = 'risk-mid'
                icon = '🟡'
                color = '#ff8c00'
                desc = "Regular monitoring & follow-up advised."
            else:
                css_cls = 'risk-low'
                icon = '🟢'
                color = '#39ff14'
                desc = "Normal range. Continue routine check-ups."

            st.markdown(f"""
            <div class="{css_cls}">
                <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;
                            color:rgba(255,255,255,0.4);letter-spacing:0.2em;">PREDICTION RESULT</div>
                <div class="risk-label" style="color:{color};">{icon} {pred_label.upper()}</div>
                <div class="risk-description">{desc}</div>
                <div style="margin-top:1rem;font-family:'Share Tech Mono',monospace;
                            font-size:0.65rem;color:rgba(255,255,255,0.3);">
                    MODEL: {selected_model.upper()}
                </div>
            </div>
            """, unsafe_allow_html=True)

            if proba is not None:
                st.markdown("<br>", unsafe_allow_html=True)
                classes = le.classes_
                prob_fig = go.Figure(go.Bar(
                    x=classes, y=proba*100,
                    marker=dict(
                        color=['#ff007f' if c=='high risk' else '#ff8c00' if c=='mid risk' else '#39ff14'
                               for c in classes],
                        line=dict(width=0)
                    ),
                    text=[f"{v:.1f}%" for v in proba*100],
                    textposition='outside',
                    textfont=dict(family='Orbitron', size=10, color='white'),
                ))
                prob_fig.update_layout(**PLOTLY_LAYOUT, height=220,
                                        yaxis_title='Probability (%)',
                                        yaxis_range=[0,110],
                                        title=dict(text="Class Probabilities",
                                                   font=dict(family='Orbitron', color='#00f5ff', size=11)))
                st.plotly_chart(prob_fig, use_container_width=True)
        else:
            st.markdown("""
            <div style="display:flex; flex-direction:column; align-items:center; justify-content:center;
                        height:300px; border:1px dashed rgba(0,245,255,0.2); border-radius:16px;
                        background:rgba(4,13,26,0.5);">
                <div style="font-size:3rem; margin-bottom:1rem; opacity:0.4;">🧬</div>
                <div style="font-family:'Orbitron',sans-serif; font-size:0.75rem;
                            color:#3a6a7f; letter-spacing:0.15em; text-align:center;">
                    AWAITING INPUT<br><br>
                    <span style="font-size:0.65rem; font-family:'Share Tech Mono',monospace;">
                    ADJUST VITALS &amp; CLICK ANALYZE
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — FEATURE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header"><h2>FEATURE IMPORTANCE</h2><span class="section-tag">RANDOM FOREST</span></div>', unsafe_allow_html=True)

    features = ['Age','SystolicBP','DiastolicBP','BS','BodyTemp','HeartRate']
    importances = models_data['feature_importance']
    feat_df = pd.DataFrame({'Feature': features, 'Importance': importances})
    feat_df = feat_df.sort_values('Importance', ascending=True)

    fig_feat = go.Figure(go.Bar(
        x=feat_df['Importance']*100,
        y=feat_df['Feature'],
        orientation='h',
        marker=dict(
            color=feat_df['Importance']*100,
            colorscale=[[0,'#040d1a'],[0.4,'#0d4f6b'],[1,'#00f5ff']],
            line=dict(width=0),
        ),
        text=[f"{v:.1f}%" for v in feat_df['Importance']*100],
        textposition='outside',
        textfont=dict(family='Share Tech Mono', size=11, color='white'),
    ))
    fig_feat.update_layout(**PLOTLY_LAYOUT, height=380,
                            xaxis_title='Importance (%)',
                            title=dict(text="Feature Importance (Random Forest)",
                                       font=dict(family='Orbitron', color='#00f5ff', size=13)))
    st.plotly_chart(fig_feat, use_container_width=True)

    # Box plots
    st.markdown('<div class="section-header"><h2>VITAL DISTRIBUTIONS</h2><span class="section-tag">BY RISK LEVEL</span></div>', unsafe_allow_html=True)

    feature_sel = st.selectbox("Select Feature", features, label_visibility="collapsed")

    fig_box = px.box(df, x='RiskLevel', y=feature_sel, color='RiskLevel',
                      color_discrete_map={'high risk': '#ff007f', 'mid risk': '#ff8c00', 'low risk': '#39ff14'},
                      points='outliers')
    fig_box.update_layout(**PLOTLY_LAYOUT, showlegend=False,
                           title=dict(text=f"{feature_sel} Distribution by Risk Level",
                                      font=dict(family='Orbitron', color='#00f5ff', size=13)))
    st.plotly_chart(fig_box, use_container_width=True)

    # Scatter plot
    st.markdown('<div class="section-header"><h2>SCATTER ANALYSIS</h2><span class="section-tag">INTERACTIVE</span></div>', unsafe_allow_html=True)

    sc1, sc2 = st.columns(2)
    with sc1:
        x_feat = st.selectbox("X Axis", features, index=1, key='x_feat')
    with sc2:
        y_feat = st.selectbox("Y Axis", features, index=2, key='y_feat')

    fig_scatter = px.scatter(df, x=x_feat, y=y_feat, color='RiskLevel',
                              color_discrete_map={'high risk': '#ff007f', 'mid risk': '#ff8c00', 'low risk': '#39ff14'},
                              opacity=0.7, size_max=8)
    fig_scatter.update_traces(marker=dict(size=5))
    fig_scatter.update_layout(**PLOTLY_LAYOUT, height=400,
                               legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#e8f4ff')),
                               title=dict(text=f"{x_feat} vs {y_feat}",
                                          font=dict(family='Orbitron', color='#00f5ff', size=13)))
    st.plotly_chart(fig_scatter, use_container_width=True)


# ─── FOOTER ───────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding:2rem 0 1rem; margin-top:2rem;
            border-top:1px solid rgba(0,245,255,0.1);">
    <div style="font-family:'Share Tech Mono',monospace; font-size:0.65rem;
                color:#2a4a5f; letter-spacing:0.2em;">
        MATERNAI · MATERNAL HEALTH RISK PREDICTION SYSTEM<br>
        <span style="color:#1a3a4f;">BUILT WITH STREAMLIT · SCIKIT-LEARN · PLOTLY</span>
    </div>
</div>
""", unsafe_allow_html=True)
