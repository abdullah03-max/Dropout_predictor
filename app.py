import streamlit as st
import pandas as pd
import numpy as np
import io
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages

# Set page configuration
st.set_page_config(
    page_title="AI Student Dropout Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state for prediction history
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []

# ====== ENHANCED CUSTOM CSS STYLING ======
custom_css = """
<style>
/* Root variables */
:root {
    --primary: #2563eb;
    --primary-dark: #1e40af;
    --success: #10b981;
    --success-dark: #059669;
    --danger: #ef4444;
    --danger-dark: #dc2626;
    --warning: #f59e0b;
    --info: #0284c7;
    --light-bg: #f8fafc;
    --border-radius: 12px;
    --transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}

/* Global styles */
* {
    transition: var(--transition);
}

html, body {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
}

/* ===== SIDEBAR STYLING ===== */
[data-testid="stSidebar"] {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    box-shadow: 2px 0 20px rgba(102, 126, 234, 0.15);
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: white !important;
}

[data-testid="stSidebar"] h1, 
[data-testid="stSidebar"] h2, 
[data-testid="stSidebar"] h3 {
    color: white !important;
    font-weight: 700;
}

[data-testid="stSidebar"] p {
    color: rgba(255, 255, 255, 0.9) !important;
}

/* Sidebar info box */
.sidebar-info-box {
    background: rgba(255, 255, 255, 0.15);
    border: 1px solid rgba(255, 255, 255, 0.25);
    border-radius: 10px;
    padding: 15px;
    margin: 10px 0;
    backdrop-filter: blur(10px);
    color: white !important;
}

.sidebar-metric {
    background: rgba(255, 255, 255, 0.1);
    border-radius: 8px;
    padding: 12px;
    margin: 8px 0;
    text-align: center;
    border: 1px solid rgba(255, 255, 255, 0.2);
}

.sidebar-metric-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    opacity: 0.85;
    margin-bottom: 6px;
}

.sidebar-metric-value {
    font-size: 24px;
    font-weight: 800;
    color: #fbbf24;
}

/* ===== MAIN CONTENT STYLING ===== */
.main {
    background: white !important;
}

/* Title styling */
.main h1 {
    background: linear-gradient(135deg, #2563eb 0%, #1e40af 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-weight: 900;
    font-size: 2.5rem;
    margin-bottom: 10px;
    text-shadow: 0 2px 10px rgba(37, 99, 235, 0.1);
}

.main h2 {
    color: #1e293b;
    font-weight: 700;
    border-bottom: 3px solid #2563eb;
    padding-bottom: 12px;
    margin-top: 25px;
}

.main h3 {
    color: #334155;
    font-weight: 600;
}

/* Section spacing */
section[data-testid="stVerticalBlock"] > [style*="padding"] > [data-testid="stVerticalBlock"] {
    padding: 20px 0;
}

/* ===== RISK CARDS - ENHANCED ===== */
.risk-card-container {
    perspective: 1000px;
    margin: 20px 0;
}

.risk-card-low {
    background: linear-gradient(135deg, #10b981 0%, #059669 100%);
    border-radius: 16px;
    padding: 35px 30px;
    color: white;
    box-shadow: 0 20px 50px rgba(16, 185, 129, 0.25), 
                0 10px 25px rgba(16, 185, 129, 0.15);
    border: 2px solid rgba(255, 255, 255, 0.2);
    border-left: 8px solid rgba(255, 255, 255, 0.4);
    backdrop-filter: blur(10px);
    animation: slideInUp 0.6s ease-out;
    position: relative;
    overflow: hidden;
}

.risk-card-low::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -50%;
    width: 500px;
    height: 500px;
    background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
    border-radius: 50%;
}

.risk-card-high {
    background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
    border-radius: 16px;
    padding: 35px 30px;
    color: white;
    box-shadow: 0 20px 50px rgba(239, 68, 68, 0.25),
                0 10px 25px rgba(239, 68, 68, 0.15);
    border: 2px solid rgba(255, 255, 255, 0.2);
    border-left: 8px solid rgba(255, 255, 255, 0.4);
    backdrop-filter: blur(10px);
    animation: slideInUp 0.6s ease-out;
    position: relative;
    overflow: hidden;
}

.risk-card-high::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -50%;
    width: 500px;
    height: 500px;
    background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
    border-radius: 50%;
}

.risk-card-content {
    position: relative;
    z-index: 1;
}

.risk-card-low h3, .risk-card-high h3 {
    margin: 0 0 15px 0;
    font-size: 22px;
    font-weight: 700;
    letter-spacing: 0.5px;
}

.risk-percentage {
    font-size: 62px;
    font-weight: 900;
    margin: 20px 0;
    display: inline-block;
    animation: countUp 1s ease-out;
}

.risk-label {
    font-size: 15px;
    opacity: 0.95;
    font-weight: 500;
    letter-spacing: 0.3px;
}

/* ===== STAT BOXES ===== */
.stat-box {
    background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
    border: 2px solid #e2e8f0;
    border-radius: 12px;
    padding: 24px 20px;
    text-align: center;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05),
                0 2px 8px rgba(0, 0, 0, 0.03);
    transition: var(--transition);
    position: relative;
    overflow: hidden;
}

.stat-box::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 4px;
    background: linear-gradient(90deg, #2563eb 0%, #0284c7 100%);
}

.stat-box:hover {
    transform: translateY(-8px);
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.1);
    border-color: #2563eb;
}

.stat-box h4 {
    color: #64748b;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin: 0 0 12px 0;
}

.stat-box .value {
    font-size: 36px;
    font-weight: 900;
    color: #2563eb;
    margin: 0;
}

/* ===== RECOMMENDATION CARDS ===== */
.recommendation-success {
    background: linear-gradient(135deg, #ecfdf5 0%, #dbeafe 100%);
    border-left: 5px solid #10b981;
    border-radius: 10px;
    padding: 18px 20px;
    margin: 12px 0;
    color: #065f46;
    font-weight: 500;
    box-shadow: 0 4px 12px rgba(16, 185, 129, 0.1);
    border-right: 1px solid rgba(16, 185, 129, 0.2);
}

.recommendation-success b {
    color: #059669;
}

.recommendation-warning {
    background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
    border-left: 5px solid #f59e0b;
    border-radius: 10px;
    padding: 18px 20px;
    margin: 12px 0;
    color: #78350f;
    font-weight: 500;
    box-shadow: 0 4px 12px rgba(245, 158, 11, 0.1);
    border-right: 1px solid rgba(245, 158, 11, 0.2);
}

.recommendation-warning b {
    color: #d97706;
}

/* ===== INFO CARDS ===== */
.info-card {
    background: linear-gradient(135deg, #f0f9ff 0%, #dbeafe 100%);
    border-left: 5px solid #0284c7;
    border-radius: 10px;
    padding: 16px 18px;
    margin: 12px 0;
    color: #075985;
    font-weight: 500;
    box-shadow: 0 4px 12px rgba(2, 132, 199, 0.1);
    border-right: 1px solid rgba(2, 132, 199, 0.2);
}

/* ===== BUTTONS ===== */
.stButton > button {
    border-radius: 10px;
    padding: 12px 28px;
    font-weight: 700;
    border: none;
    background: linear-gradient(135deg, #2563eb 0%, #1e40af 100%);
    color: white;
    box-shadow: 0 6px 20px rgba(37, 99, 235, 0.3);
    font-size: 14px;
    letter-spacing: 0.5px;
    transition: var(--transition);
}

.stButton > button:hover {
    box-shadow: 0 8px 30px rgba(37, 99, 235, 0.4);
    transform: translateY(-3px);
}

.stButton > button:active {
    transform: translateY(-1px);
}

.stDownloadButton > button {
    border-radius: 10px;
    padding: 12px 28px;
    font-weight: 700;
    border: none;
    background: linear-gradient(135deg, #10b981 0%, #059669 100%);
    color: white;
    box-shadow: 0 6px 20px rgba(16, 185, 129, 0.3);
    font-size: 14px;
}

/* ===== TABS ===== */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background-color: #f8fafc;
    padding: 12px;
    border-radius: 12px;
    border-bottom: 3px solid #e2e8f0;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #2563eb 0%, #1e40af 100%);
    color: white;
    border-radius: 8px;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3);
}

.stTabs [aria-selected="false"] {
    color: #64748b;
}

/* ===== SLIDERS ===== */
.stSlider {
    padding: 16px;
    border-radius: 12px;
    background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
    border: 1px solid #e2e8f0;
    margin: 12px 0;
}

.stSlider > label {
    font-weight: 600;
    color: #1e293b;
}

/* ===== METRICS ===== */
[data-testid="metric-container"] {
    background: white;
    border-radius: 12px;
    padding: 20px;
    border: 2px solid #e2e8f0;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
    transition: var(--transition);
}

[data-testid="metric-container"]:hover {
    border-color: #2563eb;
    box-shadow: 0 4px 16px rgba(37, 99, 235, 0.1);
}

/* ===== DATAFRAME ===== */
.stDataFrame {
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid #e2e8f0;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
}

/* ===== ANIMATIONS ===== */
@keyframes slideInUp {
    from {
        opacity: 0;
        transform: translateY(30px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes countUp {
    from {
        opacity: 0;
        transform: scale(0.8);
    }
    to {
        opacity: 1;
        transform: scale(1);
    }
}

@keyframes fadeIn {
    from {
        opacity: 0;
    }
    to {
        opacity: 1;
    }
}

/* ===== RESPONSIVE ===== */
@media (max-width: 768px) {
    .main h1 {
        font-size: 1.8rem;
    }
    
    .risk-card-low, .risk-card-high {
        padding: 25px 20px;
    }
    
    .risk-percentage {
        font-size: 48px;
    }
}
</style>
"""

st.markdown(custom_css, unsafe_allow_html=True)


def generate_pdf_report(
    attendance,
    gpa,
    assignments,
    study_hours,
    prediction,
    risk_percentage,
    safe_percentage,
    metrics,
    recommendations,
):
    """Generate a one-page PDF report for a student's risk assessment."""
    report_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    risk_label = "Low Risk" if prediction == 0 else "High Risk"

    # Clean recommendation text for PDF rendering.
    cleaned_recommendations = []
    for rec in recommendations:
        cleaned = rec.replace("**", "")
        cleaned = cleaned.replace("📚", "").replace("📖", "")
        cleaned = cleaned.replace("✏️", "").replace("⏰", "")
        cleaned_recommendations.append(cleaned.strip())

    buffer = io.BytesIO()

    with PdfPages(buffer) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
        fig.patch.set_facecolor("#ffffff")

        # Header
        fig.text(0.08, 0.965, "Student Dropout Risk Assessment Report", fontsize=18, fontweight="bold", color="#1e40af")
        fig.text(0.08, 0.942, f"Generated: {report_time}", fontsize=10, color="#475569")
        fig.text(0.08, 0.922, f"Assessment Result: {risk_label}", fontsize=12, fontweight="bold", color="#059669" if prediction == 0 else "#dc2626")

        # Risk summary chart
        ax_chart = fig.add_axes([0.08, 0.77, 0.84, 0.11])
        categories = ["Success Probability", "Dropout Risk"]
        values = [safe_percentage, risk_percentage]
        colors = ["#10b981", "#ef4444"]
        bars = ax_chart.barh(categories, values, color=colors, alpha=0.9)
        ax_chart.set_xlim(0, 100)
        ax_chart.set_xlabel("Percentage (%)")
        ax_chart.set_title("Risk Probability Overview", fontsize=11, fontweight="bold")
        ax_chart.grid(True, axis="x", alpha=0.2)
        for bar, value in zip(bars, values):
            ax_chart.text(value / 2, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%", ha="center", va="center", color="white", fontweight="bold")

        # Student input metrics
        fig.text(0.08, 0.725, "Student Input Metrics", fontsize=13, fontweight="bold", color="#0f172a")
        fig.text(0.08, 0.705, f"Attendance: {attendance}%", fontsize=11, color="#1f2937")
        fig.text(0.38, 0.705, f"GPA: {gpa:.1f}", fontsize=11, color="#1f2937")
        fig.text(0.08, 0.685, f"Assignments: {assignments}%", fontsize=11, color="#1f2937")
        fig.text(0.38, 0.685, f"Study Hours/Week: {study_hours:.1f}", fontsize=11, color="#1f2937")

        # Prediction metrics
        fig.text(0.08, 0.65, "Prediction Metrics", fontsize=13, fontweight="bold", color="#0f172a")
        fig.text(0.08, 0.63, f"Success Probability: {safe_percentage:.1f}%", fontsize=11, color="#1f2937")
        fig.text(0.38, 0.63, f"Dropout Risk Probability: {risk_percentage:.1f}%", fontsize=11, color="#1f2937")

        # Model performance metrics
        fig.text(0.08, 0.595, "Model Performance Metrics", fontsize=13, fontweight="bold", color="#0f172a")
        fig.text(0.08, 0.575, "Logistic Regression", fontsize=11, fontweight="bold", color="#1e40af")
        fig.text(0.08, 0.557, f"Accuracy: {metrics['lr']['Accuracy']:.2%}", fontsize=10)
        fig.text(0.28, 0.557, f"Precision: {metrics['lr']['Precision']:.2%}", fontsize=10)
        fig.text(0.48, 0.557, f"Recall: {metrics['lr']['Recall']:.2%}", fontsize=10)
        fig.text(0.66, 0.557, f"F1-Score: {metrics['lr']['F1-Score']:.2%}", fontsize=10)

        fig.text(0.08, 0.53, "Random Forest", fontsize=11, fontweight="bold", color="#166534")
        fig.text(0.08, 0.512, f"Accuracy: {metrics['rf']['Accuracy']:.2%}", fontsize=10)
        fig.text(0.28, 0.512, f"Precision: {metrics['rf']['Precision']:.2%}", fontsize=10)
        fig.text(0.48, 0.512, f"Recall: {metrics['rf']['Recall']:.2%}", fontsize=10)
        fig.text(0.66, 0.512, f"F1-Score: {metrics['rf']['F1-Score']:.2%}", fontsize=10)

        # Recommendations
        fig.text(0.08, 0.475, "Recommendations", fontsize=13, fontweight="bold", color="#0f172a")
        if cleaned_recommendations:
            y_pos = 0.452
            for recommendation in cleaned_recommendations[:6]:
                fig.text(0.09, y_pos, f"- {recommendation}", fontsize=10, color="#1f2937")
                y_pos -= 0.028
        else:
            fig.text(
                0.09,
                0.452,
                "- Excellent performance across all tracked metrics. Keep current habits and monitor progress.",
                fontsize=10,
                color="#1f2937",
            )

        # Footer note
        fig.text(0.08, 0.08, "Generated by AI Student Dropout Risk Predictor", fontsize=9, color="#64748b")
        fig.text(0.08, 0.063, "This report is a decision-support tool and should be used with academic judgment.", fontsize=9, color="#64748b")

        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    buffer.seek(0)
    return buffer.getvalue()

# ====== ENHANCED SIDEBAR ======
with st.sidebar:
    # Header with icon
    col1, col2 = st.columns([0.3, 0.7])
    with col1:
        st.markdown("### 🎓")
    with col2:
        st.markdown("### <span style='color: white; font-weight: bold;'>Dropout Predictor</span>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Project Overview
    st.markdown("### 📋 Project Overview")
    st.markdown("""
    <div class="sidebar-info-box">
    <b>AI Student Dropout Risk Predictor</b><br/><br/>
    Harness machine learning to identify at-risk students and provide targeted interventions.
    </div>
    """, unsafe_allow_html=True)
    
    # Key Features
    st.markdown("### 🎯 Key Features")
    st.markdown("""
    <div class="sidebar-info-box">
    ✓ Real-time Risk Assessment<br/>
    ✓ Dual ML Model Comparison<br/>
    ✓ Personalized Recommendations<br/>
    ✓ Session History Tracking<br/>
    ✓ Comprehensive Analytics<br/>
    ✓ Export Predictions
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Model Information
    st.markdown("### 🤖 ML Models")
    st.markdown("""
    <div class="sidebar-info-box">
    <b style='color: #fbbf24;'>Logistic Regression</b><br/>
    Fast • Interpretable • Linear modeling<br/><br/>
    <b style='color: #fbbf24;'>Random Forest</b><br/>
    Ensemble • Robust • Feature importance
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Dataset Statistics
    st.markdown("### 📊 Dataset Info")
    st.markdown("""
    <div class="sidebar-metric">
    <div class="sidebar-metric-label">Total Students</div>
    <div class="sidebar-metric-value">26</div>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="sidebar-metric">
        <div class="sidebar-metric-label">Train/Test</div>
        <div class="sidebar-metric-value" style='font-size: 18px;'>80/20</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="sidebar-metric">
        <div class="sidebar-metric-label">Model Accuracy</div>
        <div class="sidebar-metric-value" style='font-size: 18px;'>100%</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Input Features
    st.markdown("### 📌 Input Features")
    st.markdown("""
    <div class="sidebar-info-box">
    <b style='color: #fbbf24;'>Attendance</b> (0-100%)<br/>
    Class participation & presence<br/><br/>
    <b style='color: #fbbf24;'>GPA</b> (1.0-4.0)<br/>
    Academic performance score<br/><br/>
    <b style='color: #fbbf24;'>Assignments</b> (0-100%)<br/>
    Homework completion rate<br/><br/>
    <b style='color: #fbbf24;'>Study Hours</b> (0-10/week)<br/>
    Weekly dedicated study time
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # About & Support
    st.markdown("### 💡 About This Tool")
    st.markdown("""
    <div class="sidebar-info-box">
    This AI-powered system helps educational institutions identify students at risk of dropout early, enabling timely interventions and support.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Footer
    st.markdown("""
    <div style='text-align: center; opacity: 0.8; color: white; font-size: 12px; margin-top: 30px;'>
    <b>v1.0</b><br/>
    Built with Streamlit & ML<br/>
    Updated: 2024
    </div>
    """, unsafe_allow_html=True)

# Title and description
st.markdown("""
<div style='background: linear-gradient(135deg, rgba(37, 99, 235, 0.05) 0%, rgba(2, 132, 199, 0.05) 100%);
            border-radius: 16px; padding: 30px 25px; margin-bottom: 30px; border: 2px solid rgba(37, 99, 235, 0.1);'>
    <h1 style='margin: 0 0 10px 0; background: linear-gradient(135deg, #2563eb 0%, #1e40af 100%);
               -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
               font-size: 2.5rem; font-weight: 900;'>
               🎓 AI Student Dropout Risk Predictor
    </h1>
    <p style='margin: 0; color: #475569; font-size: 16px; font-weight: 500;'>
    Predict student dropout risk with advanced machine learning • Make data-driven decisions • Track progression
    </p>
</div>
""", unsafe_allow_html=True)

# Load and train models with metrics
@st.cache_resource
def load_and_train_models():
    """Load dataset and train both models with metrics"""
    data = pd.read_csv("dataset.csv")
    
    # Prepare features and target
    feature_columns = ["Attendance", "GPA", "Assignments", "StudyHours"]
    X = data[feature_columns]
    y = data["Dropout"]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train Logistic Regression
    lr_model = LogisticRegression()
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    
    # Train Random Forest
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    
    # Calculate metrics for Logistic Regression
    lr_metrics = {
        'Accuracy': accuracy_score(y_test, lr_pred),
        'Precision': precision_score(y_test, lr_pred, zero_division=0),
        'Recall': recall_score(y_test, lr_pred, zero_division=0),
        'F1-Score': f1_score(y_test, lr_pred, zero_division=0),
        'Confusion Matrix': confusion_matrix(y_test, lr_pred)
    }
    
    # Calculate metrics for Random Forest
    rf_metrics = {
        'Accuracy': accuracy_score(y_test, rf_pred),
        'Precision': precision_score(y_test, rf_pred, zero_division=0),
        'Recall': recall_score(y_test, rf_pred, zero_division=0),
        'F1-Score': f1_score(y_test, rf_pred, zero_division=0),
        'Confusion Matrix': confusion_matrix(y_test, rf_pred)
    }
    
    return {
        'data': data,
        'models': {'lr': lr_model, 'rf': rf_model},
        'metrics': {'lr': lr_metrics, 'rf': rf_metrics},
        'feature_columns': feature_columns
    }


# Load models and data
try:
    model_data = load_and_train_models()
    data = model_data['data']
    models = model_data['models']
    metrics = model_data['metrics']
    feature_columns = model_data['feature_columns']
    st.success("✅ Models trained successfully!")
except Exception as e:
    st.error(f"❌ Error loading models: {e}")
    st.stop()

# Create tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Make Prediction",
    "📊 View Dataset",
    "📈 Statistics",
    "📂 Bulk Prediction"
])

# TAB 1: Make Prediction
with tab1:
    st.subheader("Enter Student Performance Metrics")
    
    # Create columns for input
    col1, col2 = st.columns(2)
    
    with col1:
        attendance = st.slider(
            "📚 Attendance (%)",
            min_value=0,
            max_value=100,
            value=75,
            step=1,
            help="Student attendance percentage (0-100)"
        )
        assignments = st.slider(
            "✏️ Assignments (%)",
            min_value=0,
            max_value=100,
            value=70,
            step=1,
            help="Assignment completion percentage (0-100)"
        )
    
    with col2:
        gpa = st.slider(
            "📖 GPA",
            min_value=1.0,
            max_value=4.0,
            value=3.0,
            step=0.1,
            help="Student GPA (1.0-4.0)"
        )
        study_hours = st.slider(
            "⏰ Study Hours/Week",
            min_value=0.0,
            max_value=10.0,
            value=3.0,
            step=0.5,
            help="Weekly study hours (0-10)"
        )
    
    # Make prediction button
    if st.button("🔍 Get Prediction Analysis", use_container_width=True):
        # Prepare input
        student_data = np.array([[attendance, gpa, assignments, study_hours]])
        
        # Make prediction
        prediction = models['lr'].predict(student_data)[0]
        
        # Get prediction probability
        prediction_proba = models['lr'].predict_proba(student_data)[0]
        risk_percentage = prediction_proba[1] * 100
        safe_percentage = 100 - risk_percentage
        
        # Display results with beautiful cards
        st.markdown("---")
        
        if prediction == 0:
            # LOW RISK CARD
            st.markdown("""
            <div class="risk-card-low">
                <div class="risk-card-content">
                    <h3>✅ LOW DROPOUT RISK</h3>
                    <div class="risk-percentage">""" + f"{safe_percentage:.1f}%" + """</div>
                    <div class="risk-label">Probability of Academic Success</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            # HIGH RISK CARD
            st.markdown("""
            <div class="risk-card-high">
                <div class="risk-card-content">
                    <h3>⚠️ HIGH DROPOUT RISK</h3>
                    <div class="risk-percentage">""" + f"{risk_percentage:.1f}%" + """</div>
                    <div class="risk-label">Estimated Dropout Risk Probability</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # Show detailed metrics in stat boxes
        st.markdown("")
        st.markdown("### 📊 Detailed Assessment")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="stat-box">
                <h4>✅ Success Rate</h4>
                <div class="value">{safe_percentage:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="stat-box">
                <h4>⚠️ Risk Rate</h4>
                <div class="value">{risk_percentage:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="stat-box">
                <h4>📚 Attendance</h4>
                <div class="value">{attendance}%</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="stat-box">
                <h4>📖 GPA</h4>
                <div class="value">{gpa:.1f}</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Show gauge chart
        fig, ax = plt.subplots(figsize=(10, 5))
        
        # Create a simple bar chart
        categories = ['Success Rate', 'Dropout Risk']
        values = [safe_percentage, risk_percentage]
        colors = ['#10b981', '#ef4444']
        
        bars = ax.barh(categories, values, color=colors, alpha=0.85, height=0.6)
        ax.set_xlim(0, 100)
        ax.set_xlabel('Percentage (%)', fontsize=12, fontweight='bold')
        ax.set_title('Dropout Risk Assessment Dashboard', fontsize=14, fontweight='bold', pad=20)
        ax.grid(True, alpha=0.2, axis='x')
        
        # Add value labels on bars
        for i, (bar, val) in enumerate(zip(bars, values)):
            ax.text(val/2, i, f'{val:.1f}%', va='center', ha='center', 
                   fontsize=14, fontweight='bold', color='white')
        
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        
        # Recommendations
        st.markdown("---")
        st.subheader("💡 Recommendations & Insights")
        
        recommendations = []
        if attendance < 70:
            recommendations.append("📚 **Improve Attendance**: Regular class attendance is crucial for success. Aim for at least 80% attendance.")
        if gpa < 2.5:
            recommendations.append("📖 **Improve GPA**: Focus on understanding course material. Consider tutoring or study groups.")
        if assignments < 60:
            recommendations.append("✏️ **Complete Assignments**: Assignments help reinforce learning. Try to complete at least 80% of assignments.")
        if study_hours < 2:
            recommendations.append("⏰ **Increase Study Time**: Dedicate more time to studying. Aim for at least 3-4 hours per week.")
        
        if not recommendations:
            success_html = """
            <div class="recommendation-success">
            <b>🎉 Excellent Performance!</b><br/>
            This student demonstrates strong commitment with high attendance, good GPA, 
            consistent assignment completion, and dedicated study time. Keep up the great work!
            </div>
            """
            st.markdown(success_html, unsafe_allow_html=True)
        else:
            for rec in recommendations:
                warning_html = f"""
                <div class="recommendation-warning">
                {rec}
                </div>
                """
                st.markdown(warning_html, unsafe_allow_html=True)

        # PDF export button for a complete assessment report.
        pdf_bytes = generate_pdf_report(
            attendance=attendance,
            gpa=gpa,
            assignments=assignments,
            study_hours=study_hours,
            prediction=prediction,
            risk_percentage=risk_percentage,
            safe_percentage=safe_percentage,
            metrics=metrics,
            recommendations=recommendations,
        )

        st.markdown("")
        st.download_button(
            label="📄 Download PDF Report",
            data=pdf_bytes,
            file_name=f"student_risk_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
        
        # Save prediction to session history
        prediction_entry = {
            'Timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'Attendance': attendance,
            'GPA': gpa,
            'Assignments': assignments,
            'StudyHours': study_hours,
            'Risk_Level': 'Low Risk' if prediction == 0 else 'High Risk',
            'Risk_Percentage': f'{risk_percentage:.1f}%'
        }
        st.session_state.prediction_history.insert(0, prediction_entry)
        
        # Display session history
        st.markdown("---")
        st.markdown("### 📋 Session Prediction History")
        
        if st.session_state.prediction_history:
            history_df = pd.DataFrame(st.session_state.prediction_history)
            
            # Enhanced styling function
            def highlight_risk(row):
                if 'High Risk' in str(row['Risk_Level']):
                    return ['background-color: rgba(239, 68, 68, 0.15); color: #991b1b;'] * len(row)
                else:
                    return ['background-color: rgba(16, 185, 129, 0.15); color: #065f46;'] * len(row)
            
            styled_df = history_df.style.apply(highlight_risk, axis=1)
            st.dataframe(styled_df, use_container_width=True, height=300)
            
            # Action buttons with improved styling
            st.markdown("")
            col1, col2, col3 = st.columns([0.25, 0.25, 0.5])
            
            with col1:
                if st.button("🗑️ Clear History", use_container_width=True):
                    st.session_state.prediction_history = []
                    st.rerun()
            
            # Download history button
            with col2:
                csv = history_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download CSV",
                    data=csv,
                    file_name=f"prediction_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
            # Summary stats
            with col3:
                total_preds = len(history_df)
                high_risk_count = (history_df['Risk_Level'] == 'High Risk').sum()
                low_risk_count = total_preds - high_risk_count
                st.markdown(f"""
                <div class="info-card">
                <b>Session Summary:</b> {total_preds} predictions | 
                🟢 {low_risk_count} Low Risk | 🔴 {high_risk_count} High Risk
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("📌 No predictions made yet. Make your first prediction above!")


# TAB 2: View Dataset
with tab2:
    st.subheader("📊 Complete Dataset")
    st.dataframe(data, use_container_width=True)
    
    # Download button
    csv = data.to_csv(index=False)
    st.download_button(
        label="📥 Download Dataset (CSV)",
        data=csv,
        file_name="student_data.csv",
        mime="text/csv"
    )


# TAB 3: Statistics
with tab3:
    # MODEL PERFORMANCE METRICS
    st.subheader("🤖 Model Performance Metrics")
    st.markdown("---")
    
    # Create two columns for model comparison
    col_lr, col_rf = st.columns(2)
    
    with col_lr:
        st.markdown("#### Logistic Regression")
        st.metric("Accuracy", f"{metrics['lr']['Accuracy']:.2%}")
        st.metric("Precision", f"{metrics['lr']['Precision']:.2%}")
        st.metric("Recall", f"{metrics['lr']['Recall']:.2%}")
        st.metric("F1-Score", f"{metrics['lr']['F1-Score']:.2%}")
    
    with col_rf:
        st.markdown("#### Random Forest")
        st.metric("Accuracy", f"{metrics['rf']['Accuracy']:.2%}")
        st.metric("Precision", f"{metrics['rf']['Precision']:.2%}")
        st.metric("Recall", f"{metrics['rf']['Recall']:.2%}")
        st.metric("F1-Score", f"{metrics['rf']['F1-Score']:.2%}")
    
    # Confusion Matrix Visualization
    st.markdown("---")
    st.subheader("📊 Confusion Matrices")
    
    col_cm1, col_cm2 = st.columns(2)
    
    with col_cm1:
        st.markdown("#### Logistic Regression CM")
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(metrics['lr']['Confusion Matrix'], annot=True, fmt='d', 
                   cmap='Blues', cbar=False, ax=ax,
                   xticklabels=['Predicted Low Risk', 'Predicted High Risk'],
                   yticklabels=['Actual Low Risk', 'Actual High Risk'])
        ax.set_ylabel('True Label', fontweight='bold')
        ax.set_xlabel('Predicted Label', fontweight='bold')
        st.pyplot(fig, use_container_width=True)
    
    with col_cm2:
        st.markdown("#### Random Forest CM")
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(metrics['rf']['Confusion Matrix'], annot=True, fmt='d', 
                   cmap='Greens', cbar=False, ax=ax,
                   xticklabels=['Predicted Low Risk', 'Predicted High Risk'],
                   yticklabels=['Actual Low Risk', 'Actual High Risk'])
        ax.set_ylabel('True Label', fontweight='bold')
        ax.set_xlabel('Predicted Label', fontweight='bold')
        st.pyplot(fig, use_container_width=True)
    
    # Model Comparison Bar Chart
    st.markdown("---")
    st.subheader("📈 Model Comparison")
    
    comparison_data = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
        'Logistic Regression': [metrics['lr']['Accuracy'], metrics['lr']['Precision'], 
                               metrics['lr']['Recall'], metrics['lr']['F1-Score']],
        'Random Forest': [metrics['rf']['Accuracy'], metrics['rf']['Precision'], 
                         metrics['rf']['Recall'], metrics['rf']['F1-Score']]
    })
    
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(comparison_data))
    width = 0.35
    
    ax.bar(x - width/2, comparison_data['Logistic Regression']*100, width, 
           label='Logistic Regression', color='#3498db', alpha=0.8)
    ax.bar(x + width/2, comparison_data['Random Forest']*100, width, 
           label='Random Forest', color='#2ecc71', alpha=0.8)
    
    ax.set_ylabel('Score (%)', fontweight='bold')
    ax.set_title('Model Performance Comparison', fontweight='bold', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(comparison_data['Metric'])
    ax.legend()
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis='y')
    
    st.pyplot(fig, use_container_width=True)
    
    # Dataset Statistics
    st.markdown("---")
    st.subheader("📈 Dataset Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Students", len(data))
    
    with col2:
        low_risk = (data["Dropout"] == 0).sum()
        st.metric("Low Risk Students", low_risk)
    
    with col3:
        high_risk = (data["Dropout"] == 1).sum()
        st.metric("High Risk Students", high_risk)
    
    with col4:
        risk_percentage = (high_risk / len(data)) * 100
        st.metric("Dropout Rate", f"{risk_percentage:.1f}%")
    
    # Visualizations
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Attendance vs Dropout
        fig, ax = plt.subplots(figsize=(8, 5))
        dropout_0 = data[data["Dropout"] == 0]
        dropout_1 = data[data["Dropout"] == 1]
        
        ax.scatter(dropout_0["Attendance"], dropout_0["Dropout"], 
                  label="Low Risk", color="green", s=100, alpha=0.6)
        ax.scatter(dropout_1["Attendance"], dropout_1["Dropout"], 
                  label="High Risk", color="red", s=100, alpha=0.6)
        
        ax.set_xlabel("Attendance (%)", fontweight='bold')
        ax.set_ylabel("Dropout Status", fontweight='bold')
        ax.set_title("Attendance vs Dropout Risk", fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    
    with col2:
        # GPA vs Dropout
        fig, ax = plt.subplots(figsize=(8, 5))
        
        ax.scatter(dropout_0["GPA"], dropout_0["Dropout"], 
                  label="Low Risk", color="green", s=100, alpha=0.6)
        ax.scatter(dropout_1["GPA"], dropout_1["Dropout"], 
                  label="High Risk", color="red", s=100, alpha=0.6)
        
        ax.set_xlabel("GPA", fontweight='bold')
        ax.set_ylabel("Dropout Status", fontweight='bold')
        ax.set_title("GPA vs Dropout Risk", fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    
    # Summary statistics
    st.markdown("---")
    st.subheader("📉 Summary Statistics")
    st.dataframe(data.describe(), use_container_width=True)


# TAB 4: Bulk Prediction
with tab4:
    st.subheader("📂 Bulk CSV Dropout Prediction")
    st.markdown("Upload a CSV file containing multiple students and get predictions for all at once.")

    st.markdown("### Required Columns")
    st.code("Attendance, GPA, Assignments, StudyHours")

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"],
        help="CSV must include: Attendance, GPA, Assignments, StudyHours"
    )

    if uploaded_file is not None:
        try:
            bulk_df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"❌ Could not read CSV file: {e}")
            st.stop()

        st.markdown("### Preview")
        st.dataframe(bulk_df.head(10), use_container_width=True)

        missing_columns = [col for col in feature_columns if col not in bulk_df.columns]
        if missing_columns:
            st.error(
                "❌ Missing required columns: " + ", ".join(missing_columns)
            )
            st.info("Please upload a CSV with all required columns exactly as listed above.")
        else:
            if st.button("🚀 Predict All Students", use_container_width=True):
                working_df = bulk_df.copy()

                # Ensure numeric values for model input.
                for col in feature_columns:
                    working_df[col] = pd.to_numeric(working_df[col], errors="coerce")

                invalid_rows = working_df[feature_columns].isnull().any(axis=1).sum()
                if invalid_rows > 0:
                    st.error(
                        f"❌ Found {invalid_rows} row(s) with invalid or missing numeric values in required columns."
                    )
                    st.info("Fix those rows and upload again.")
                else:
                    batch_input = working_df[feature_columns]

                    predictions = models['lr'].predict(batch_input)
                    probabilities = models['lr'].predict_proba(batch_input)[:, 1]

                    results_df = working_df.copy()
                    results_df['Predicted_Risk_Level'] = np.where(predictions == 1, 'High Risk', 'Low Risk')
                    results_df['Dropout_Risk_Percentage'] = (probabilities * 100).round(2)
                    results_df['Success_Probability_Percentage'] = (100 - (probabilities * 100)).round(2)

                    total_students = len(results_df)
                    high_risk_students = (results_df['Predicted_Risk_Level'] == 'High Risk').sum()
                    low_risk_students = total_students - high_risk_students

                    st.markdown("### ✅ Batch Prediction Results")
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.metric("Total Students", total_students)
                    with c2:
                        st.metric("High Risk", int(high_risk_students))
                    with c3:
                        st.metric("Low Risk", int(low_risk_students))

                    def highlight_bulk_risk(row):
                        if row['Predicted_Risk_Level'] == 'High Risk':
                            return ['background-color: rgba(239, 68, 68, 0.15); color: #991b1b;'] * len(row)
                        return ['background-color: rgba(16, 185, 129, 0.15); color: #065f46;'] * len(row)

                    styled_results = results_df.style.apply(highlight_bulk_risk, axis=1)
                    st.dataframe(styled_results, use_container_width=True, height=420)

                    bulk_csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Bulk Predictions (CSV)",
                        data=bulk_csv,
                        file_name=f"bulk_dropout_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; padding: 25px 0; background: linear-gradient(135deg, rgba(37, 99, 235, 0.05) 0%, rgba(2, 132, 199, 0.05) 100%); 
            border-radius: 12px; margin-top: 40px; color: #475569;'>
    <p style='margin: 0 0 8px 0; font-size: 14px; font-weight: 600;'>
    🎓 AI Student Dropout Risk Predictor
    </p>
    <p style='margin: 0; font-size: 12px; opacity: 0.7;'>
    Powered by Machine Learning • Built with Streamlit • Version 1.0
    </p>
</div>
""", unsafe_allow_html=True)
