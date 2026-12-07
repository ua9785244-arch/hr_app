"""Streamlit UI. Run with: streamlit run app.py

Handles sensitive HR data: deploy behind authentication (for example st.login or an SSO proxy).
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, roc_curve
st.set_page_config(
    page_title="HR Attrition Prediction System",
    layout="wide",
    initial_sidebar_state="collapsed"
)

hide_st_style = """
            <style>
            /* إخفاء الفوتر (Made with Streamlit) */
            footer {visibility: hidden;}
            
            /* إخفاء قائمة الهامبرجر (النقط التلاتة) */
            #MainMenu {visibility: hidden;}
            
            /* إخفاء شريط الأدوات العلوي (Share, Edit, GitHub) */
            [data-testid="stToolbar"] {visibility: hidden;}
            
            /* إخفاء زرار Deploy */
            [data-testid="stAppDeployButton"] {visibility: hidden;}
            </style>
            """
st.markdown(hide_st_style, unsafe_allow_html=True)
import attrition_core as core

DEFAULT_FILE = Path(__file__).with_name("employees_english.csv")
LEVEL_COLORS = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}
STATUS_COLORS = {"Active": "#3498db", "Resigned": "#e74c3c"}
MESSAGES = {
    "High": (st.error, "Review retention options soon."),
    "Medium": (st.warning, "Keep monitoring."),
    "Low": (st.success, "Likely to stay."),
}
logger = logging.getLogger(__name__)


PROJECT_NAME = "HR Attrition Prediction System"
FEATURES = (
    ("📊", "Dashboard", "Attrition by department, tenure and headcount."),
    ("🎯", "Predictions", "Estimate risk for a new profile or an existing employee."),
    ("🚨", "At-Risk List", "Rank active employees and export the list."),
    ("🧠", "AI Insights", "Model performance and the key factors behind predictions."),
    ("💰", "Financial Impact", "Test the cost and benefit of retention programs."),
)
STYLE = """
<style>
.block-container {padding-top: 2rem;}
div[data-testid="stMetric"] {background: rgba(120,120,120,.08);
    border: 1px solid rgba(120,120,120,.2); padding: 14px 18px; border-radius: 12px;}
.hero {text-align: center; padding: 48px 24px; border-radius: 22px; margin-bottom: 28px;
    background: linear-gradient(135deg, #1e3a8a, #2563eb 55%, #0891b2);
    animation: rise .7s ease-out;}
.hero h1 {color: #fff; margin: 0; font-size: clamp(1.8rem, 4vw, 3rem);}
.hero p {color: #dbeafe; margin: 10px 0 0; font-size: 1.1rem;}
.card {text-align: center; padding: 20px 14px; border-radius: 16px;
    width: 100%; height: 250px; box-sizing: border-box; overflow: hidden;
    background: rgba(120,120,120,.08); border: 1px solid rgba(120,120,120,.25);
    transition: transform .25s, border-color .25s;}
.card:hover {transform: translateY(-6px); border-color: #3b82f6;}
.card .icon {font-size: 2.2rem;}
@keyframes rise {from {opacity: 0; transform: translateY(18px);} to {opacity: 1; transform: none;}}
</style>
"""


# Caches are keyed on the file content and bounded so memory cannot grow forever.
# The cached objects are shared: never modify them in place.
@st.cache_resource(show_spinner="Checking the file...", max_entries=3, ttl=3600)
def load_dataset(content: bytes):
    return core.prepare(core.read_csv_bytes(content))


@st.cache_resource(show_spinner="Training the model...", max_entries=3, ttl=3600)
def analyze(content: bytes):
    data = load_dataset(content)
    return data, core.train(data)


def safely(action, content):
    """Run a loading step; show a safe message and return None if it fails."""
    try:
        return action(content)
    except core.DataError as exc:
        st.error(core.escape_markdown(exc))
    except Exception:  # top-level boundary: log details, show a generic message
        logger.exception("Processing failed")
        st.error("The file could not be processed. Check its format and try again.")
    return None


def open_dashboard(content: bytes, name: str, is_demo: bool = False):
    st.session_state["source"] = {"content": content, "name": name, "demo": is_demo}
    st.rerun()


def go_home():
    st.session_state.pop("source", None)
    # A new uploader key clears the previously selected file.
    st.session_state["upload_round"] = st.session_state.get("upload_round", 0) + 1


def preview_file(content: bytes, name: str):
    data = safely(load_dataset, content)
    if data is None:
        return
    st.success("✅ The file is valid and ready for analysis.")
    for message in data.warnings:
        st.warning(message)
    frame = data.frame
    cols = st.columns(3)
    cols[0].metric("Employees", f"{len(frame):,}")
    cols[1].metric("Attrition Rate", f"{frame['Attrition_Num'].mean() * 100:.1f}%")
    cols[2].metric("Model Features", len(data.features))
    st.caption(core.escape_markdown("Features: " + ", ".join(data.features)))
    if len(data.features) < 4:
        st.info("💡 Few features found. Add salary, overtime or satisfaction columns "
                "to give the model more to learn from.")
    with st.expander("👀 Preview data"):
        st.dataframe(frame.drop(columns="Attrition_Num").head(20), hide_index=True)
    if st.button("🚀 Start Analysis", type="primary"):
        open_dashboard(content, name)


def home_page():
    # Static HTML only: never put file content inside unsafe HTML.
    st.markdown(
        f'<div class="hero"><h1>🏢 {PROJECT_NAME}</h1>'
        "<p>Welcome! Understand employee turnover and plan retention with data.</p></div>",
        unsafe_allow_html=True)
    for column, (icon, title, text) in zip(st.columns(len(FEATURES)), FEATURES):
        column.markdown(f'<div class="card"><div class="icon">{icon}</div>'
                        f"<h4>{title}</h4><p>{text}</p></div>", unsafe_allow_html=True)

    st.markdown("## 📁 Add Your Data")
    upload_area, help_area = st.columns([2, 1])
    with upload_area:
        upload = st.file_uploader(
            "Drag and drop a CSV file here", type=["csv"],
            key=f"upload_{st.session_state.get('upload_round', 0)}")
        if upload is not None:
            preview_file(upload.getvalue(), upload.name)
        elif DEFAULT_FILE.exists():
            if st.button(f"📂 Use {DEFAULT_FILE.name}"):
                content = DEFAULT_FILE.read_bytes()
                if safely(load_dataset, content) is not None:
                    open_dashboard(content, DEFAULT_FILE.name)
    with help_area:
        with st.container(border=True):
            st.markdown("**No data yet?**")
            if st.button("✨ Try Demo Data"):
                open_dashboard(core.demo_csv_bytes(), "Demo data", is_demo=True)
            st.download_button("⬇️ Download CSV Template", core.template_csv_bytes(),
                               "employees_template.csv", "text/csv")
        with st.expander("📋 File requirements"):
            st.markdown(
                "- Required: a `status` or `attrition` column\n"
                f"- At least {core.N_SPLITS} resigned and {core.N_SPLITS} active employees\n"
                "- Recommended: department, role, income, satisfaction, overtime\n"
                "- Dates such as `2026-11-30`")
    st.caption("🔒 This app has no login. Keep it private when using real employee data.")


def reliability_banner(data, result):
    auc = core.evaluate(data.frame["Attrition_Num"], result.scores, 50)["ROC-AUC"]
    level, message = core.model_reliability(auc)
    box = {"weak": st.error, "moderate": st.warning,
           "good": st.success, "suspicious": st.warning}[level]
    box(f"Model reliability: **{level.title()}** (ROC-AUC {auc:.2f}). {message}")


def sidebar_controls(data):
    df, dept = data.frame, data.columns["department"]
    st.sidebar.header("🔍 Filters")
    departments = sorted(df[dept].unique())
    selected_depts = st.sidebar.multiselect("Department", departments, default=departments)
    genders = sorted(df["Gender"].unique())
    selected_genders = st.sidebar.multiselect("Gender", genders, default=genders)

    base_rate = df["Attrition_Num"].mean() * 100
    medium = int(np.clip(base_rate * 1.5, 10, 50))
    high = int(np.clip(base_rate * 3, medium + 10, 85))
    st.sidebar.header("⚙️ Risk Thresholds")
    thresholds = st.sidebar.slider("Medium / High risk from (%)", 0, 100, (medium, high))
    st.sidebar.caption(f"Overall attrition rate: {base_rate:.1f}%")
    mask = df[dept].isin(selected_depts) & df["Gender"].isin(selected_genders)
    return mask, thresholds


def gauge(value, medium, high):
    steps = [((0, medium), "Low"), ((medium, high), "Medium"), ((high, 100), "High")]
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, number={"suffix": "%", "valueformat": ".1f"},
        title={"text": "Attrition Risk"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#2c3e50"},
               "steps": [{"range": list(r), "color": LEVEL_COLORS[n]} for r, n in steps]}))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=60, b=10))
    return fig


def show_result(score, thresholds, subject, key):
    level = str(core.risk_levels(score, *thresholds))
    left, right = st.columns(2)
    left.plotly_chart(gauge(score, *thresholds), key=key)
    with right:
        st.markdown(f"### Risk level: {level}")
        box, advice = MESSAGES[level]
        box(f"{core.escape_markdown(subject)}: estimated **{score:.1f}%** risk of leaving. {advice}")


def dashboard_tab(view, dept):
    active = view[view["Attrition_Num"] == 0]
    tenure = view["YearsAtCompany"].mean()
    metrics = {
        "Total Employees": f"{len(view):,}",
        "Active": f"{len(active):,}",
        "Resigned": f"{int(view['Attrition_Num'].sum()):,}",
        "Attrition Rate": f"{view['Attrition_Num'].mean() * 100:.1f}%",
        "Avg. Tenure (yrs)": f"{tenure:.1f}" if np.isfinite(tenure) else "N/A",
    }
    for column, (label, value) in zip(st.columns(len(metrics)), metrics.items()):
        column.metric(label, value)

    left, right = st.columns(2)
    with left:
        st.subheader("Attrition Rate by Department")
        rates = (view.groupby(dept)["Attrition_Num"].mean().mul(100)
                 .rename("Attrition Rate (%)").reset_index()
                 .sort_values("Attrition Rate (%)"))
        st.plotly_chart(px.bar(rates, x="Attrition Rate (%)", y=dept,
                               orientation="h", text_auto=".1f"))
    with right:
        st.subheader("Tenure Distribution")
        if view["YearsAtCompany"].notna().any():
            st.plotly_chart(px.box(view, x="Status", y="YearsAtCompany", color="Status",
                                   color_discrete_map=STATUS_COLORS))
        else:
            st.info("No usable hire/termination dates.")

    left, right = st.columns(2)
    with left:
        st.subheader("Active Employees by Risk Level")
        counts = (active["Risk_Level"].value_counts()
                  .reindex(core.LEVELS, fill_value=0)
                  .rename_axis("Risk Level").reset_index(name="Employees"))
        st.plotly_chart(px.bar(counts, x="Risk Level", y="Employees", color="Risk Level",
                               color_discrete_map=LEVEL_COLORS, text_auto=True))
    with right:
        st.subheader("Headcount by Department")
        headcount = view.groupby([dept, "Status"]).size().reset_index(name="Employees")
        st.plotly_chart(px.bar(headcount, x=dept, y="Employees", color="Status",
                               barmode="group", color_discrete_map=STATUS_COLORS))


def manual_tab(data, result, thresholds):
    """The form is generated from the model features, so no input is silently ignored."""
    st.subheader("Predict Risk (Manual Input)")
    df = data.frame
    with st.form("manual_form"):
        columns = st.columns(3)
        values = {}
        for i, name in enumerate(data.features):
            slot = columns[i % 3]
            if name in data.numeric:
                series = df[name]
                values[name] = slot.number_input(
                    name, min_value=float(series.min()), max_value=float(series.max()),
                    value=float(series.median()), key=f"manual_{name}")
            else:
                options = sorted(df[name].dropna().unique())
                values[name] = slot.selectbox(name, options, key=f"manual_{name}")
        submitted = st.form_submit_button("Predict Risk 🚀")
    if submitted:
        row = pd.DataFrame([values])[data.features]
        score = result.model.predict_proba(row)[0, 1] * 100
        show_result(score, thresholds, "This profile", "gauge_manual")


def employee_tab(data, view, thresholds):
    st.subheader("Predict Risk for an Existing Employee")
    name, dept, role = (data.columns[k] for k in ("name", "department", "role"))
    if name is None:
        st.warning("No employee name column found in this file.")
        return
    first, second = st.columns(2)
    selected = first.selectbox("Department", sorted(view[dept].unique()), key="name_dept")
    query = second.text_input("Search name", key="name_search", max_chars=100)
    pool = view[view[dept] == selected]
    if query:
        pool = pool[pool[name].str.contains(query, case=False, regex=False, na=False)]
    if pool.empty:
        st.warning("No employees found.")
        return
    # Select by row index so employees who share a name stay distinct.
    index = st.selectbox("Employee", pool.sort_values(name).index,
                         format_func=lambda i: f"{pool.at[i, name]} (row {i + 1})")
    employee = pool.loc[index]
    tenure = employee["YearsAtCompany"]
    details = {
        "Gender": employee["Gender"],
        "Role": employee[role] if role else "N/A",
        "Tenure (yrs)": tenure if np.isfinite(tenure) else "N/A",
        "Status": employee["Status"],
    }
    for column, (label, value) in zip(st.columns(len(details)), details.items()):
        column.metric(label, value)
    if employee["Attrition_Num"] == 1:
        st.info("This employee has already resigned.")
    show_result(employee["Risk_Score"], thresholds, employee[name], "gauge_employee")


def at_risk_tab(data, view):
    st.subheader("Active Employees Ranked by Risk")
    levels = st.multiselect("Risk level", core.LEVELS[::-1], default=["High", "Medium"])
    wanted = [data.columns["name"], data.columns["department"], data.columns["role"],
              "Gender", "YearsAtCompany", "Risk_Score", "Risk_Level"]
    columns = list(dict.fromkeys(c for c in wanted if c))
    keep = (view["Attrition_Num"] == 0) & view["Risk_Level"].isin(levels)
    table = view.loc[keep, columns].sort_values("Risk_Score", ascending=False)
    st.dataframe(table, hide_index=True, column_config={
        "Risk_Score": st.column_config.ProgressColumn(
            "Risk Score", min_value=0, max_value=100, format="%.1f%%")})
    st.download_button("⬇️ Download as CSV", core.to_safe_csv(table),
                       "at_risk_employees.csv", "text/csv")


def insights_tab(data, result, thresholds):
    st.subheader("Model Performance (all employees, all departments)")
    y, high = data.frame["Attrition_Num"], thresholds[1]
    st.caption(f"{core.N_SPLITS}-fold cross-validation. Class metrics use the High threshold "
               f"({high}%). For Brier, lower is better.")
    metrics = core.evaluate(y, result.scores, high)
    for column, (label, value) in zip(st.columns(len(metrics)), metrics.items()):
        column.metric(label, f"{value:.3f}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Feature Importance** (permutation-based)")
        st.plotly_chart(px.bar(result.importance, x="Importance", y="Feature", orientation="h"))
    with right:
        st.markdown("**ROC Curve**")
        fpr, tpr, _ = roc_curve(y, result.scores)
        fig = go.Figure()
        fig.add_scatter(x=fpr, y=tpr, mode="lines", name="Model")
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash"))
        fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(fig)
    st.markdown("**Confusion Matrix**")
    matrix = confusion_matrix(y, result.scores >= high, labels=[0, 1])
    st.plotly_chart(px.imshow(matrix, text_auto=True, color_continuous_scale="Blues",
                              x=["Pred: Stay", "Pred: Leave"],
                              y=["Actual: Stay", "Actual: Leave"]))
    st.caption(core.escape_markdown("Features used: " + ", ".join(data.features)))


def finance_tab(view):
    st.subheader("💰 Financial Impact Analysis")
    st.caption("Scenario estimates only: scores are uncalibrated and have no fixed time horizon.")
    first, second, third = st.columns(3)
    replacement = first.number_input("Replacement Cost ($)", 1000, 200000, 15000, 1000)
    program = second.number_input("Program Cost per Employee ($)", 0, 100000, 2000, 500)
    effectiveness = third.slider("Program Effectiveness (%)", 0, 100, 40, 5)

    active = view[view["Attrition_Num"] == 0]
    high_risk = active[active["Risk_Level"] == "High"]
    expected_loss = active["Risk_Score"].sum() / 100 * replacement
    cols = st.columns(3)
    cols[0].metric("Loss to date (resigned)",
                   f"${view['Attrition_Num'].sum() * replacement:,.0f}")
    cols[1].metric("Expected future loss", f"${expected_loss:,.0f}")
    cols[2].metric("High-risk active employees", len(high_risk))

    st.markdown("### Targeted Retention Program (High-risk employees)")
    eco = core.retention_economics(high_risk["Risk_Score"], replacement, effectiveness, program)
    cols = st.columns(4)
    cols[0].metric("Program cost", f"${eco['cost']:,.0f}")
    cols[1].metric("Expected savings", f"${eco['savings']:,.0f}")
    cols[2].metric("Net benefit", f"${eco['net']:,.0f}")
    cols[3].metric("ROI", "N/A" if eco["roi"] is None else f"{eco['roi']:,.0f}%")
    if eco["net"] > 0:
        st.success("✅ The program is expected to pay for itself.")
    else:
        st.warning("⚠️ At these assumptions the program shows no net benefit.")

    st.markdown("### What-If Simulation")
    reduction = st.slider("Reduce attrition by (%)", 0, 100, 0, 5)
    st.info(f"Savings on expected loss: **${expected_loss * reduction / 100:,.0f}**")


def main():
    st.set_page_config(page_title="HR Attrition Pro", page_icon="🏢", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    source = st.session_state.get("source")
    if source is None:
        home_page()
        return

    st.sidebar.button("🏠 Back to Home", on_click=go_home)
    st.sidebar.caption(core.escape_markdown(f"📄 {source['name']}"))
    st.title(f"🏢 {PROJECT_NAME}")
    loaded = safely(analyze, source["content"])
    if loaded is None:
        st.stop()
    data, result = loaded
    if source["demo"]:
        st.info("🧪 Demo mode: this data is synthetic, so the results are not real findings.")
    for message in data.warnings:
        st.warning(message)
    reliability_banner(data, result)
    mask, thresholds = sidebar_controls(data)
    scored = data.frame.assign(
        Risk_Score=result.scores,
        Risk_Level=core.risk_levels(result.scores, *thresholds))
    view = scored[mask]
    if view.empty:
        st.warning("No employees match the selected filters.")
        st.stop()

    tabs = st.tabs(["📊 Dashboard", "🎯 Predict (Manual)", "👤 Predict (By Name)",
                    "🚨 At-Risk Employees", "🧠 AI Insights", "💰 Financial Model"])
    with tabs[0]:
        dashboard_tab(view, data.columns["department"])
    with tabs[1]:
        manual_tab(data, result, thresholds)
    with tabs[2]:
        employee_tab(data, view, thresholds)
    with tabs[3]:
        at_risk_tab(data, view)
    with tabs[4]:
        insights_tab(data, result, thresholds)
    with tabs[5]:
        finance_tab(view)


if __name__ == "__main__":
    main()
