"""Streamlit UI. Run with: streamlit run app.py

Handles sensitive HR data. Users register with a first and last name, confirm their
email with a code and log in (see auth.py); each plan limits how many customer files
can be analysed. Online payment is a future feature (payments.py is not used yet).
Deploy behind HTTPS.
"""
import html
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, roc_curve

import attrition_core as core
import auth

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
.topbar {display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap;
    gap: 10px; padding: 12px 20px; border-radius: 14px; margin-bottom: 18px;
    background: rgba(120,120,120,.08); border: 1px solid rgba(120,120,120,.2);}
.topbar .who {font-size: 1.15rem; font-weight: 600;}
.badge {display: inline-block; padding: 3px 12px; border-radius: 999px; margin-left: 8px;
    font-size: .8rem; font-weight: 600; color: #fff; background: #2563eb;}
.badge.free {background: #6b7280;}
.plan-card {padding: 18px; border-radius: 16px; border: 1px solid rgba(120,120,120,.25);
    background: rgba(120,120,120,.06); min-height: 210px;}
.plan-card.current {border: 2px solid #2563eb;}
.plan-card .price {font-size: 1.8rem; font-weight: 700;}
.auth-brand {padding: 36px 30px; border-radius: 22px; color: #fff; min-height: 540px;
    background: linear-gradient(145deg, #1e3a8a, #2563eb 55%, #0891b2); animation: rise .7s ease-out;}
.auth-brand .auth-logo {font-size: 3rem;}
.auth-brand h2 {color: #fff; margin: 6px 0 8px;}
.auth-brand p {color: #dbeafe; font-size: 1.05rem;}
.auth-brand ul {list-style: none; padding: 0; margin: 22px 0;}
.auth-brand li {padding: 8px 0; font-size: 1.02rem;}
.auth-note {background: rgba(255,255,255,.14); border-radius: 12px; padding: 10px 14px;
    margin-top: 10px; font-size: .95rem;}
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
    if not is_demo:  # demo data is free and never counted
        user = st.session_state["user"]
        if not auth.can_open(user, content):
            st.session_state["flash"] = ("You have used all the files in your plan. "
                                         "Upgrade to analyse more customer files.")
            st.session_state["view"] = "plans"
            st.rerun()
        auth.record_usage(user, content, name)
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
    st.caption("🔒 Your files are processed in memory and are not stored.")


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


AUTH_MODES = ("🔑 Sign in", "✨ Create account", "📧 Verify email", "🔒 Forgot password")


def _go_to(mode, email=None, message=None):
    """Opens another part of the login screen on the next run."""
    st.session_state["next_mode"] = mode
    if email:
        st.session_state["pending_email"] = email
    if message:
        st.session_state["auth_flash"] = message
    st.rerun()


def _brand_panel():
    free_files = auth.PLANS["free"]["limit"]
    st.markdown(
        '<div class="auth-brand"><div class="auth-logo">🏢</div>'
        f"<h2>{PROJECT_NAME}</h2>"
        "<p>Find out who may leave, and what it would cost, before it happens.</p>"
        "<ul><li>📊 Interactive attrition dashboard</li>"
        "<li>🎯 Risk prediction for any employee</li>"
        "<li>🚨 Ranked at-risk list you can export</li>"
        "<li>💰 Retention cost and benefit model</li></ul>"
        f'<div class="auth-note">🎁 Your first {free_files} customer files are free</div>'
        '<div class="auth-note">🔒 Files are processed in memory and never stored</div></div>',
        unsafe_allow_html=True)


def _signin_form():
    st.markdown("### Welcome back 👋")
    st.caption("Sign in to continue to your dashboard.")
    if st.session_state.get("pending_email") and not st.session_state.get("login_email"):
        st.session_state["login_email"] = st.session_state["pending_email"]
    with st.form("login_form"):
        email = st.text_input("Email", key="login_email", max_chars=120, placeholder="you@company.com")
        password = st.text_input("Password", type="password", key="login_pw", max_chars=128)
        submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
    if submitted:
        user_id, message = auth.authenticate(email, password)
        if user_id is not None:
            st.session_state["user_id"] = user_id
            st.rerun()
        if message == auth.UNVERIFIED_MESSAGE:
            _go_to(AUTH_MODES[2], email.strip().lower(), message)
        st.error(message)
    forgot, signup = st.columns(2)
    if forgot.button("Forgot password?", key="to_forgot", use_container_width=True):
        _go_to(AUTH_MODES[3], email.strip().lower())
    if signup.button("Create a free account", key="to_signup", use_container_width=True):
        _go_to(AUTH_MODES[1])


def _signup_form():
    st.markdown("### Create your account ✨")
    st.caption(f"Free to start: your first {auth.PLANS['free']['limit']} customer files cost nothing.")
    with st.form("signup_form"):
        first_col, last_col = st.columns(2)
        first = first_col.text_input("First name", key="reg_first", max_chars=30)
        last = last_col.text_input("Last name", key="reg_last", max_chars=30)
        email = st.text_input("Email", key="reg_email", max_chars=120, placeholder="you@company.com")
        password = st.text_input(f"Password ({auth.MIN_PASSWORD}+ characters)", type="password",
                                 key="reg_pw", max_chars=128)
        confirm = st.text_input("Confirm password", type="password", key="reg_pw2", max_chars=128)
        submitted = st.form_submit_button("Create account", type="primary", use_container_width=True)
    if submitted:
        if password != confirm:
            st.error("Passwords do not match.")
        else:
            ok, message = auth.register(first, last, email, password)
            if not ok:
                st.error(message)
            else:
                _go_to(AUTH_MODES[2] if auth.email_configured() else AUTH_MODES[0],
                       email.strip().lower(), message)
    st.caption("Already have an account? Choose Sign in above.")


def _verify_form():
    st.markdown("### Confirm your email 📧")
    if not auth.email_configured():
        st.info("Email is not set up on this server, so there is nothing to confirm. "
                "You can sign in directly.")
        return
    st.caption(f"Enter the 6-digit code we emailed you. It is valid for {auth.CODE_MINUTES} minutes.")
    if st.session_state.get("pending_email") and not st.session_state.get("verify_email"):
        st.session_state["verify_email"] = st.session_state["pending_email"]
    email = st.text_input("Email", key="verify_email", max_chars=120)
    code = st.text_input("6-digit code", key="verify_code", max_chars=6, placeholder="123456")
    confirm, resend = st.columns(2)
    if confirm.button("Confirm email", type="primary", use_container_width=True):
        ok, message = auth.verify_email(email, code)
        if ok:
            _go_to(AUTH_MODES[0], email.strip().lower(), message)
        st.error(message)
    if resend.button("Resend code", use_container_width=True):
        ok, message = auth.send_code(email, "verify")
        (st.success if ok else st.error)(message)


def _forgot_form():
    st.markdown("### Reset your password 🔒")
    if not auth.email_configured():
        st.info("Email is not set up on this server, so passwords cannot be reset by email. "
                "Please contact the administrator.")
        return
    st.caption("Step 1: we email you a code. Step 2: enter the code with a new password.")
    if st.session_state.get("pending_email") and not st.session_state.get("reset_email"):
        st.session_state["reset_email"] = st.session_state["pending_email"]
    email = st.text_input("Email", key="reset_email", max_chars=120)
    if st.button("Send me a code", use_container_width=True):
        ok, message = auth.send_code(email, "reset")
        (st.success if ok else st.error)(message)
    code = st.text_input("6-digit code", key="reset_code", max_chars=6, placeholder="123456")
    password = st.text_input("New password", type="password", key="reset_pw", max_chars=128)
    confirm = st.text_input("Confirm new password", type="password", key="reset_pw2", max_chars=128)
    if st.button("Change password", type="primary", use_container_width=True):
        if password != confirm:
            st.error("Passwords do not match.")
        else:
            ok, message = auth.reset_password(email, code, password)
            if ok:
                _go_to(AUTH_MODES[0], email.strip().lower(), message)
            st.error(message)


def login_page():
    if "next_mode" in st.session_state:  # set by _go_to before this page was redrawn
        st.session_state["auth_mode"] = st.session_state.pop("next_mode")
    left, right = st.columns([5, 6], gap="large")
    with left:
        _brand_panel()
    with right:
        mode = st.radio("Account", AUTH_MODES, horizontal=True, key="auth_mode",
                        label_visibility="collapsed")
        flash = st.session_state.pop("auth_flash", None)
        if flash:
            st.success(flash)
        with st.container(border=True):
            {AUTH_MODES[0]: _signin_form, AUTH_MODES[1]: _signup_form,
             AUTH_MODES[2]: _verify_form, AUTH_MODES[3]: _forgot_form}[mode]()
        if auth.support_email():
            st.caption(f"💬 Need help? Email us at {auth.support_email()}")


def logout():
    st.session_state.clear()


def topbar(user):
    """Greeting with the user's name, plan badge, remaining files and navigation."""
    plan = auth.PLANS[user["plan"]]
    used, limit = auth.quota(user)
    left_over = "Unlimited" if limit is None else f"{max(limit - used, 0)} of {limit} files left"
    name = html.escape(user["first_name"] or user["name"])
    st.markdown(
        f'<div class="topbar"><span class="who">👋 Welcome, {name}'
        f'<span class="badge {"free" if user["plan"] == "free" else ""}">'
        f'{plan["icon"]} {plan["label"]}</span></span>'
        f"<span>📂 {left_over}</span></div>", unsafe_allow_html=True)
    left, admin_col, help_col, middle, right = st.columns([4, 1.3, 1.4, 1.3, 1])
    if auth.is_admin(user) and admin_col.button("🛠 Admin", use_container_width=True):
        st.session_state["view"] = "admin"
        st.rerun()
    if help_col.button("💬 Support", use_container_width=True):
        st.session_state["view"] = "support"
        st.rerun()
    if middle.button("💎 Plans", use_container_width=True):
        st.session_state["view"] = "plans"
        st.rerun()
    right.button("Log out", on_click=logout, use_container_width=True)


def coming_soon_box(plan_key):
    """Online payment is a future feature, so an upgrade click only explains that."""
    plan = auth.PLANS[plan_key]
    with st.container(border=True):
        st.markdown(f"#### Sorry 😞\n**{plan['icon']} {plan['label']}** cannot be bought online yet.")
        st.write("Online payment is a future feature and is not available yet.")
        st.caption("For now, please contact support and we will activate this plan for your account.")
        ok_col, help_col = st.columns(2)
        if ok_col.button("OK", key="coming_soon_ok", use_container_width=True):
            st.session_state.pop("checkout_plan", None)
            st.rerun()
        if help_col.button("💬 Contact support", key="coming_soon_support", type="primary",
                           use_container_width=True):
            st.session_state["support_subject"] = f"Plan request: {plan['label']}"
            st.session_state["view"] = "support"
            st.session_state.pop("checkout_plan", None)
            st.rerun()


def plans_page(user):
    st.markdown("## 💎 Plans & Billing")
    flash, done = st.session_state.pop("flash", None), st.session_state.pop("flash_ok", None)
    if flash:
        st.warning(flash)
    if done:
        st.success(done)
    st.info("💡 Online payment is coming in a future version. "
            "Until then, an administrator can activate a plan for you.")
    used, limit = auth.quota(user)
    st.caption(f"Files used in your current allowance: **{used}**"
               + ("" if limit is None else f" / {limit}"))
    if user["plan_expires"] and user["plan"] != "free":
        st.caption(f"Your {auth.PLANS[user['plan']]['label']} plan expires on "
                   f"{user['plan_expires'][:10]}.")
    for column, (key, plan) in zip(st.columns(len(auth.PLANS)), auth.PLANS.items()):
        current = key == user["plan"]
        perks = "".join(f"<li>{p}</li>" for p in plan["perks"])
        price = ("Free" if plan["price"] == 0
                 else f"{plan['price']:,} <small>{auth.CURRENCY}/mo</small>")
        with column:
            st.markdown(
                f'<div class="plan-card {"current" if current else ""}">'
                f'<h3>{plan["icon"]} {plan["label"]}</h3><div class="price">{price}</div>'
                f"<ul>{perks}</ul></div>", unsafe_allow_html=True)
            if current:
                st.button("✅ Current plan", key=f"plan_{key}", disabled=True,
                          use_container_width=True)
            elif key != "free":
                if st.button(f"Upgrade to {plan['label']}", key=f"plan_{key}",
                             type="primary", use_container_width=True):
                    st.session_state["checkout_plan"] = key
                    st.rerun()
    chosen = st.session_state.get("checkout_plan")
    if chosen in auth.PLANS:
        coming_soon_box(chosen)
    if st.button("← Back"):
        st.session_state["view"] = "app"
        st.rerun()


def support_page(user):
    """Contact form: the message is emailed to the support mailbox (SUPPORT_EMAIL)."""
    st.markdown("## 💬 Support")
    st.caption("Tell us what you need. We will answer by email.")
    flash = st.session_state.pop("support_flash", None)
    if flash:
        st.success(flash)
    if not auth.support_configured():
        st.info("Support by email is not set up on this server yet.")
    else:
        n = st.session_state.get("support_n", 0)  # a new number gives empty fields after a send
        if st.session_state.get("support_subject"):
            st.session_state[f"support_subject_{n}"] = st.session_state.pop("support_subject")
        with st.form("support_form"):
            name = st.text_input("Your name", value=user["name"], max_chars=60, key=f"support_name_{n}")
            email = st.text_input("Your email (we reply here)", value=user["email"], max_chars=120,
                                  key=f"support_email_{n}")
            subject = st.text_input("Subject", max_chars=100, key=f"support_subject_{n}")
            message = st.text_area("Message", max_chars=auth.SUPPORT_MAX_MESSAGE, height=180,
                                   placeholder="Describe your question or problem...",
                                   key=f"support_message_{n}")
            sent = st.form_submit_button("Send message", type="primary", use_container_width=True)
        if sent:
            ok, text = auth.send_support_message(user, name, email, subject, message)
            if ok:
                st.session_state["support_flash"] = text
                st.session_state["support_n"] = n + 1
                st.rerun()
            st.error(text)
    if st.button("← Back", key="support_back"):
        st.session_state["view"] = "app"
        st.rerun()


def admin_page(user):
    """Owner-only: users, plans, payments and the activity log."""
    if not auth.is_admin(user):  # never trust the button alone
        st.error("Not allowed.")
        return
    st.markdown("## 🛠 Admin Dashboard")
    flash = st.session_state.pop("admin_flash", None)
    if flash:
        st.success(flash)
    st.info("💡 Online payment is a future feature, so plans are activated here by hand. "
            "Revenue and MRR stay at 0 until payment is released.")
    stats = auth.admin_stats()
    money = lambda v: f"{v:,.0f} {auth.CURRENCY}"  # noqa: E731
    row1 = st.columns(4)
    row1[0].metric("Total revenue", money(stats["revenue_total"]))
    row1[1].metric("Last 30 days", money(stats["revenue_30d"]))
    row1[2].metric("Monthly recurring (MRR)", money(stats["mrr"]))
    row1[3].metric("Active subscribers", stats["active_subs"])
    row2 = st.columns(4)
    row2[0].metric("Users", stats["users"])
    row2[1].metric("New (7 days)", stats["new_7d"])
    row2[2].metric("Free → Paid", f"{stats['conversion']:.1f}%")
    row2[3].metric("Files analysed", stats["analyses"])

    users, payments = pd.DataFrame(auth.admin_users()), pd.DataFrame(auth.admin_payments())
    tab_users, tab_pay, tab_log = st.tabs(["👥 Users", "💳 Payments", "📜 Activity log"])
    with tab_users:
        if users.empty:
            st.info("No users yet.")
        else:
            st.plotly_chart(px.pie(users, names="plan", title="Users by plan", hole=.4),
                            key="admin_pie")
            st.dataframe(users.assign(email_verified=users["email_verified"].map({1: "✅", 0: "❌"})),
                         hide_index=True)
            st.markdown("**Activate a plan for a user** (free, no revenue recorded)")
            by_id = users.set_index("id")
            with st.form("grant_form"):
                left, right = st.columns(2)
                target = left.selectbox(
                    "User", users["id"],
                    format_func=lambda i: f"{by_id.at[i, 'first_name']} {by_id.at[i, 'last_name']}"
                                          f" - {by_id.at[i, 'email']} ({by_id.at[i, 'plan']})")
                plan = right.selectbox("Plan", list(auth.PLANS),
                                       format_func=lambda k: auth.PLANS[k]["label"])
                granted = st.form_submit_button("Activate plan", type="primary")
            if granted:
                auth.set_plan(int(target), plan, source="admin")
                days = "" if plan == "free" else f" It lasts {auth.PLAN_DAYS} days."
                st.session_state["admin_flash"] = (
                    f"✅ {auth.PLANS[plan]['label']} plan set for "
                    f"{by_id.at[target, 'first_name']} {by_id.at[target, 'last_name']}.{days}")
                st.rerun()
    with tab_pay:
        if payments.empty:
            st.info("No payments yet. Online payment is a future feature.")
        else:
            payments["day"] = payments["created_at"].str[:10]
            daily = payments.groupby("day")["amount"].sum().reset_index()
            st.plotly_chart(px.bar(daily, x="day", y="amount",
                                   title=f"Revenue per day ({auth.CURRENCY})"), key="admin_rev")
            payments = payments.drop(columns="day")
            st.dataframe(payments, hide_index=True)
            st.download_button("⬇️ Download payments CSV", core.to_safe_csv(payments),
                               "payments.csv", "text/csv")
    with tab_log:
        log = pd.DataFrame(auth.admin_activity())
        if log.empty:
            st.info("No activity yet.")
        else:
            st.dataframe(log, hide_index=True)
            st.download_button("⬇️ Download log CSV", core.to_safe_csv(log),
                               "activity_log.csv", "text/csv")
    if st.button("← Back"):
        st.session_state["view"] = "app"
        st.rerun()


def main():
    st.set_page_config(page_title="HR Attrition Pro", page_icon="🏢", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    auth.init_db()
    user = auth.get_user(st.session_state["user_id"]) if "user_id" in st.session_state else None
    if user is None:
        st.session_state.pop("user_id", None)  # deleted account: back to login
        login_page()
        return
    st.session_state["user"] = user  # refreshed on every run so plan changes apply at once
    topbar(user)
    view_name = st.session_state.get("view")
    if view_name == "plans":
        plans_page(user)
        return
    if view_name == "admin":
        admin_page(user)
        return
    if view_name == "support":
        support_page(user)
        return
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
