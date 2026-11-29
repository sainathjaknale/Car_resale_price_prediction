"""Classy White & Orange Streamlit Frontend for Car Resale Price Prediction."""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import streamlit as st

from predictor import (
    format_inr,
    load_model_bundle,
    predict_five_year_variation,
    predict_resale_price,
)

st.set_page_config(
    page_title="AutoValuate | Car Resale Price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Classy White & Orange Custom Styling
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #1E293B;
    }

    .stApp {
        background: linear-gradient(180deg, #FFFFFF 0%, #FFFBF7 100%);
    }

    .block-container {
        max-width: 1080px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Hide default Streamlit header chrome for cleaner classy presentation */
    header[data-testid="stHeader"] {
        background: rgba(255, 255, 255, 0.85);
        backdrop-filter: blur(8px);
    }

    /* Step progress bar */
    .stepper {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.6rem;
        background: #FFFFFF;
        border: 1px solid #FED7AA;
        border-radius: 16px;
        padding: 0.75rem 1.2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 16px rgba(249, 115, 22, 0.06);
    }
    .step-item {
        flex: 1;
        display: flex;
        align-items: center;
        gap: 0.55rem;
        font-size: 0.88rem;
        font-weight: 600;
        color: #94A3B8;
        padding: 0.45rem 0.75rem;
        border-radius: 10px;
    }
    .step-item.active {
        background: #FFF7ED;
        color: #EA580C;
        border: 1px solid #FDBA74;
    }
    .step-item.done {
        color: #C2410C;
    }
    .step-badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 24px;
        height: 24px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        background: #F1F5F9;
        color: #64748B;
    }
    .step-item.active .step-badge {
        background: #F97316;
        color: #FFFFFF;
    }
    .step-item.done .step-badge {
        background: #FFEDD5;
        color: #EA580C;
    }

    /* Hero Banner */
    .hero-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #FFF7ED 100%);
        border: 1px solid #FED7AA;
        border-left: 6px solid #F97316;
        border-radius: 18px;
        padding: 1.6rem 2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(249, 115, 22, 0.08);
    }
    .hero-eyebrow {
        display: inline-block;
        background: #FFEDD5;
        color: #C2410C;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
    }
    .hero-sub {
        font-size: 0.98rem;
        color: #475569;
        margin: 0;
    }

    /* Form & Content Cards */
    .surface-card {
        background: #FFFFFF;
        border: 1px solid #F1E5D8;
        border-radius: 18px;
        padding: 1.5rem 1.75rem;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.04);
        margin-bottom: 1.25rem;
    }

    /* Prediction Spotlight Card */
    .price-spotlight {
        background: linear-gradient(135deg, #FFFFFF 0%, #FFF7ED 60%, #FFEDD5 100%);
        border: 1.5px solid #FB923C;
        border-radius: 22px;
        padding: 2.2rem 2rem;
        text-align: center;
        box-shadow: 0 14px 36px rgba(249, 115, 22, 0.14);
        margin-bottom: 1.5rem;
    }
    .price-label {
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #C2410C;
        margin-bottom: 0.45rem;
    }
    .price-value {
        font-size: 3.1rem;
        font-weight: 800;
        color: #EA580C;
        margin: 0.15rem 0;
        letter-spacing: -0.02em;
    }
    .price-meta {
        font-size: 1rem;
        color: #475569;
        font-weight: 500;
    }

    /* Mini KPI / Spec Tiles */
    .kpi-tile {
        background: #FFFFFF;
        border: 1px solid #FED7AA;
        border-radius: 14px;
        padding: 1rem 1.1rem;
        text-align: left;
        box-shadow: 0 2px 10px rgba(249, 115, 22, 0.05);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #9A3412;
        margin-bottom: 0.3rem;
    }
    .kpi-val {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0F172A;
    }

    /* Buttons */
    div.stButton > button[kind="primary"],
    div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(90deg, #EA580C 0%, #F97316 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 1.5rem;
        font-weight: 700;
        font-size: 1rem;
        letter-spacing: 0.01em;
        box-shadow: 0 8px 18px rgba(234, 88, 12, 0.25);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
        width: 100%;
    }
    div.stButton > button[kind="primary"]:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        background: linear-gradient(90deg, #C2410C 0%, #EA580C 100%);
        box-shadow: 0 10px 22px rgba(234, 88, 12, 0.34);
        transform: translateY(-1px);
    }
    div.stButton > button[kind="secondary"] {
        background: #FFFFFF;
        color: #EA580C;
        border: 1.5px solid #FDBA74;
        border-radius: 12px;
        padding: 0.7rem 1.25rem;
        font-weight: 600;
        width: 100%;
    }
    div.stButton > button[kind="secondary"]:hover {
        background: #FFF7ED;
        border-color: #F97316;
        color: #C2410C;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

bundle = load_model_bundle()
catalog = bundle["reference"]["car_catalog"]
popular_models = sorted(
    catalog.keys(), key=lambda m: (-catalog[m]["count"], m)
)


def init_state() -> None:
    prev = st.session_state.get("prediction_inputs")
    base = prev if prev else catalog[popular_models[0]]
    prev_is_custom = bool(prev and prev.get("use_custom_model"))
    selected = (
        prev["car_model"]
        if prev and not prev_is_custom and prev["car_model"] in catalog
        else popular_models[0]
    )
    defaults = {
        "page": "home",
        "selected_model": selected,
        "last_autofilled_model": selected,
        "use_custom_model": prev_is_custom,
        "custom_model_name": prev["car_model"] if prev_is_custom else "Maruti Swift VXI",
        "km_driven": int(base["km_driven"]),
        "mileage": float(base["mileage"]),
        "seats": int(base["seats"]),
        "transmission": str(base["transmission"]),
        "torque": float(base["torque"]),
        "year": int(base["year"]),
        "prediction_inputs": None,
        "predicted_price": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()


def render_stepper(active_page: str) -> None:
    steps = [
        ("home", "1", "Car Details"),
        ("prediction", "2", "Price Prediction"),
        ("visualizations", "3", "Model Graphs"),
        ("forecast", "4", "5-Year Forecast"),
    ]
    order = {k: idx for idx, (k, _, _) in enumerate(steps)}
    cur_idx = order.get(active_page, 0)

    items_html = []
    for idx, (_, num, label) in enumerate(steps):
        cls = "active" if idx == cur_idx else ("done" if idx < cur_idx else "")
        items_html.append(
            f'<div class="step-item {cls}"><span class="step-badge">{num}</span><span>{label}</span></div>'
        )
    st.markdown(f'<div class="stepper">{"".join(items_html)}</div>', unsafe_allow_html=True)


def on_model_change() -> None:
    chosen = st.session_state["selected_model"]
    if chosen in catalog and chosen != st.session_state.get("last_autofilled_model"):
        spec = catalog[chosen]
        st.session_state["km_driven"] = int(spec["km_driven"])
        st.session_state["mileage"] = float(spec["mileage"])
        st.session_state["seats"] = int(spec["seats"])
        st.session_state["transmission"] = str(spec["transmission"])
        st.session_state["torque"] = float(spec["torque"])
        st.session_state["year"] = int(spec["year"])
        st.session_state["last_autofilled_model"] = chosen


# ---------------------------------------------------------------------------
# PAGE 1: HOME — Car Specification Input
# ---------------------------------------------------------------------------
def render_home_page() -> None:
    render_stepper("home")
    st.markdown(
        """
        <div class="hero-card">
            <span class="hero-eyebrow">Smart Valuation Engine</span>
            <h1 class="hero-title">Car Resale Price Calculator</h1>
            <p class="hero-sub">
                Enter your vehicle specifications below to estimate its fair resale value using our trained regression model.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="surface-card">', unsafe_allow_html=True)
    st.subheader("Vehicle Specifications")

    use_custom = st.checkbox(
        "Enter a custom car model name (not listed in catalog)",
        key="use_custom_model",
    )

    col1, col2 = st.columns(2, gap="large")
    with col1:
        if use_custom:
            car_model = st.text_input(
                "Car Model",
                key="custom_model_name",
                placeholder="e.g., Hyundai Creta SX, Maruti Swift VXI",
            )
        else:
            car_model = st.selectbox(
                "Car Model",
                options=popular_models,
                key="selected_model",
                on_change=on_model_change,
                help="Selecting a model pre-fills its typical factory specs, which you can customize freely.",
            )

        km_driven = st.number_input(
            "KM Driven",
            min_value=100,
            max_value=1000000,
            step=1000,
            key="km_driven",
        )

        mileage = st.number_input(
            "Mileage (kmpl)",
            min_value=5.0,
            max_value=45.0,
            step=0.1,
            format="%.2f",
            key="mileage",
        )

        seats = st.selectbox(
            "Seats",
            options=[2, 4, 5, 6, 7, 8, 9, 10, 14],
            key="seats",
        )

    with col2:
        transmission = st.selectbox(
            "Transmission",
            options=["Manual", "Automatic"],
            key="transmission",
        )

        torque = st.number_input(
            "Torque (Nm)",
            min_value=30.0,
            max_value=900.0,
            step=1.0,
            format="%.1f",
            key="torque",
        )

        year = st.number_input(
            "Year of Manufacturing",
            min_value=1985,
            max_value=2026,
            step=1,
            key="year",
        )

        st.markdown(
            """
            <div style="background:#FFF7ED;border:1px solid #FED7AA;border-radius:12px;padding:0.9rem 1rem;margin-top:0.5rem;">
                <div style="font-size:0.78rem;font-weight:700;color:#C2410C;text-transform:uppercase;letter-spacing:0.05em;">
                    Active Model Accuracy
                </div>
                <div style="font-size:0.95rem;color:#1E293B;font-weight:600;margin-top:0.2rem;">
                    Gradient Boosting Regressor &middot; R² = 93.99%
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

    # Bottom Submit Box / Button as specified
    if st.button("Show Price Prediction", type="primary", width="stretch"):
        clean_model_name = (car_model or "").strip() or popular_models[0]
        pred_price = predict_resale_price(
            bundle=bundle,
            car_model=clean_model_name,
            km_driven=float(km_driven),
            mileage=float(mileage),
            seats=int(seats),
            transmission=str(transmission),
            torque=float(torque),
            year=int(year),
        )
        st.session_state["prediction_inputs"] = {
            "car_model": clean_model_name,
            "use_custom_model": bool(use_custom),
            "km_driven": int(km_driven),
            "mileage": float(mileage),
            "seats": int(seats),
            "transmission": str(transmission),
            "torque": float(torque),
            "year": int(year),
        }
        st.session_state["predicted_price"] = pred_price
        st.session_state["page"] = "prediction"
        st.rerun()


# ---------------------------------------------------------------------------
# PAGE 2: PREDICTED PRICE
# ---------------------------------------------------------------------------
def render_prediction_page() -> None:
    inputs = st.session_state.get("prediction_inputs")
    price = st.session_state.get("predicted_price")
    if not inputs or price is None:
        st.session_state["page"] = "home"
        st.rerun()
        return

    render_stepper("prediction")

    lakhs = price / 100000.0
    low_est = format_inr(price * 0.94)
    high_est = format_inr(price * 1.06)
    best_r2 = bundle["best_metrics"]["r2_score"] * 100

    st.markdown(
        f"""
        <div class="price-spotlight">
            <div class="price-label">Estimated Resale Valuation</div>
            <div class="price-value">{format_inr(price)}</div>
            <div class="price-meta">
                Approx. <strong>&#8377; {lakhs:.2f} Lakhs</strong> &nbsp;|&nbsp;
                Fair Market Band: <strong>{low_est} &ndash; {high_est}</strong>
            </div>
            <div style="margin-top:0.8rem;">
                <span class="hero-eyebrow">{bundle['best_model_name']} &middot; Test R² {best_r2:.2f}%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="surface-card">', unsafe_allow_html=True)
    st.subheader("Entered Vehicle Summary")
    row1 = st.columns(4, gap="medium")
    specs_row1 = [
        ("Car Model", inputs["car_model"]),
        ("Year of Manufacturing", str(inputs["year"])),
        ("KM Driven", f"{inputs['km_driven']:,} km"),
        ("Transmission", inputs["transmission"]),
    ]
    for col, (lbl, val) in zip(row1, specs_row1):
        with col:
            st.markdown(
                f'<div class="kpi-tile"><div class="kpi-label">{lbl}</div><div class="kpi-val">{val}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
    row2 = st.columns(3, gap="medium")
    specs_row2 = [
        ("Mileage", f"{inputs['mileage']:.2f} kmpl"),
        ("Torque", f"{inputs['torque']:.1f} Nm"),
        ("Seating Capacity", f"{inputs['seats']} Seats"),
    ]
    for col, (lbl, val) in zip(row2, specs_row2):
        with col:
            st.markdown(
                f'<div class="kpi-tile"><div class="kpi-label">{lbl}</div><div class="kpi-val">{val}</div></div>',
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)

    # Bottom navigation buttons
    bcol1, bcol2 = st.columns([1, 2.5], gap="medium")
    with bcol1:
        if st.button("← Edit Car Details", type="secondary", width="stretch"):
            st.session_state["page"] = "home"
            st.rerun()
    with bcol2:
        if st.button(
            "Show in Visualization Graphs of that Regression Model",
            type="primary",
            width="stretch",
        ):
            st.session_state["page"] = "visualizations"
            st.rerun()


# ---------------------------------------------------------------------------
# PAGE 3: REGRESSION MODEL VISUALIZATION GRAPHS
# ---------------------------------------------------------------------------
def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=9)
    ax.grid(True, linestyle="--", alpha=0.35, color="#FDBA74")


def render_visualizations_page() -> None:
    if not st.session_state.get("prediction_inputs"):
        st.session_state["page"] = "home"
        st.rerun()
        return

    render_stepper("visualizations")
    best_metrics = bundle["best_metrics"]
    comp_df = pd.DataFrame(bundle["comparison"])

    st.markdown(
        f"""
        <div class="hero-card">
            <span class="hero-eyebrow">Model Performance Diagnostics</span>
            <h1 class="hero-title">{bundle['best_model_name']} Visualizations</h1>
            <p class="hero-sub">
                Evaluation graphs on the held-out test split (20% of 6,926 deduplicated vehicles) and multi-model accuracy benchmarks.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    kpis = [
        ("Test R² Accuracy", f"{best_metrics['r2_score'] * 100:.2f}%"),
        ("5-Fold CV R²", f"{best_metrics['cv_r2_mean'] * 100:.2f}%"),
        ("Test RMSE", format_inr(best_metrics["rmse"])),
        ("Test MAE", format_inr(best_metrics["mae"])),
    ]
    for col, (lbl, val) in zip((k1, k2, k3, k4), kpis):
        with col:
            st.markdown(
                f'<div class="kpi-tile"><div class="kpi-label">{lbl}</div><div class="kpi-val" style="color:#EA580C;">{val}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # Row 1 of charts: Model Comparison + Actual vs Predicted
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown('<div class="surface-card">', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        fig.patch.set_facecolor("#FFFFFF")
        _style_ax(ax)
        models_rev = comp_df["model"].iloc[::-1]
        r2_rev = comp_df["r2_score"].iloc[::-1]
        bar_colors = ["#FED7AA" if m != bundle["best_model_name"] else "#EA580C" for m in models_rev]
        bars = ax.barh(models_rev, r2_rev, color=bar_colors, edgecolor="#FFFFFF", height=0.62)
        ax.set_xlim(0, 1.08)
        ax.set_title("Model Accuracy Comparison (Test R²)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
        ax.set_xlabel("R² Score", color="#475569", fontweight="bold")
        for bar, val in zip(bars, r2_rev):
            ax.text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=8.5, fontweight="bold", color="#9A3412")
        plt.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="surface-card">', unsafe_allow_html=True)
        y_test_l = bundle["eval_y_test"] / 1e5
        y_pred_l = bundle["eval_y_pred"] / 1e5
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        fig.patch.set_facecolor("#FFFFFF")
        _style_ax(ax)
        ax.scatter(y_test_l, y_pred_l, alpha=0.5, s=26, color="#F97316", edgecolors="#FFFFFF", linewidth=0.4)
        lim = float(max(y_test_l.max(), y_pred_l.max()) * 1.03)
        ax.plot([0, lim], [0, lim], color="#9A3412", linestyle="--", linewidth=1.8, label="Ideal Fit (y = x)")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_title("Actual vs Predicted Resale Price", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
        ax.set_xlabel("Actual Price (₹ Lakhs)", color="#475569", fontweight="bold")
        ax.set_ylabel("Predicted Price (₹ Lakhs)", color="#475569", fontweight="bold")
        ax.legend(frameon=True, facecolor="#FFF7ED", edgecolor="#FED7AA")
        plt.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    # Row 2 of charts: Residuals + Top Feature Importances
    c3, c4 = st.columns(2, gap="large")
    with c3:
        st.markdown('<div class="surface-card">', unsafe_allow_html=True)
        residuals_l = (bundle["eval_y_test"] - bundle["eval_y_pred"]) / 1e5
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        fig.patch.set_facecolor("#FFFFFF")
        _style_ax(ax)
        ax.hist(residuals_l, bins=42, color="#FB923C", edgecolor="#FFFFFF", alpha=0.92)
        ax.axvline(0.0, color="#9A3412", linestyle="--", linewidth=1.8, label="Zero Error")
        ax.set_title("Residual Error Distribution", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
        ax.set_xlabel("Residual Error = Actual - Predicted (₹ Lakhs)", color="#475569", fontweight="bold")
        ax.set_ylabel("Vehicle Count", color="#475569", fontweight="bold")
        ax.legend(frameon=True, facecolor="#FFF7ED", edgecolor="#FED7AA")
        plt.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    with c4:
        st.markdown('<div class="surface-card">', unsafe_allow_html=True)
        top_fi = pd.DataFrame(bundle["feature_importances"][:10]).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        fig.patch.set_facecolor("#FFFFFF")
        _style_ax(ax)
        bars = ax.barh(top_fi["feature"], top_fi["importance"] * 100, color="#F97316", edgecolor="#FFFFFF", height=0.62)
        ax.set_title("Top 10 Influential Features", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
        ax.set_xlabel("Relative Importance (%)", color="#475569", fontweight="bold")
        for bar, val in zip(bars, top_fi["importance"] * 100):
            ax.text(val + 0.6, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5, fontweight="bold", color="#9A3412")
        ax.set_xlim(0, float(top_fi["importance"].max() * 100 * 1.18))
        plt.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    # Benchmark table
    with st.expander("View Full Regression Model Benchmark Table", expanded=False):
        display_comp = comp_df.copy()
        display_comp.columns = ["Regression Model", "Test R²", "5-Fold CV R²", "RMSE (₹)", "MAE (₹)"]
        st.dataframe(display_comp, width="stretch", hide_index=True)

    # Last button at bottom of Visualization page
    bcol1, bcol2 = st.columns([1, 2.5], gap="medium")
    with bcol1:
        if st.button("← Back to Price Prediction", type="secondary", width="stretch"):
            st.session_state["page"] = "prediction"
            st.rerun()
    with bcol2:
        if st.button(
            "Price Variation of Further 5 Years",
            type="primary",
            width="stretch",
        ):
            st.session_state["page"] = "forecast"
            st.rerun()


# ---------------------------------------------------------------------------
# PAGE 4: PRICE VARIATION OF FURTHER 5 YEARS (NUMERICAL + BAR GRAPH)
# ---------------------------------------------------------------------------
def render_forecast_page() -> None:
    inputs = st.session_state.get("prediction_inputs")
    if not inputs:
        st.session_state["page"] = "home"
        st.rerun()
        return

    render_stepper("forecast")
    forecast_df = predict_five_year_variation(
        bundle=bundle,
        car_model=inputs["car_model"],
        km_driven=float(inputs["km_driven"]),
        mileage=float(inputs["mileage"]),
        seats=int(inputs["seats"]),
        transmission=str(inputs["transmission"]),
        torque=float(inputs["torque"]),
        year=int(inputs["year"]),
    )

    cur_val = float(forecast_df.iloc[0]["Predicted Price (₹)"])
    yr5_val = float(forecast_df.iloc[-1]["Predicted Price (₹)"])
    total_drop = cur_val - yr5_val
    total_drop_pct = (total_drop / cur_val) * 100.0 if cur_val else 0.0

    st.markdown(
        f"""
        <div class="hero-card">
            <span class="hero-eyebrow">5-Year Depreciation Projection</span>
            <h1 class="hero-title">Price Variation for Further 5 Years</h1>
            <p class="hero-sub">
                Projected resale valuation for <strong>{inputs['car_model']} ({inputs['year']})</strong> assuming ~10,000 km driven annually.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3 = st.columns(3, gap="medium")
    for col, (lbl, val) in zip(
        (k1, k2, k3),
        [
            ("Current Estimated Value", format_inr(cur_val)),
            ("Projected Value in Year +5", format_inr(yr5_val)),
            ("5-Year Depreciation", f"{format_inr(total_drop)} ({total_drop_pct:.1f}%)"),
        ],
    ):
        with col:
            st.markdown(
                f'<div class="kpi-tile"><div class="kpi-label">{lbl}</div><div class="kpi-val" style="color:#EA580C;">{val}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # Bar Graph
    st.markdown('<div class="surface-card">', unsafe_allow_html=True)
    st.subheader("5-Year Resale Price Bar Graph")
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    fig.patch.set_facecolor("#FFFFFF")
    _style_ax(ax)

    labels = [f"{r['Horizon']}\n({r['Calendar Year']})" for _, r in forecast_df.iterrows()]
    prices_l = forecast_df["Predicted Price (₹)"] / 1e5
    palette = ["#EA580C", "#F97316", "#FB923C", "#FDBA74", "#FED7AA", "#FFEDD5"]

    bars = ax.bar(labels, prices_l, color=palette, edgecolor="#EA580C", linewidth=1.0, width=0.56)
    ax.set_ylim(0, float(prices_l.max() * 1.20))
    ax.set_ylabel("Predicted Resale Price (₹ Lakhs)", fontweight="bold", color="#334155")
    ax.set_title(
        f"Projected 5-Year Price Trajectory — {inputs['car_model']}",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("₹%.1fL"))

    for bar, raw_price in zip(bars, forecast_df["Predicted Price (₹)"]):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + float(prices_l.max()) * 0.025,
            format_inr(raw_price),
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#9A3412",
        )

    plt.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.markdown("</div>", unsafe_allow_html=True)

    # Numerical Breakdown Table
    st.markdown('<div class="surface-card">', unsafe_allow_html=True)
    st.subheader("Numerical 5-Year Price Breakdown")
    display_df = pd.DataFrame(
        {
            "Horizon": forecast_df["Horizon"],
            "Calendar Year": forecast_df["Calendar Year"],
            "Projected Odometer": forecast_df["Projected KM"].map(lambda v: f"{v:,} km"),
            "Predicted Resale Price": forecast_df["Predicted Price (₹)"].map(format_inr),
            "Yearly Drop": forecast_df["Annual Drop (₹)"].map(
                lambda v: "—" if v == 0 else format_inr(v)
            ),
            "Yearly Drop (%)": forecast_df["Annual Drop (%)"].map(
                lambda v: "—" if v == 0 else f"-{v:.1f}%"
            ),
            "Retained Value": forecast_df["Value Retained (%)"].map(lambda v: f"{v:.1f}%"),
        }
    )
    st.dataframe(display_df, width="stretch", hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    bcol1, bcol2 = st.columns(2, gap="medium")
    with bcol1:
        if st.button("← Back to Model Visualizations", type="secondary", width="stretch"):
            st.session_state["page"] = "visualizations"
            st.rerun()
    with bcol2:
        if st.button("Predict Another Car", type="primary", width="stretch"):
            st.session_state["page"] = "home"
            st.rerun()


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
page = st.session_state.get("page", "home")
if page == "home":
    render_home_page()
elif page == "prediction":
    render_prediction_page()
elif page == "visualizations":
    render_visualizations_page()
elif page == "forecast":
    render_forecast_page()
else:
    render_home_page()
