"""Modern SaaS UI theme, custom CSS, header bar, KPI cards, and reusable visual components."""

from __future__ import annotations

import streamlit as st


def inject_custom_css() -> None:
    """Apply clean indigo-purple light SaaS styling inspired by modern ML/analytics workspaces."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .stApp {
            background: radial-gradient(circle at 12% 0%, #EEF2FF 0%, #F8FAFC 42%, #F3F0FF 100%);
            color: #1E293B;
        }

        /* Hide default Streamlit chrome clutter */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        [data-testid="stToolbar"] {display: none !important;}
        [data-testid="stDecoration"] {display: none !important;}
        header[data-testid="stHeader"] {
            background: transparent;
            height: 0.25rem;
        }

        /* High-contrast dark text on light theme for all Streamlit labels & metrics */
        label, .stMarkdown p, [data-testid="stWidgetLabel"] p, [data-testid="stMetricLabel"] p {
            color: #1E293B !important;
            font-weight: 600 !important;
        }
        [data-testid="stMetricValue"] {
            color: #1E1B4B !important;
            font-weight: 800 !important;
        }
        [data-testid="stExpander"] {
            background: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 14px !important;
        }

        .block-container {
            padding-top: 1.1rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1380px !important;
        }

        /* Top Brand Navbar */
        .es-navbar {
            background: rgba(255, 255, 255, 0.92);
            backdrop-filter: blur(12px);
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 0.85rem 1.4rem;
            box-shadow: 0 4px 20px rgba(79, 70, 229, 0.06);
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.85rem;
        }
        .es-brand {
            display: flex;
            align-items: center;
            gap: 0.85rem;
        }
        .es-logo-box {
            width: 42px;
            height: 42px;
            border-radius: 12px;
            background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-size: 1.3rem;
            font-weight: 800;
            box-shadow: 0 4px 12px rgba(99, 102, 241, 0.35);
        }
        .es-brand-title {
            font-size: 1.18rem;
            font-weight: 800;
            color: #1E1B4B;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }
        .es-brand-sub {
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            color: #64748B;
            text-transform: uppercase;
        }
        .es-role-pill {
            background: linear-gradient(135deg, #EEF2FF 0%, #F5F3FF 100%);
            border: 1px solid #C7D2FE;
            color: #4338CA;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
        }

        /* Hero / Section Card */
        .es-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 4px 18px rgba(15, 23, 42, 0.04);
            margin-bottom: 1rem;
        }
        .es-hero-title {
            font-size: 1.55rem;
            font-weight: 800;
            color: #0F172A;
            margin-bottom: 0.25rem;
            letter-spacing: -0.02em;
        }
        .es-hero-sub {
            font-size: 0.92rem;
            color: #64748B;
            margin-bottom: 0;
        }

        /* KPI Metric Cards */
        .es-kpi {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1rem 1.1rem;
            box-shadow: 0 2px 12px rgba(79, 70, 229, 0.04);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .es-kpi:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(79, 70, 229, 0.09);
        }
        .es-kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            margin-bottom: 0.3rem;
        }
        .es-kpi-val {
            font-size: 1.6rem;
            font-weight: 800;
            color: #1E1B4B;
            line-height: 1.1;
        }
        .es-kpi-delta {
            font-size: 0.78rem;
            font-weight: 600;
            color: #10B981;
            margin-top: 0.3rem;
        }
        .es-kpi-delta.warn {
            color: #F59E0B;
        }

        /* Primary CTA buttons */
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #6366F1 0%, #7C3AED 100%) !important;
            border: none !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            border-radius: 10px !important;
            padding: 0.48rem 1rem !important;
            box-shadow: 0 4px 14px rgba(99, 102, 241, 0.28) !important;
        }
        .stButton > button[kind="secondary"] {
            background: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            color: #334155 !important;
            font-weight: 600 !important;
            border-radius: 10px !important;
        }
        .stButton > button[kind="secondary"]:hover {
            border-color: #6366F1 !important;
            color: #4F46E5 !important;
            background: #EEF2FF !important;
        }

        /* Clean Tabs & Inputs */
        .stSelectbox > div > div, .stTextInput > div > div > input, .stNumberInput > div > div > input {
            border-radius: 10px !important;
        }
        .es-badge-ok {
            display: inline-block;
            background: #ECFDF5;
            color: #047857;
            border: 1px solid #A7F3D0;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
        }
        .es-badge-warn {
            display: inline-block;
            background: #FFFBEB;
            color: #B45309;
            border: 1px solid #FDE68A;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
        }
        .es-badge-purple {
            display: inline-block;
            background: #EEF2FF;
            color: #4338CA;
            border: 1px solid #C7D2FE;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_navbar(active_role: str, scope_text: str, active_tab: str) -> None:
    """Render top SaaS brand bar matching StellarClassifier-style clean layout."""
    st.markdown(
        f"""
        <div class="es-navbar">
            <div class="es-brand">
                <div class="es-logo-box">✦</div>
                <div>
                    <div class="es-brand-title">EventSphere AI</div>
                    <div class="es-brand-sub">AI-Powered Event Lifecycle & ROI Intelligence</div>
                </div>
            </div>
            <div style="display:flex; align-items:center; gap:0.75rem; flex-wrap:wrap;">
                <span class="es-role-pill">👤 Role: {active_role}</span>
                <span class="es-badge-purple">📍 View: {active_tab}</span>
                <span style="font-size:0.78rem; color:#64748B;">{scope_text}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "", warn: bool = False) -> None:
    """Render a crisp KPI card."""
    delta_cls = "es-kpi-delta warn" if warn else "es-kpi-delta"
    delta_html = f'<div class="{delta_cls}">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="es-kpi">
            <div class="es-kpi-label">{label}</div>
            <div class="es-kpi-val">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str) -> None:
    """Render a clean section hero header card."""
    st.markdown(
        f"""
        <div class="es-card" style="padding: 1rem 1.3rem; margin-bottom: 0.9rem;">
            <div class="es-hero-title">{title}</div>
            <p class="es-hero-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

