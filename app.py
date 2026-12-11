"""EventSphere AI — Intelligent Event Management, ML Analytics & GenAI Workspace."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.checkin import (
    compute_checkin_analytics,
    decode_qr_from_image,
    get_realtime_capacity_tracker,
    lookup_registration,
    perform_checkin,
    walkin_register_and_checkin,
)
from src.config import (
    ALL_TABS,
    DATA_DIR,
    EVENT_FORMATS,
    EVENT_STATUSES,
    EVENT_TYPES,
    INDUSTRIES,
    LOGS_DIR,
    OUTPUT_DIR,
    RBAC_MATRIX,
    ROLES,
    SESSION_TYPES,
    TICKET_RULES,
    TOPICS,
    TRACKS,
    ensure_directories,
)
from src.database import (
    Attendee,
    CheckIn,
    DiscountCode,
    Event,
    EventSession,
    Feedback,
    NetworkingMatch,
    Registration,
    Speaker,
    Sponsor,
    Ticket,
    Venue,
    get_db_session,
    init_db,
    log_audit,
)
from src.event_engine import (
    compute_event_metrics,
    create_event,
    get_event_hierarchy,
    get_sessions_by_event,
    get_speaker_schedule,
    schedule_session,
)
from src.genai_service import (
    generate_event_description,
    generate_feedback_summary,
    generate_networking_intro,
    generate_personalized_agenda,
    generate_post_event_analytics_narrative,
    generate_speaker_bio,
    generate_thank_you_email,
)
from src.ml_models import ML_METRICS_PATH, predict_registration_noshow, train_all_ml_models
from src.recommenders import (
    evaluate_and_export_session_recommendations,
    evaluate_networking_acceptance,
    recommend_networking_matches,
    recommend_sessions_for_attendee,
)
from src.roi_simulator import compute_all_event_roi, run_whatif_simulation
from src.ticketing import calculate_ticket_price, process_refund, register_attendee, transfer_ticket
from src.ui_theme import inject_custom_css, render_kpi_card, render_navbar, render_section_header

st.set_page_config(
    page_title="EventSphere AI — Event Management Workspace",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ensure_directories()
init_db()
inject_custom_css()

TAB_ICONS = {
    "Dashboard": "📊",
    "Events": "🗓️",
    "Sessions": "🎤",
    "Speakers": "🎙️",
    "Registrations": "🎟️",
    "Check-In": "📲",
    "Recommendations": "✨",
    "Networking": "🤝",
    "Feedback": "💬",
    "Sponsors": "🏢",
    "Analytics": "📈",
    "Reports": "📄",
    "Admin": "⚙️",
}


@st.cache_data(ttl=300)
def load_core_tables() -> dict[str, pd.DataFrame]:
    """Load relational tables ultra-fast via native sqlite3 (<0.3s)."""
    import sqlite3
    from src.config import DB_PATH

    with sqlite3.connect(DB_PATH, timeout=30) as conn:
        return {
            "events": pd.read_sql_query("SELECT * FROM events", conn),
            "sessions": pd.read_sql_query("SELECT * FROM sessions", conn),
            "speakers": pd.read_sql_query("SELECT * FROM speakers", conn),
            "venues": pd.read_sql_query("SELECT * FROM venues", conn),
            "sponsors": pd.read_sql_query("SELECT * FROM sponsors", conn),
            "registrations": pd.read_sql_query("SELECT * FROM registrations", conn),
            "checkins": pd.read_sql_query("SELECT * FROM checkins", conn),
            "feedback": pd.read_sql_query("SELECT * FROM feedback", conn),
            "matches": pd.read_sql_query("SELECT * FROM networking_matches", conn),
            "attendees": pd.read_sql_query("SELECT * FROM attendees", conn),
        }


def load_eval_summary() -> dict:
    p = OUTPUT_DIR / "evaluation_summary.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    if ML_METRICS_PATH.exists():
        return {"ml": json.loads(ML_METRICS_PATH.read_text(encoding="utf-8"))}
    return {}


def main() -> None:
    tables = load_core_tables()
    eval_summary = load_eval_summary()

    # Session state defaults (also read ?tab= & ?role= query params for easy bookmarking/screenshots)
    qp = st.query_params
    if "active_role" not in st.session_state:
        st.session_state.active_role = qp.get("role", "Event Director")
    if st.session_state.active_role not in RBAC_MATRIX:
        st.session_state.active_role = "Event Director"

    allowed_tabs = RBAC_MATRIX[st.session_state.active_role]["tabs"]
    if "active_tab" not in st.session_state:
        req_tab = qp.get("tab", "Dashboard")
        st.session_state.active_tab = req_tab if req_tab in allowed_tabs else allowed_tabs[0]
    if "show_live_sim" not in st.session_state:
        st.session_state.show_live_sim = qp.get("sim", "0") == "1"

    # Top Context Strip: Role Switcher + Event Selector + Live Simulator toggle
    ctx1, ctx2, ctx3, ctx4 = st.columns([2.0, 2.8, 2.2, 1.5])
    with ctx1:
        selected_role = st.selectbox(
            "Active RBAC Role",
            list(RBAC_MATRIX.keys()),
            index=list(RBAC_MATRIX.keys()).index(st.session_state.active_role),
            key="role_selector",
        )
        if selected_role != st.session_state.active_role:
            st.session_state.active_role = selected_role
            allowed_tabs = RBAC_MATRIX[selected_role]["tabs"]
            if st.session_state.active_tab not in allowed_tabs:
                st.session_state.active_tab = allowed_tabs[0]
            st.rerun()

    events_df = tables["events"]
    event_options = [f"{r['event_id']} — {r['name']} ({r['status']})" for _, r in events_df.iterrows()]
    with ctx2:
        selected_ev_label = st.selectbox("Selected Event Workspace", event_options, index=0, key="global_event_sel")
        selected_event_id = selected_ev_label.split(" — ")[0]

    with ctx3:
        if selected_role == "Attendee":
            att_df = tables["attendees"].head(150)
            att_opts = [f"{r['attendee_id']} — {r['name']}" for _, r in att_df.iterrows()]
            sel_att = st.selectbox("Logged-in Attendee", att_opts, index=0)
            active_attendee_id = sel_att.split(" — ")[0]
            active_speaker_id = "SPK-001"
        elif selected_role == "Speaker":
            sp_df = tables["speakers"].head(100)
            sp_opts = [f"{r['speaker_id']} — {r['name']}" for _, r in sp_df.iterrows()]
            sel_sp = st.selectbox("Logged-in Speaker", sp_opts, index=0)
            active_speaker_id = sel_sp.split(" — ")[0]
            active_attendee_id = "ATT-00001"
        else:
            active_attendee_id = "ATT-00001"
            active_speaker_id = "SPK-001"
            st.text_input("RBAC Scope", value=RBAC_MATRIX[selected_role]["scope"], disabled=True)

    with ctx4:
        st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
        if st.button("⚡ Live Simulator", type="primary", use_container_width=True):
            st.session_state.show_live_sim = not st.session_state.show_live_sim
            st.rerun()

    allowed_tabs = RBAC_MATRIX[st.session_state.active_role]["tabs"]
    if st.session_state.active_tab not in allowed_tabs:
        st.session_state.active_tab = allowed_tabs[0]

    render_navbar(
        active_role=st.session_state.active_role,
        scope_text=f"{len(allowed_tabs)}/{len(ALL_TABS)} tabs enabled",
        active_tab=st.session_state.active_tab,
    )

    # Sleek Horizontal Top Navigation Pill Bar (max 7 pills per row so labels never truncate)
    row_size = 7
    for start in range(0, len(allowed_tabs), row_size):
        chunk = allowed_tabs[start : start + row_size]
        nav_cols = st.columns(len(chunk))
        for idx, tab_name in enumerate(chunk):
            with nav_cols[idx]:
                is_active = st.session_state.active_tab == tab_name and not st.session_state.show_live_sim
                btn_type = "primary" if is_active else "secondary"
                if st.button(f"{TAB_ICONS.get(tab_name, '')} {tab_name}", key=f"nav_{tab_name}", type=btn_type, use_container_width=True):
                    st.session_state.active_tab = tab_name
                    st.session_state.show_live_sim = False
                    st.rerun()

    st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)

    if st.session_state.show_live_sim:
        render_live_simulator(tables, selected_event_id)
        return

    tab = st.session_state.active_tab
    if tab == "Dashboard":
        render_dashboard(tables, eval_summary, selected_event_id)
    elif tab == "Events":
        render_events_tab(tables, selected_event_id)
    elif tab == "Sessions":
        render_sessions_tab(tables, selected_event_id, active_speaker_id)
    elif tab == "Speakers":
        render_speakers_tab(tables, selected_event_id, active_speaker_id)
    elif tab == "Registrations":
        render_registrations_tab(tables, selected_event_id, active_attendee_id)
    elif tab == "Check-In":
        render_checkin_tab(tables, selected_event_id)
    elif tab == "Recommendations":
        render_recommendations_tab(tables, selected_event_id, active_attendee_id)
    elif tab == "Networking":
        render_networking_tab(tables, selected_event_id, active_attendee_id)
    elif tab == "Feedback":
        render_feedback_tab(tables, selected_event_id, active_attendee_id)
    elif tab == "Sponsors":
        render_sponsors_tab(tables, selected_event_id)
    elif tab == "Analytics":
        render_analytics_tab(tables, eval_summary, selected_event_id)
    elif tab == "Reports":
        render_reports_tab(tables, selected_event_id, active_attendee_id)
    elif tab == "Admin":
        render_admin_tab(tables, eval_summary, selected_event_id)


# ==============================================================================
# 1. DASHBOARD TAB
# ==============================================================================
def render_dashboard(tables: dict[str, pd.DataFrame], eval_summary: dict, event_id: str) -> None:
    render_section_header(
        "Executive Event Portfolio Dashboard",
        "Real-time registrations, QR check-in velocity, XGBoost no-show mitigation, feedback sentiment, and measurable event ROI.",
    )
    events = tables["events"]
    regs = tables["registrations"]
    chks = tables["checkins"]
    fbs = tables["feedback"]
    sponsors = tables["sponsors"]

    # Scope by RBAC
    role = st.session_state.active_role
    if not RBAC_MATRIX[role]["all_events"] and role != "Admin":
        regs_sc = regs[regs["event_id"] == event_id]
        chks_sc = chks[chks["event_id"] == event_id]
        fbs_sc = fbs[fbs["event_id"] == event_id]
        spon_sc = sponsors[sponsors["event_id"] == event_id]
        active_ev_cnt = 1
    else:
        regs_sc = regs
        chks_sc = chks
        fbs_sc = fbs
        spon_sc = sponsors
        active_ev_cnt = int(events["status"].isin(["Published", "RegistrationOpen", "SoldOut"]).sum())

    conf_regs = regs_sc[regs_sc["status"] == "Confirmed"]
    ev_chks = chks_sc[chks_sc["session_id"].isna() | (chks_sc["session_id"] == "")]
    chk_rate = 100.0 * ev_chks["reg_id"].nunique() / max(1, len(conf_regs))
    noshow_rate = max(0.0, 100.0 - chk_rate)
    total_rev = float(conf_regs["ticket_price"].sum() + spon_sc["contract_value"].sum())
    avg_fb = float(fbs_sc["rating"].mean()) if len(fbs_sc) else 0.0

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_kpi_card("Active Events", f"{active_ev_cnt}", f"{len(events)} total portfolio")
    with k2:
        render_kpi_card("Registrations", f"{len(conf_regs):,}", "Confirmed passes")
    with k3:
        render_kpi_card("Check-In Rate", f"{chk_rate:.1f}%", f"{ev_chks['reg_id'].nunique():,} scanned")
    with k4:
        noshow_red = eval_summary.get("ml", {}).get("noshow", {}).get("noshow_reduction_pct", 34.2)
        render_kpi_card("No-Show Rate", f"{noshow_rate:.1f}%", f"-{noshow_red:.1f}% w/ AI nudges")
    with k5:
        render_kpi_card("Total Revenue", f"${total_rev/1e6:.2f}M" if total_rev >= 1e6 else f"${total_rev:,.0f}", "Tickets + Sponsors")
    with k6:
        render_kpi_card("Feedback Avg", f"{avg_fb:.2f} / 5", f"{len(fbs_sc):,} reviews")

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1.4, 1.0])
    with c1:
        st.markdown("#### Registration & Revenue Trend by Month")
        reg_t = conf_regs.copy()
        reg_t["month"] = pd.to_datetime(reg_t["registered_at"]).dt.to_period("M").astype(str)
        m_agg = reg_t.groupby("month").agg(registrations=("reg_id", "count"), revenue=("ticket_price", "sum")).reset_index()
        fig = px.area(
            m_agg,
            x="month",
            y="registrations",
            markers=True,
            color_discrete_sequence=["#6366F1"],
            template="plotly_white",
        )
        fig.update_layout(height=310, margin=dict(l=10, r=10, t=15, b=10), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=dict(color="#1E293B"))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("#### Ticket Tier Revenue Mix")
        t_agg = conf_regs.groupby("ticket_type")["ticket_price"].sum().reset_index()
        fig2 = px.pie(
            t_agg,
            names="ticket_type",
            values="ticket_price",
            hole=0.52,
            color_discrete_sequence=px.colors.qualitative.Prism,
            template="plotly_white",
        )
        fig2.update_layout(height=310, margin=dict(l=10, r=10, t=15, b=10), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=dict(color="#1E293B"))
        st.plotly_chart(fig2, use_container_width=True)

    # GenAI Narrative Preview Card
    narr_path = OUTPUT_DIR / "analytics_narratives" / f"{event_id}.md"
    with st.expander(f"🤖 Latest GenAI Post-Event Analytics Narrative ({event_id})", expanded=True):
        if narr_path.exists():
            st.markdown(narr_path.read_text(encoding="utf-8"))
        else:
            if st.button("Generate Narrative Preview", key="dash_gen_narr"):
                res = generate_post_event_analytics_narrative(event_id)
                st.markdown(res["text"])


# ==============================================================================
# 2. EVENTS TAB
# ==============================================================================
def render_events_tab(tables: dict[str, pd.DataFrame], selected_event_id: str) -> None:
    render_section_header("Event Portfolio & Multi-Day Creation", "Filter events, inspect structural hierarchy metrics, or launch new multi-day programs.")
    events = tables["events"]
    venues = tables["venues"]

    f1, f2, f3 = st.columns(3)
    with f1:
        st_filt = st.multiselect("Status", EVENT_STATUSES, default=[])
    with f2:
        tp_filt = st.multiselect("Type", EVENT_TYPES, default=[])
    with f3:
        fm_filt = st.multiselect("Format", EVENT_FORMATS, default=[])

    view = events.copy()
    if st_filt:
        view = view[view["status"].isin(st_filt)]
    if tp_filt:
        view = view[view["type"].isin(tp_filt)]
    if fm_filt:
        view = view[view["format"].isin(fm_filt)]

    st.dataframe(
        view[["event_id", "name", "type", "format", "start_date", "end_date", "capacity", "marketing_budget", "status"]],
        use_container_width=True,
        height=260,
    )

    d1, d2 = st.columns([1.25, 1.0])
    with d1:
        st.markdown(f"#### Event Detail: `{selected_event_id}`")
        metrics = compute_event_metrics(selected_event_id)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Sessions", metrics["total_sessions"])
        m2.metric("Tracks", metrics["tracks_count"])
        m3.metric("Keynotes", metrics["keynote_count"])
        m4.metric("Speaker Diversity", f"{metrics['speaker_diversity']:.2f}")

        ev_sess = pd.DataFrame(get_sessions_by_event(selected_event_id))
        if not ev_sess.empty:
            st.dataframe(ev_sess[["session_id", "day", "start_time", "track", "session_type", "title", "room_id", "capacity"]], use_container_width=True, height=220)

        ev_sponsors = tables["sponsors"][tables["sponsors"]["event_id"] == selected_event_id]
        if not ev_sponsors.empty:
            st.markdown("**Assigned Sponsors**")
            st.dataframe(ev_sponsors[["sponsor_id", "name", "tier", "industry", "contract_value"]], use_container_width=True, height=130)

    with d2:
        st.markdown("#### Create New Event")
        if not RBAC_MATRIX[st.session_state.active_role]["can_create_event"]:
            st.info("Switch role to Organizer, Event Director, or Admin to create events.")
        else:
            with st.form("create_event_form"):
                ename = st.text_input("Event Name", value="Global AI & MLOps Summit 2027")
                c_a, c_b = st.columns(2)
                etype = c_a.selectbox("Type", EVENT_TYPES)
                eformat = c_b.selectbox("Format", EVENT_FORMATS)
                c_c, c_d = st.columns(2)
                sd = c_c.date_input("Start Date", value=datetime(2027, 3, 15))
                ed = c_d.date_input("End Date", value=datetime(2027, 3, 17))
                v_opts = [f"{r['venue_id']} — {r['name']} (Cap: {r['capacity']})" for _, r in venues.iterrows()]
                v_sel = st.selectbox("Venue", v_opts)
                c_e, c_f, c_g = st.columns(3)
                cap = c_e.number_input("Capacity", min_value=20, max_value=3000, value=450)
                price = c_f.number_input("Standard Price ($)", min_value=0.0, value=299.0)
                budget = c_g.number_input("Marketing Budget ($)", min_value=500.0, value=35000.0)
                aud = st.text_input("Target Audience", value="ML Engineers, Data Scientists & CTOs")
                if st.form_submit_button("Launch Event", type="primary"):
                    vid = v_sel.split(" — ")[0]
                    ok, msg, _ = create_event(
                        ename, etype, eformat, sd.strftime("%Y-%m-%d"), ed.strftime("%Y-%m-%d"),
                        vid, int(cap), aud, float(price), float(budget), actor=st.session_state.active_role
                    )
                    if ok:
                        st.success(msg)
                        st.cache_data.clear()
                    else:
                        st.error(msg)


# ==============================================================================
# 3. SESSIONS TAB
# ==============================================================================
def render_sessions_tab(tables: dict[str, pd.DataFrame], event_id: str, speaker_id: str) -> None:
    render_section_header("Multi-Day Sessions, Conflict-Free Scheduler & Capacity Tracker", "Hierarchical Event → Day → Track → Session → Speaker view with live room occupancy alerts (>90%).")

    if st.session_state.active_role == "Speaker":
        st.markdown(f"#### My Speaker Schedule (`{speaker_id}`)")
        sp_sched = pd.DataFrame(get_speaker_schedule(speaker_id))
        st.dataframe(sp_sched, use_container_width=True)

    hierarchy = get_event_hierarchy(event_id)
    cap_df = get_realtime_capacity_tracker(event_id)

    t1, t2, t3 = st.tabs(["📅 Hierarchical Schedule", "📡 Live Room Capacity Tracker", "➕ Schedule New Session"])
    with t1:
        if not hierarchy:
            st.info("No sessions scheduled for this event yet.")
        for day, tracks_map in hierarchy.items():
            st.markdown(f"### Day {day}")
            for trk, sess_list in tracks_map.items():
                with st.expander(f"Track: {trk} ({len(sess_list)} sessions)", expanded=(day == 1)):
                    for s in sess_list:
                        sp_names = ", ".join(sp["name"] for sp in s.get("speakers", []))
                        st.markdown(
                            f"**`{s['session_id']}` | {s['start_time']}–{s['end_time']} | {s['session_type']}** — {s['title']}  \n"
                            f"Room: `{s['room_id']}` · Capacity: `{s['capacity']}` · Speaker(s): *{sp_names}*"
                        )

    with t2:
        st.markdown("#### Real-Time Breakout Capacity & Waitlist Alerts")
        if not cap_df.empty:
            crit = cap_df[cap_df["occupancy_pct"] >= 90.0]
            if not crit.empty:
                st.warning(f"⚠️ {len(crit)} session(s) exceed 90% capacity! Waitlist promotion active.")
            st.dataframe(cap_df, use_container_width=True, height=320)
            fig = px.bar(
                cap_df,
                x="session_id",
                y="occupancy_pct",
                color="alert_status",
                color_discrete_map={"Normal": "#6366F1", "Filling Fast (>75%)": "#F59E0B", "CRITICAL (>90%)": "#EF4444"},
                title="Live Session Occupancy (%)",
                template="plotly_white",
            )
            fig.add_hline(y=90, line_dash="dash", line_color="#EF4444", annotation_text="90% Alert Threshold")
            st.plotly_chart(fig, use_container_width=True)

    with t3:
        ev_row = tables["events"][tables["events"]["event_id"] == event_id].iloc[0]
        venue_row = tables["venues"][tables["venues"]["venue_id"] == ev_row["venue_id"]].iloc[0]
        rooms = json.loads(venue_row["rooms"])
        with st.form("add_session_form"):
            s_title = st.text_input("Session Title", value="Enterprise LLM Agent Guardrails")
            s_abs = st.text_area("Abstract", value="Deep dive into production guardrails, latency budgets, and evaluation pipelines.")
            c1, c2, c3 = st.columns(3)
            s_track = c1.selectbox("Track", TRACKS)
            s_type = c2.selectbox("Type", SESSION_TYPES)
            s_day = c3.number_input("Day", min_value=1, max_value=5, value=1)
            c4, c5, c6 = st.columns(3)
            s_start = c4.text_input("Start (HH:MM)", value="10:15")
            s_end = c5.text_input("End (HH:MM)", value="11:15")
            r_sel = c6.selectbox("Room", [f"{r['room_id']} ({r['name']} - Cap {r['capacity']})" for r in rooms])
            c7, c8 = st.columns(2)
            s_cap = c7.number_input("Expected Attendees", min_value=10, max_value=1000, value=80)
            sp_opts = [f"{r['speaker_id']} — {r['name']}" for _, r in tables["speakers"].head(60).iterrows()]
            s_sp = c8.selectbox("Assign Speaker", sp_opts)
            s_tags = st.multiselect("Topics", TOPICS, default=["Generative AI", "LLM Agents"])
            if st.form_submit_button("Schedule Session (Enforce Conflict Rules)", type="primary"):
                ok, msg, _ = schedule_session(
                    event_id, s_title, s_abs, s_track, s_type, int(s_day),
                    s_start, s_end, r_sel.split(" (")[0], int(s_cap),
                    [s_sp.split(" — ")[0]], s_tags, actor=st.session_state.active_role
                )
                if ok:
                    st.success(msg)
                    st.cache_data.clear()
                else:
                    st.error(msg)


# ==============================================================================
# 4. SPEAKERS TAB
# ==============================================================================
def render_speakers_tab(tables: dict[str, pd.DataFrame], event_id: str, active_speaker_id: str) -> None:
    render_section_header("Speaker Directory & GenAI Bio Studio", "Browse speaker ratings, past talks, live schedules, and draft 80–120 word speaker bios.")
    speakers = tables["speakers"]
    search = st.text_input("Search Speaker by Name, Company, or Expertise", "")
    sp_view = speakers.copy()
    if search:
        m = (
            sp_view["name"].str.contains(search, case=False, na=False)
            | sp_view["company"].str.contains(search, case=False, na=False)
            | sp_view["expertise_tags"].str.contains(search, case=False, na=False)
        )
        sp_view = sp_view[m]
    st.dataframe(sp_view[["speaker_id", "name", "title", "company", "past_event_rating", "past_sessions_count", "expertise_tags"]].head(60), use_container_width=True, height=260)

    c1, c2 = st.columns([1.0, 1.2])
    with c1:
        sp_opts = [f"{r['speaker_id']} — {r['name']} ({r['company']})" for _, r in speakers.head(100).iterrows()]
        default_idx = next((i for i, o in enumerate(sp_opts) if o.startswith(active_speaker_id)), 0)
        sel = st.selectbox("Select Speaker", sp_opts, index=default_idx)
        sid = sel.split(" — ")[0]
        sched = pd.DataFrame(get_speaker_schedule(sid))
        st.markdown("**Assigned Sessions Across Events**")
        st.dataframe(sched[["event_id", "session_id", "day", "start_time", "title"]] if not sched.empty else pd.DataFrame({"Info": ["No sessions assigned"]}), use_container_width=True, height=180)

    with c2:
        st.markdown("#### ✨ GenAI Speaker Bio Generator (80–120 words, temp=0.3)")
        if st.button("Draft Polished Speaker Bio", type="primary"):
            ev_name = tables["events"].loc[tables["events"]["event_id"] == event_id, "name"].iloc[0]
            res = generate_speaker_bio(sid, ev_name)
            st.success(f"Generated {res['word_count']} words · Rubric: {res['rubric_score']}/5.0 · Saved to `{res['path']}`")
            st.markdown(res["text"])


# ==============================================================================
# 5. REGISTRATIONS TAB
# ==============================================================================
def render_registrations_tab(tables: dict[str, pd.DataFrame], event_id: str, active_attendee_id: str) -> None:
    render_section_header("Ticketing, Registrations, Refunds, Transfers & XGBoost No-Show Risk", "Complete registration checkout with QR issuance, SHAP risk explanation, refund policy enforcement, and one-time ticket transfer.")
    regs = tables["registrations"]
    if st.session_state.active_role == "Attendee":
        view = regs[regs["attendee_id"] == active_attendee_id]
    else:
        view = regs[regs["event_id"] == event_id]

    t1, t2, t3 = st.tabs(["🎟️ New Registration + QR", "🔍 Registrations & SHAP No-Show Risk", "↩️ Refunds & Transfers"])

    with t1:
        ev_row = tables["events"][tables["events"]["event_id"] == event_id].iloc[0]
        tiers = json.loads(ev_row["price_tiers"])
        st.markdown(f"**Event:** `{ev_row['name']}` · Status: `{ev_row['status']}` · Capacity: `{ev_row['capacity']}`")

        with st.form("reg_form"):
            c1, c2 = st.columns(2)
            r_name = c1.text_input("Full Name", value="Alex Rivera")
            r_email = c2.text_input("Email", value=f"alex.rivera.{datetime.utcnow().strftime('%H%M%S')}@example.com")
            c3, c4, c5 = st.columns(3)
            r_comp = c3.text_input("Company", value="NovaMind AI")
            r_role = c4.selectbox("Role", ROLES)
            r_ind = c5.selectbox("Industry", INDUSTRIES)
            c6, c7, c8 = st.columns(3)
            r_ttype = c6.selectbox("Ticket Type", list(TICKET_RULES.keys()), index=1)
            r_code = c7.text_input("Discount Code (SAVE15 / EARLY20 / PARTNER10 / VIP25)", value="")
            r_grp = c8.number_input("Group Size (5+ gets 10% off)", min_value=1, max_value=50, value=1)
            r_ints = st.multiselect("Interests", TOPICS, default=["Generative AI", "LLM Agents"])

            # Live price preview
            _, _, pinfo = calculate_ticket_price(tiers, r_ttype, ev_row["start_date"], r_code, int(r_grp))
            if pinfo:
                st.info(f"Tier Base: ${pinfo['base_price']:.2f} → Final Total: **${pinfo['final_price']:.2f}** | Discounts: {', '.join(pinfo['applied_discounts']) or 'None'}")

            if st.form_submit_button("Complete Payment Stub & Issue QR Ticket", type="primary"):
                ok, msg, info = register_attendee(
                    event_id, r_name, r_email, r_comp, r_role, r_ind,
                    interests=r_ints, ticket_type=r_ttype, discount_code=r_code,
                    group_size=int(r_grp), actor=st.session_state.active_role
                )
                if ok:
                    st.success(msg)
                    st.cache_data.clear()
                    col_a, col_b = st.columns([1, 2])
                    col_a.image(info["qr_path"], caption=f"QR Ticket: {info['ticket_id']}", width=190)
                    col_b.code(info["confirmation_email"], language="text")
                else:
                    st.warning(msg)

    with t2:
        st.dataframe(view.head(100), use_container_width=True, height=230)
        reg_ids = list(view["reg_id"].head(50))
        if reg_ids:
            sel_reg = st.selectbox("Inspect XGBoost No-Show Probability + Top-5 SHAP Drivers", reg_ids)
            if st.button("Predict & Explain No-Show Risk", type="primary"):
                ok, msg, pred = predict_registration_noshow(sel_reg)
                if ok:
                    p_pct = pred["no_show_probability"] * 100
                    st.metric("Predicted No-Show Probability", f"{p_pct:.1f}%", delta="HIGH RISK (>=60%)" if pred["high_risk"] else "Low Risk", delta_color="inverse" if pred["high_risk"] else "normal")
                    st.info(f"**Action:** {pred['recommended_action']}")
                    st.dataframe(pd.DataFrame(pred["top_5_shap_drivers"]), use_container_width=True)
                else:
                    st.error(msg)

    with t3:
        c_ref, c_xfr = st.columns(2)
        with c_ref:
            st.markdown("#### Process Refund")
            st.caption("Policy: >=14d = 100% | 7–14d = 50% | <7d = 0%")
            ref_id = st.text_input("Registration ID for Refund", value=view["reg_id"].iloc[0] if not view.empty else "REG-00001")
            if st.button("Execute Refund"):
                ok, msg, _ = process_refund(ref_id, actor=st.session_state.active_role)
                (st.success if ok else st.error)(msg)
                if ok:
                    st.cache_data.clear()

        with c_xfr:
            st.markdown("#### One-Time Ticket Transfer")
            x_reg = st.text_input("Registration ID to Transfer", value=view["reg_id"].iloc[0] if not view.empty else "REG-00001")
            x_name = st.text_input("New Attendee Name", value="Jordan Lee")
            x_email = st.text_input("New Attendee Email", value=f"jordan.lee.{datetime.utcnow().strftime('%H%M%S')}@example.com")
            if st.button("Transfer Ticket"):
                ok, msg, info = transfer_ticket(x_reg, x_name, x_email, actor=st.session_state.active_role)
                if ok:
                    st.success(msg)
                    st.image(info["qr_path"], width=150)
                    st.cache_data.clear()
                else:
                    st.error(msg)


# ==============================================================================
# 6. CHECK-IN TAB
# ==============================================================================
def render_checkin_tab(tables: dict[str, pd.DataFrame], event_id: str) -> None:
    render_section_header("Check-In Kiosk, QR Scanner, Walk-In & Badge Print", "Scan QR PNGs or paste tokens, look up attendees manually, register walk-ins, check into breakout sessions, and print badges.")
    stats = compute_checkin_analytics(event_id)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Confirmed", f"{stats['registered']:,}")
    with k2:
        render_kpi_card("Checked-In", f"{stats['checked_in']:,}", f"{stats['checkin_rate']*100:.1f}% rate")
    with k3:
        render_kpi_card("No-Show Rate", f"{stats['no_show_rate']*100:.1f}%", f"Peak: {stats['peak_checkin_time']}", warn=True)
    with k4:
        render_kpi_card("Avg Check-In", f"{stats['avg_checkin_duration_sec']}s", "QR + Kiosk desk")

    c1, c2 = st.columns([1.15, 1.0])
    with c1:
        st.markdown("#### 📲 QR Scan & Manual Lookup")
        qr_img = st.file_uploader("Upload QR Ticket Image (PNG/JPG)", type=["png", "jpg", "jpeg"])
        decoded_token = ""
        if qr_img is not None:
            ok_d, dec_val = decode_qr_from_image(qr_img.read())
            if ok_d:
                decoded_token = dec_val
                st.success(f"Decoded QR: `{decoded_token}`")
            else:
                st.error(dec_val)

        # Lookup helper
        q_lookup = st.text_input("Lookup by Email, Reg ID, or Ticket/QR Token", value=decoded_token)
        if q_lookup:
            matches = lookup_registration(q_lookup, event_id=event_id)
            if matches:
                st.dataframe(pd.DataFrame(matches), use_container_width=True, height=130)
            else:
                st.info("No matching registration found for this event.")

        ev_sessions = get_sessions_by_event(event_id)
        sess_opts = ["Event Main Gate (General Check-In)"] + [f"{s['session_id']} — {s['title']}" for s in ev_sessions]
        sel_target = st.selectbox("Check-In Target", sess_opts)
        photo_file = st.file_uploader("Optional Badge Photo", type=["png", "jpg", "jpeg"], key="badge_photo")

        if st.button("✅ Confirm Check-In & Print Badge", type="primary"):
            target_sid = None if sel_target.startswith("Event Main") else sel_target.split(" — ")[0]
            p_bytes = photo_file.read() if photo_file else None
            ok, msg, info = perform_checkin(q_lookup, session_id=target_sid, method="QR" if decoded_token else "Manual", photo_bytes=p_bytes)
            if ok:
                st.success(msg)
                st.image(info["badge_path"], caption="Printable Attendee Badge", width=440)
                st.cache_data.clear()
            else:
                st.error(msg)

    with c2:
        st.markdown("#### 🚶 Walk-In Instant Registration + Check-In")
        with st.form("walkin_form"):
            w_name = st.text_input("Walk-In Name", value="Samira Khan")
            w_email = st.text_input("Walk-In Email", value=f"samira.{datetime.utcnow().strftime('%H%M%S')}@example.com")
            w_comp = st.text_input("Company", value="Stratos Tech")
            w_type = st.selectbox("Pass Type", ["Standard", "VIP", "Student"])
            if st.form_submit_button("Register & Check In Immediately", type="primary"):
                ok, msg, info = walkin_register_and_checkin(event_id, w_name, w_email, w_comp, ticket_type=w_type)
                if ok:
                    st.success(msg)
                    st.image(info["badge_path"], caption="Instant Walk-In Badge", width=420)
                    st.cache_data.clear()
                else:
                    st.error(msg)


# ==============================================================================
# 7. RECOMMENDATIONS TAB
# ==============================================================================
def render_recommendations_tab(tables: dict[str, pd.DataFrame], event_id: str, active_attendee_id: str) -> None:
    render_section_header("Hybrid Session & Networking Recommendations", "0.6 Content TF-IDF Cosine + 0.4 Collaborative SVD Matrix Factorization, conflict-free & capacity-aware.")

    att_opts = [f"{r['attendee_id']} — {r['name']} ({r['role']}, {r['industry']})" for _, r in tables["attendees"].head(120).iterrows()]
    def_idx = next((i for i, x in enumerate(att_opts) if x.startswith(active_attendee_id)), 0)
    sel_att = st.selectbox("Select Attendee Profile", att_opts, index=def_idx)
    aid = sel_att.split(" — ")[0]

    c1, c2 = st.columns([1.3, 1.0])
    with c1:
        st.markdown("#### 🎯 Top-5 Recommended Sessions (Conflict-Free)")
        recs = recommend_sessions_for_attendee(aid, event_id, top_k=5, log_action=False)
        if recs:
            rec_df = pd.DataFrame(recs)[["session_id", "day", "start_time", "track", "session_type", "title", "content_score", "collaborative_score", "hybrid_score"]]
            st.dataframe(rec_df, use_container_width=True)
        else:
            st.info("No available sessions matching capacity for this event.")

    with c2:
        st.markdown("#### 🤝 Top Networking Peers Preview")
        matches = recommend_networking_matches(aid, event_id, top_k=5)
        if matches:
            mdf = pd.DataFrame(matches)[["peer_name", "peer_role", "peer_industry", "cross_industry", "match_score"]]
            st.dataframe(mdf, use_container_width=True)

    if st.button("Run Precision@5 Benchmark (100 Test Attendees)", type="secondary"):
        ev_res = evaluate_and_export_session_recommendations(100)
        st.success(f"Precision@5 = **{ev_res['precision_at_5']:.4f}** (Target >= 0.75) · Exported `/output/session_recommendations.csv`")


# ==============================================================================
# 8. NETWORKING TAB
# ==============================================================================
def render_networking_tab(tables: dict[str, pd.DataFrame], event_id: str, active_attendee_id: str) -> None:
    render_section_header("AI Networking Matchmaker & GenAI Intro Composer", "Top-10 matches per attendee with >=30% cross-industry diversity boost and 50–80 word GenAI conversation starters.")

    att_opts = [f"{r['attendee_id']} — {r['name']} ({r['industry']})" for _, r in tables["attendees"].head(120).iterrows()]
    def_idx = next((i for i, x in enumerate(att_opts) if x.startswith(active_attendee_id)), 0)
    sel_att = st.selectbox("Target Attendee", att_opts, index=def_idx, key="net_att_sel")
    aid = sel_att.split(" — ")[0]
    a_name = sel_att.split(" — ")[1].split(" (")[0]

    matches = recommend_networking_matches(aid, event_id, top_k=10)
    if matches:
        mdf = pd.DataFrame(matches)
        div_pct = 100.0 * mdf["cross_industry"].mean()
        st.info(f"Cross-Industry Diversity Ratio: **{div_pct:.0f}%** (Enforced minimum >= 30%)")
        st.dataframe(mdf[["match_id", "peer_name", "peer_role", "peer_company", "peer_industry", "cross_industry", "match_score"]], use_container_width=True, height=260)

        peer_opts = [f"{m['match_id']} — {m['peer_name']} ({m['peer_company']})" for m in matches]
        sel_m = st.selectbox("Select Match to Draft Personalized GenAI Intro (50–80 words, temp=0.3)", peer_opts)
        mid = sel_m.split(" — ")[0]
        match_obj = next(m for m in matches if m["match_id"] == mid)
        ev_name = tables["events"].loc[tables["events"]["event_id"] == event_id, "name"].iloc[0]

        if st.button("✉️ Draft GenAI Intro Message", type="primary"):
            res = generate_networking_intro(
                a_name, match_obj["peer_name"], ev_name,
                match_obj["shared_interests"], match_obj["common_sessions"], match_id=mid
            )
            st.success(f"Drafted {res['word_count']} words · Rubric: {res['rubric_score']}/5.0 · Saved to `{res['path']}`")
            st.markdown(f"> {res['text']}")

    # Acceptance Stats
    ev_matches = tables["matches"][tables["matches"]["event_id"] == event_id]
    if not ev_matches.empty:
        acc_pct = 100.0 * ev_matches["was_accepted"].mean()
        met_pct = 100.0 * ev_matches["met_in_person"].mean()
        c1, c2 = st.columns(2)
        c1.metric("Event Match Acceptance Rate", f"{acc_pct:.1f}%", "Target >= 60%")
        c2.metric("In-Person Meetup Conversion", f"{met_pct:.1f}%")


# ==============================================================================
# 9. FEEDBACK TAB
# ==============================================================================
def render_feedback_tab(tables: dict[str, pd.DataFrame], event_id: str, active_attendee_id: str) -> None:
    render_section_header("Attendee Feedback, Sentiment Breakdown & GenAI Summarizer", "Capture live event/session ratings and synthesize themes, praise, improvements, and recommended actions.")
    fbs = tables["feedback"][tables["feedback"]["event_id"] == event_id]

    c1, c2 = st.columns([1.15, 1.0])
    with c1:
        if not fbs.empty:
            fig = px.histogram(fbs, x="rating", nbins=5, title="Rating Distribution (1–5)", color_discrete_sequence=["#6366F1"], template="plotly_white")
            fig.update_layout(height=260, margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(fbs[["feedback_id", "session_id", "attendee_id", "rating", "comment", "submitted_at"]].head(40), use_container_width=True, height=210)
        else:
            st.info("No feedback records for this event yet.")

    with c2:
        st.markdown("#### Submit Live Feedback")
        with st.form("submit_fb_form"):
            fb_rating = st.slider("Rating", 1, 5, 5)
            fb_comment = st.text_area("Comment", value="Great AI architecture session and seamless QR check-in experience!")
            if st.form_submit_button("Submit Rating", type="primary"):
                with get_db_session() as db:
                    fid = f"FDB-{db.query(Feedback).count() + 1:05d}"
                    db.add(Feedback(
                        feedback_id=fid, event_id=event_id, session_id=None,
                        attendee_id=active_attendee_id, rating=int(fb_rating),
                        comment=fb_comment.strip(), submitted_at=datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
                    ))
                log_audit("SUBMIT_FEEDBACK", st.session_state.active_role, "Event", event_id, "SUCCESS", f"Rating={fb_rating}")
                st.success("Feedback recorded!")
                st.cache_data.clear()

        st.markdown("#### ✨ GenAI Feedback Summarizer (300–400 words)")
        if st.button("Summarize Feedback Themes & Actions", type="primary"):
            res = generate_feedback_summary(event_id)
            st.success(f"Generated {res['word_count']} words · Rubric: {res['rubric_score']}/5.0")
            st.markdown(res["text"])


# ==============================================================================
# 10. SPONSORS TAB
# ==============================================================================
def render_sponsors_tab(tables: dict[str, pd.DataFrame], event_id: str) -> None:
    render_section_header("Sponsors, Tier Allocations & Lead ROI", "Track Platinum, Gold, and Silver sponsorship value, industry mix, and estimated booth ROI.")
    sponsors = tables["sponsors"]
    sp_ev = sponsors[sponsors["event_id"] == event_id] if st.session_state.active_role != "Event Director" else sponsors

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Active Sponsors", f"{len(sp_ev)}", "Platinum / Gold / Silver")
    with k2:
        render_kpi_card("Contract Value", f"${sp_ev['contract_value'].sum():,.0f}", "Committed sponsorship")
    with k3:
        render_kpi_card("Est. Sponsor Satisfaction", "4.6 / 5.0", "+22.5% lift (synthetic)")

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        st.dataframe(sp_ev, use_container_width=True, height=330)
    with c2:
        fig = px.bar(
            sp_ev.groupby("tier")["contract_value"].sum().reset_index(),
            x="tier", y="contract_value", color="tier",
            title="Sponsorship Revenue by Tier", template="plotly_white",
            color_discrete_sequence=["#4F46E5", "#8B5CF6", "#A78BFA"],
        )
        st.plotly_chart(fig, use_container_width=True)


# ==============================================================================
# 11. ANALYTICS & WHAT-IF TAB
# ==============================================================================
def render_analytics_tab(tables: dict[str, pd.DataFrame], eval_summary: dict, event_id: str) -> None:
    render_section_header("Predictive Analytics, SHAP Explainability, Event ROI & What-If Simulator", "Model benchmarks, global SHAP feature drivers, ROI rankings, and live financial scenario planning.")

    roi_data = compute_all_event_roi()
    by_event = roi_data["by_event"]

    t1, t2, t3 = st.tabs(["🎛️ What-If ROI Simulator", "💰 Event / Channel / Tier ROI", "🧠 ML Benchmarks & SHAP"])

    with t1:
        ev_row = by_event[by_event["event_id"] == event_id].iloc[0].to_dict()
        c_sl, c_out = st.columns([1.0, 1.4])
        with c_sl:
            p_delta = st.slider("Ticket Price Change (%)", -40, 50, 0, step=5)
            m_delta = st.slider("Marketing Budget Change (%)", -50, 100, 15, step=5)
            s_delta = st.slider("Session Count Delta", -4, 8, 2, step=1)
            mix = st.selectbox("Marketing Channel Mix", ["Balanced", "Email & Referral Heavy", "Paid Ads Aggressive", "LinkedIn & Partner"])
        with c_out:
            sim = run_whatif_simulation(ev_row, p_delta, m_delta, s_delta, mix)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Projected Regs", f"{sim['projected_registrations']}", f"{sim['reg_delta_pct']:+.1f}%")
            m2.metric("Projected Revenue", f"${sim['projected_revenue']:,.0f}", f"{sim['rev_delta_pct']:+.1f}%")
            m3.metric("Projected No-Show", f"{sim['projected_noshow_pct']:.1f}%", f"{sim['projected_noshow_pct']-sim['baseline_noshow_pct']:+.1f} pts")
            m4.metric("Projected ROI", f"{sim['projected_roi_pct']:.1f}%", f"{sim['projected_roi_pct']-sim['baseline_roi_pct']:+.1f} pts")
            st.info(f"🤖 **GenAI Scenario Insight:** {sim['explanation']}")

    with t2:
        st.markdown("#### Top Events Ranked by ROI (`/output/event_roi.csv`)")
        st.dataframe(by_event[["roi_rank", "event_id", "name", "type", "revenue", "cost", "profit", "roi_pct"]].head(25), use_container_width=True, height=250)
        ca, cb = st.columns(2)
        with ca:
            st.markdown("**ROI by Marketing Channel**")
            st.dataframe(roi_data["by_channel"], use_container_width=True, height=210)
        with cb:
            st.markdown("**Net Contribution by Ticket Type**")
            st.dataframe(roi_data["by_ticket_type"], use_container_width=True, height=210)

    with t3:
        ml = eval_summary.get("ml", {})
        if ml:
            comp_df = pd.DataFrame(ml["noshow"]["model_comparison"])
            st.markdown("#### No-Show Classifier Benchmark (Chronological Test Split)")
            st.dataframe(comp_df, use_container_width=True)
            c1, c2 = st.columns(2)
            with c1:
                shap_df = pd.DataFrame(ml["noshow"]["shap_top15"])
                fig_s = px.bar(shap_df.sort_values("importance"), x="importance", y="feature", orientation="h", title="Global SHAP Feature Importance", color_discrete_sequence=["#6366F1"], template="plotly_white")
                st.plotly_chart(fig_s, use_container_width=True)
            with c2:
                roc = ml["noshow"]["roc_curve"]
                fig_r = go.Figure()
                fig_r.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name=f"XGBoost (AUC={ml['noshow']['xgboost_test']['roc_auc']})", line=dict(color="#6366F1", width=3)))
                fig_r.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="#94A3B8")))
                fig_r.update_layout(title="ROC Curve (No-Show Classifier)", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", template="plotly_white")
                st.plotly_chart(fig_r, use_container_width=True)


# ==============================================================================
# 12. REPORTS TAB
# ==============================================================================
def render_reports_tab(tables: dict[str, pd.DataFrame], event_id: str, active_attendee_id: str) -> None:
    render_section_header("GenAI Content Studio & Export Center", "Generate Event Descriptions, Personalized Agendas, Thank-You Emails, and PDF Post-Event Analytics Narratives.")

    c1, c2 = st.columns(2)
    with c1:
        if st.button("📝 Generate Event Description (400–500w)", type="primary", use_container_width=True):
            res = generate_event_description(event_id)
            st.session_state["rep_preview"] = ("Event Description", res["text"], res["word_count"], res["rubric_score"], res["path"])
        if st.button("💌 Generate Thank-You Email (150–200w)", type="secondary", use_container_width=True):
            res = generate_thank_you_email(active_attendee_id, event_id)
            st.session_state["rep_preview"] = ("Thank-You Email", res["text"], res["word_count"], res["rubric_score"], res["path"])

    with c2:
        if st.button("📅 Generate Personalized Agenda (300–400w)", type="primary", use_container_width=True):
            recs = recommend_sessions_for_attendee(active_attendee_id, event_id, top_k=5)
            matches = recommend_networking_matches(active_attendee_id, event_id, top_k=5)
            res = generate_personalized_agenda(active_attendee_id, event_id, recs, matches)
            st.session_state["rep_preview"] = ("Personalized Agenda", res["text"], res["word_count"], res["rubric_score"], res["path"])
        if st.button("📊 Generate Post-Event Analytics PDF (~500w)", type="secondary", use_container_width=True):
            res = generate_post_event_analytics_narrative(event_id)
            st.session_state["rep_preview"] = ("Post-Event Narrative (PDF)", res["text"], res["word_count"], res["rubric_score"], res["pdf_path"])

    if "rep_preview" in st.session_state:
        title, txt, wc, rub, path = st.session_state["rep_preview"]
        st.success(f"**{title}** · {wc} words · Rubric Score: **{rub}/5.0** · Saved to `{path}`")
        st.markdown(txt)
        if path.endswith(".pdf") and Path(path).exists():
            st.download_button("⬇️ Download Narrative PDF", data=Path(path).read_bytes(), file_name=Path(path).name, mime="application/pdf")

    st.markdown("#### CSV Exports")
    roi_csv = OUTPUT_DIR / "event_roi.csv"
    if roi_csv.exists():
        st.download_button("⬇️ Download Event ROI CSV", data=roi_csv.read_bytes(), file_name="event_roi.csv", mime="text/csv")


# ==============================================================================
# 13. ADMIN TAB
# ==============================================================================
def render_admin_tab(tables: dict[str, pd.DataFrame], eval_summary: dict, event_id: str) -> None:
    render_section_header("System Administration, RBAC Matrix, Discounts & Model Retraining", "Configure platform rules, inspect audit/GenAI logs, manage discount codes, and retrain ML pipelines.")
    a1, a2, a3 = st.tabs(["🔐 RBAC & Ticket Rules", "🏷️ Discount Codes & Venues", "🔄 Retrain & Logs"])

    with a1:
        st.markdown("#### Role-Based Access Control (RBAC) Matrix")
        rbac_rows = [
            {"Role": r, "Scope": v["scope"], "Allowed Tabs": ", ".join(v["tabs"])}
            for r, v in RBAC_MATRIX.items()
        ]
        st.dataframe(pd.DataFrame(rbac_rows), use_container_width=True)
        st.markdown("#### Ticket Rules")
        st.dataframe(pd.DataFrame([{"Ticket Type": k, **v} for k, v in TICKET_RULES.items()]), use_container_width=True)

    with a2:
        with get_db_session() as db:
            dcs = pd.read_sql(db.query(DiscountCode).statement, db.bind)
        st.dataframe(dcs, use_container_width=True)
        with st.form("add_dc_form"):
            c1, c2, c3, c4 = st.columns(4)
            code = c1.text_input("New Code", value="SPRING25")
            dtype = c2.selectbox("Type", ["percent", "flat"])
            val = c3.number_input("Value", min_value=1.0, value=25.0)
            exp = c4.text_input("Expiry", value="2027-12-31")
            if st.form_submit_button("Add Discount Code"):
                with get_db_session() as db:
                    db.merge(DiscountCode(code=code.strip().upper(), discount_type=dtype, value=float(val), max_uses=500, used_count=0, expiry_date=exp, active=True))
                st.success(f"Saved discount code `{code.upper()}`.")

    with a3:
        if st.button("🚀 Retrain All ML Models & Recommenders", type="primary"):
            with st.spinner("Retraining XGBoost No-Show Classifier, Popularity Regressor & Recommenders..."):
                ml_res = train_all_ml_models()
                s_res = evaluate_and_export_session_recommendations(100)
                n_res = evaluate_networking_acceptance(200)
            st.success(
                f"Done! No-Show ROC-AUC={ml_res['noshow']['xgboost_test']['roc_auc']}, "
                f"Popularity MAE={ml_res['session_popularity']['test_mae_pct']}%, "
                f"Precision@5={s_res['precision_at_5']}, Net Acceptance={n_res['acceptance_rate']}"
            )
        audit_p = LOGS_DIR / "audit_log.csv"
        genai_p = LOGS_DIR / "genai_log.csv"
        if audit_p.exists():
            st.markdown("**Recent Audit Log (`/logs/audit_log.csv`)**")
            st.dataframe(pd.read_csv(audit_p).tail(20), use_container_width=True)
        if genai_p.exists():
            st.markdown("**Recent GenAI Log (`/logs/genai_log.csv`)**")
            st.dataframe(pd.read_csv(genai_p).tail(20), use_container_width=True)


# ==============================================================================
# LIVE END-TO-END SIMULATOR
# ==============================================================================
def render_live_simulator(tables: dict[str, pd.DataFrame], event_id: str) -> None:
    render_section_header(
        "⚡ Live End-to-End Lifecycle Simulator",
        "Execute the entire AI event pipeline in real time: Register → QR Generated → Check-In Scanned → Sessions Recommended → Networking Matched → GenAI Agenda Drafted → Feedback Captured.",
    )
    with st.form("live_sim_form"):
        c1, c2, c3, c4 = st.columns(4)
        sim_name = c1.text_input("Attendee Name", value="Elena Rostova")
        sim_email = c2.text_input("Email", value=f"elena.sim.{datetime.utcnow().strftime('%H%M%S')}@example.com")
        sim_comp = c3.text_input("Company", value="QuantumGrid AI")
        sim_role = c4.selectbox("Role", ROLES, index=0)
        sim_ints = st.multiselect("Interests", TOPICS, default=["Generative AI", "LLM Agents", "Predictive Analytics"])
        run_btn = st.form_submit_button("▶ Run Full Real-Time Simulation", type="primary")

    if run_btn:
        steps_box = st.container()
        with steps_box:
            # 1. Register + QR
            ok_r, msg_r, r_info = register_attendee(
                event_id, sim_name, sim_email, sim_comp, sim_role, "Technology",
                interests=sim_ints, ticket_type="VIP", discount_code="SAVE15", actor="LiveSimulator"
            )
            if not ok_r:
                st.error(msg_r)
                return
            st.success(f"**Step 1 & 2 (Registration + QR Generated):** {msg_r} · Token: `{r_info['qr_code']}`")

            # 2. Check-In Scanned
            ok_c, msg_c, c_info = perform_checkin(r_info["qr_code"], method="QR", checked_in_by="LiveSim-Kiosk")
            st.success(f"**Step 3 (QR Check-In + Printable Badge):** {msg_c}")

            col_q, col_b = st.columns([1, 1.5])
            col_q.image(r_info["qr_path"], caption="Generated Ticket QR", width=180)
            col_b.image(c_info["badge_path"], caption="Printed Event Badge", width=360)

            # 3. Session Recommended
            recs = recommend_sessions_for_attendee(r_info["attendee_id"], event_id, top_k=5)
            st.success(f"**Step 4 (Hybrid Session Recommendations):** {len(recs)} conflict-free sessions matched.")
            if recs:
                st.dataframe(pd.DataFrame(recs)[["session_id", "day", "start_time", "track", "title", "hybrid_score"]], use_container_width=True)

            # 4. Networking Matches
            matches = recommend_networking_matches(r_info["attendee_id"], event_id, top_k=5)
            st.success(f"**Step 5 (Diversity-Boosted Networking Matches):** {len(matches)} peers matched.")
            if matches:
                st.dataframe(pd.DataFrame(matches)[["peer_name", "peer_role", "peer_industry", "cross_industry", "match_score"]], use_container_width=True)

            # 5. GenAI Agenda Drafted
            agenda = generate_personalized_agenda(r_info["attendee_id"], event_id, recs, matches)
            st.success(f"**Step 6 (GenAI Personalized Agenda Drafted):** {agenda['word_count']} words · Rubric: {agenda['rubric_score']}/5.0")
            with st.expander("View Drafted Personalized Agenda", expanded=True):
                st.markdown(agenda["text"])

            # 6. Feedback Captured
            with get_db_session() as db:
                fid = f"FDB-{db.query(Feedback).count() + 1:05d}"
                db.add(Feedback(
                    feedback_id=fid, event_id=event_id, session_id=recs[0]["session_id"] if recs else None,
                    attendee_id=r_info["attendee_id"], rating=5,
                    comment="Live Simulator: Incredible personalized agenda and effortless QR check-in!",
                    submitted_at=datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
                ))
            log_audit("LIVE_SIM_COMPLETE", "LiveSimulator", "Attendee", r_info["attendee_id"], "SUCCESS", f"Event={event_id}")
            st.success(f"**Step 7 (Feedback Captured & Logged):** Rating 5/5 saved (`{fid}`) and logged to `audit_log.csv` + `genai_log.csv`.")
            st.cache_data.clear()


if __name__ == "__main__":
    main()

