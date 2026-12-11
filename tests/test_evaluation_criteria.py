"""Automated verification suite covering all Task Requirements, Evaluation Criteria, and Edge Cases."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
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
from src.config import ALL_TABS, DATA_DIR, LOGS_DIR, OUTPUT_DIR, RBAC_MATRIX, TICKET_RULES
from src.database import Event, EventSession, Registration, Ticket, get_db_session
from src.event_engine import (
    compute_event_metrics,
    get_event_hierarchy,
    get_sessions_by_event,
    get_sessions_by_track,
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
from src.ml_models import ML_METRICS_PATH, predict_registration_noshow
from src.recommenders import (
    recommend_networking_matches,
    recommend_sessions_for_attendee,
)
from src.roi_simulator import compute_all_event_roi, run_whatif_simulation
from src.ticketing import calculate_ticket_price, process_refund, register_attendee, transfer_ticket


def test_dataset_counts_and_schemas():
    expected = {
        "events.csv": 100,
        "sessions.csv": 1000,
        "speakers.csv": 300,
        "attendees.csv": 10000,
        "registrations.csv": 30000,
        "tickets.csv": 50000,
        "checkins.csv": 40000,
        "feedback.csv": 25000,
        "networking_matches.csv": 20000,
        "sponsors.csv": 100,
        "venues.csv": 30,
    }
    for fname, count in expected.items():
        df = pd.read_csv(DATA_DIR / fname)
        assert len(df) == count, f"{fname} expected {count}, got {len(df)}"


def test_event_hierarchy_and_scheduling_conflicts():
    hier = get_event_hierarchy("EVT-001")
    assert len(hier) >= 1
    sessions = get_sessions_by_event("EVT-001")
    assert len(sessions) >= 5
    first = sessions[0]
    by_trk = get_sessions_by_track("EVT-001", first["track"])
    assert any(s["session_id"] == first["session_id"] for s in by_trk)
    sp_sched = get_speaker_schedule(first["speaker_ids"][0])
    assert len(sp_sched) >= 1
    metrics = compute_event_metrics("EVT-001")
    assert metrics["total_sessions"] == len(sessions)

    # Edge case: room conflict
    ok, msg, _ = schedule_session(
        "EVT-001", "Conflict Test", "Abstract", first["track"], "Breakout",
        first["day"], first["start_time"], first["end_time"], first["room_id"],
        30, ["SPK-299"], ["Generative AI"]
    )
    assert not ok and "conflict" in msg.lower()

    # Edge case: speaker conflict
    ok2, msg2, _ = schedule_session(
        "EVT-001", "Speaker Conflict", "Abstract", first["track"], "Breakout",
        first["day"], first["start_time"], first["end_time"], "VEN-001-R05",
        30, first["speaker_ids"], ["Generative AI"]
    )
    assert not ok2 and ("conflict" in msg2.lower() or "room" in msg2.lower())

    # Edge case: missing speaker
    ok3, msg3, _ = schedule_session(
        "EVT-001", "Missing Speaker", "Abstract", first["track"], "Breakout",
        first["day"], "18:00", "19:00", first["room_id"], 30, ["SPK-99999"], ["Generative AI"]
    )
    assert not ok3 and "missing speaker" in msg3.lower()


def test_ticketing_edge_cases_and_lifecycle():
    assert set(TICKET_RULES.keys()) == {"Early Bird", "Standard", "VIP", "Student", "Speaker", "Sponsor"}

    # Group discount 5+ -> 10% off
    tiers = {"Standard": 200.0, "Early Bird": 160.0, "VIP": 300.0, "Student": 100.0, "Speaker": 0.0, "Sponsor": 0.0}
    future_date = (datetime.utcnow() + timedelta(days=45)).strftime("%Y-%m-%d")
    ok, _, pinfo = calculate_ticket_price(tiers, "Standard", future_date, discount_code="SAVE15", group_size=5)
    assert ok
    assert pinfo["final_price"] == pytest.approx(200.0 * 0.90 * 0.85, rel=1e-3)

    # Expired discount code rejected
    ok_exp, msg_exp, _ = calculate_ticket_price(tiers, "Standard", future_date, discount_code="EXPIRED50")
    assert not ok_exp and "expired" in msg_exp.lower()

    # Duplicate registration + SoldOut waitlist + Cancelled event
    with get_db_session() as db:
        open_ev = db.query(Event).filter(Event.status == "RegistrationOpen").first()
        sold_ev = db.query(Event).filter(Event.status == "SoldOut").first()
        canc_ev = db.query(Event).filter(Event.status == "Cancelled").first()

    # Cancelled event blocked
    ok_c, msg_c, _ = register_attendee(canc_ev.event_id, "Test User", "cancel.test@example.com", "Co", "CTO", "Technology")
    assert not ok_c and "cancelled" in msg_c.lower()

    # Sold out event -> waitlisted
    ok_so, msg_so, info_so = register_attendee(sold_ev.event_id, "Wait User", f"wait.{datetime.utcnow().timestamp()}@example.com", "Co", "CTO", "Technology")
    assert not ok_so and info_so.get("waitlisted") is True

    # Live registration -> duplicate check -> QR decode -> Check-in -> Transfer limit
    uniq_email = f"pytest.user.{int(datetime.utcnow().timestamp()*1000)}@example.com"
    ok_r, _, r_info = register_attendee(open_ev.event_id, "Pytest User", uniq_email, "TestCorp", "ML Engineer", "Technology")
    assert ok_r and Path(r_info["qr_path"]).exists()

    # Duplicate blocked
    ok_dup, msg_dup, _ = register_attendee(open_ev.event_id, "Pytest User", uniq_email, "TestCorp", "ML Engineer", "Technology")
    assert not ok_dup and "duplicate" in msg_dup.lower()

    # QR decode from generated PNG
    ok_dec, dec_tok = decode_qr_from_image(Path(r_info["qr_path"]).read_bytes())
    assert ok_dec and dec_tok == r_info["qr_code"]

    # Corrupt QR graceful error
    ok_bad_qr, bad_msg = decode_qr_from_image(b"not-an-image")
    assert not ok_bad_qr and ("corrupt" in bad_msg.lower() or "unreadable" in bad_msg.lower())

    # Invalid QR check-in blocked
    ok_inv, _ = perform_checkin("QR-INVALID-TOKEN-000")[:2]
    assert not ok_inv

    # Valid event check-in + badge print
    ok_chk, _, chk_info = perform_checkin(r_info["qr_code"])
    assert ok_chk and Path(chk_info["badge_path"]).exists()

    # One-time transfer allowed, 2nd transfer blocked
    ok_x1, _, _ = transfer_ticket(r_info["reg_id"], "Transfer Recipient", f"xfer1.{int(datetime.utcnow().timestamp()*1000)}@example.com")
    assert ok_x1
    ok_x2, msg_x2, _ = transfer_ticket(r_info["reg_id"], "Second Recipient", f"xfer2.{int(datetime.utcnow().timestamp()*1000)}@example.com")
    assert not ok_x2 and "transfer limit" in msg_x2.lower()


def test_ml_evaluation_thresholds():
    summary = json.loads((OUTPUT_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
    noshow = summary["ml"]["noshow"]["xgboost_test"]
    assert noshow["roc_auc"] >= 0.85, f"ROC-AUC {noshow['roc_auc']} < 0.85"
    assert noshow["pr_auc"] >= 0.70, f"PR-AUC {noshow['pr_auc']} < 0.70"
    assert summary["ml"]["noshow"]["noshow_reduction_pct"] >= 30.0
    assert summary["ml"]["session_popularity"]["test_mae_pct"] < 15.0
    assert summary["session_recommender"]["precision_at_5"] >= 0.75
    assert summary["networking_recommender"]["acceptance_rate"] >= 0.60

    # Per-registration SHAP explanation
    ok_p, _, pred = predict_registration_noshow("REG-00001")
    assert ok_p and len(pred["top_5_shap_drivers"]) == 5


def test_recommenders_and_genai_rubrics():
    recs = recommend_sessions_for_attendee("ATT-00001", "EVT-001", top_k=5)
    assert len(recs) == 5
    # Verify no time conflict
    slots = [(r["day"], r["start_time"]) for r in recs]
    assert len(slots) == len(set(slots))

    matches = recommend_networking_matches("ATT-00001", "EVT-001", top_k=10)
    assert len(matches) == 10
    assert all(m["attendee_b_id"] != "ATT-00001" for m in matches)
    cross_ratio = sum(1 for m in matches if m["cross_industry"]) / len(matches)
    assert cross_ratio >= 0.30

    summary = json.loads((OUTPUT_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
    for k, v in summary["genai_rubrics"].items():
        assert v["rubric"] >= 4.0, f"GenAI rubric for {k} was {v['rubric']} < 4.0"

    assert (OUTPUT_DIR / "analytics_narratives" / "EVT-001.pdf").exists()
    assert (OUTPUT_DIR / "event_roi.csv").exists()
    assert (LOGS_DIR / "audit_log.csv").exists()
    assert (LOGS_DIR / "genai_log.csv").exists()


def test_rbac_and_whatif():
    assert len(ALL_TABS) == 13
    assert set(RBAC_MATRIX.keys()) == {"Attendee", "Speaker", "Organizer", "Event Director", "Sponsor", "Admin"}
    assert RBAC_MATRIX["Admin"]["tabs"] == ALL_TABS
    assert "Admin" not in RBAC_MATRIX["Attendee"]["tabs"]

    roi_df = pd.read_csv(OUTPUT_DIR / "event_roi.csv")
    sim = run_whatif_simulation(roi_df.iloc[0].to_dict(), ticket_price_delta_pct=10, marketing_budget_delta_pct=20, session_count_delta=2)
    assert "This scenario predicts:" in sim["explanation"]

