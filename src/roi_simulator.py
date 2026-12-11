"""Event ROI computation (per event, channel, ticket type) and What-If scenario simulator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import DATA_DIR, OUTPUT_DIR, ensure_directories
from src.genai_service import generate_whatif_explanation


def compute_all_event_roi() -> dict[str, pd.DataFrame]:
    """
    Compute ROI per event, per signup channel, and per ticket type.
    Formula:
      revenue = ticket_revenue + sponsor_revenue + exhibitor_revenue
      cost = venue + speakers + marketing + operations + F&B
      profit = revenue - cost
      ROI = profit / cost
    Persists /output/event_roi.csv ranked by ROI descending.
    """
    ensure_directories()
    events = pd.read_csv(DATA_DIR / "events.csv")
    regs = pd.read_csv(DATA_DIR / "registrations.csv")
    sponsors = pd.read_csv(DATA_DIR / "sponsors.csv")
    sessions = pd.read_csv(DATA_DIR / "sessions.csv")
    attendees = pd.read_csv(DATA_DIR / "attendees.csv")[["attendee_id", "signup_source"]]

    conf_regs = regs[regs["status"] == "Confirmed"].merge(attendees, on="attendee_id", how="left")

    ticket_rev = conf_regs.groupby("event_id")["ticket_price"].sum().rename("ticket_revenue")
    reg_cnt = conf_regs.groupby("event_id").size().rename("confirmed_registrations")
    sponsor_rev = sponsors.groupby("event_id")["contract_value"].sum().rename("sponsor_revenue")
    sess_cnt = sessions.groupby("event_id").size().rename("session_count")

    df = (
        events[["event_id", "name", "type", "format", "capacity", "marketing_budget", "status"]]
        .merge(ticket_rev, on="event_id", how="left")
        .merge(reg_cnt, on="event_id", how="left")
        .merge(sponsor_rev, on="event_id", how="left")
        .merge(sess_cnt, on="event_id", how="left")
    )
    df[["ticket_revenue", "confirmed_registrations", "sponsor_revenue", "session_count"]] = df[
        ["ticket_revenue", "confirmed_registrations", "sponsor_revenue", "session_count"]
    ].fillna(0)

    # Exhibitor revenue (~18% of sponsor revenue + base booth fees for non-webinars)
    df["exhibitor_revenue"] = np.where(
        df["format"] == "Virtual",
        df["sponsor_revenue"] * 0.10 + 1500.0,
        df["sponsor_revenue"] * 0.25 + df["confirmed_registrations"] * 12.0,
    ).round(2)

    df["revenue"] = (df["ticket_revenue"] + df["sponsor_revenue"] + df["exhibitor_revenue"]).round(2)

    # Cost breakdown
    df["venue_cost"] = np.where(df["format"] == "Virtual", 1200.0, df["capacity"] * 18.0).round(2)
    df["speakers_cost"] = (df["session_count"] * 650.0).round(2)
    df["marketing_cost"] = df["marketing_budget"].round(2)
    df["operations_cost"] = (df["capacity"] * 6.5 + 2000.0).round(2)
    df["fb_cost"] = np.where(df["format"] == "Virtual", 0.0, df["confirmed_registrations"] * 28.0).round(2)

    df["cost"] = (
        df["venue_cost"] + df["speakers_cost"] + df["marketing_cost"] + df["operations_cost"] + df["fb_cost"]
    ).round(2)
    df["profit"] = (df["revenue"] - df["cost"]).round(2)
    df["roi"] = np.where(df["cost"] > 0, df["profit"] / df["cost"], 0.0).round(4)
    df["roi_pct"] = (df["roi"] * 100.0).round(2)

    df = df.sort_values("roi", ascending=False).reset_index(drop=True)
    df["roi_rank"] = df.index + 1
    df.to_csv(OUTPUT_DIR / "event_roi.csv", index=False)

    # Per-channel ROI breakdown
    ch_df = conf_regs.groupby("signup_source").agg(
        registrations=("reg_id", "count"),
        ticket_revenue=("ticket_price", "sum"),
    ).reset_index()
    ch_cost_weights = {
        "Organic": 15.0,
        "LinkedIn": 55.0,
        "EmailCampaign": 18.0,
        "Partner": 32.0,
        "Referral": 22.0,
        "PaidAds": 75.0,
    }
    ch_df["attributed_cost"] = ch_df.apply(
        lambda r: round(r["registrations"] * ch_cost_weights.get(r["signup_source"], 35.0), 2), axis=1
    )
    ch_df["profit"] = (ch_df["ticket_revenue"] - ch_df["attributed_cost"]).round(2)
    ch_df["roi_pct"] = (100.0 * ch_df["profit"] / ch_df["attributed_cost"].clip(lower=1)).round(2)
    ch_df = ch_df.sort_values("roi_pct", ascending=False).reset_index(drop=True)

    # Per-ticket-type revenue & margin breakdown
    tkt_df = conf_regs.groupby("ticket_type").agg(
        registrations=("reg_id", "count"),
        ticket_revenue=("ticket_price", "sum"),
        avg_price=("ticket_price", "mean"),
    ).reset_index()
    tkt_df["ticket_revenue"] = tkt_df["ticket_revenue"].round(2)
    tkt_df["avg_price"] = tkt_df["avg_price"].round(2)
    tkt_df["est_servicing_cost"] = (tkt_df["registrations"] * 38.0).round(2)
    tkt_df["net_contribution"] = (tkt_df["ticket_revenue"] - tkt_df["est_servicing_cost"]).round(2)
    tkt_df = tkt_df.sort_values("ticket_revenue", ascending=False).reset_index(drop=True)

    return {"by_event": df, "by_channel": ch_df, "by_ticket_type": tkt_df}


def run_whatif_simulation(
    event_row: dict[str, Any],
    ticket_price_delta_pct: float = 0.0,
    marketing_budget_delta_pct: float = 0.0,
    session_count_delta: int = 0,
    marketing_channel_mix: str = "Balanced",
    baseline_noshow_rate: float = 0.28,
) -> dict[str, Any]:
    """
    Simulate What-If changes:
      (ticket_price_delta_pct, marketing_budget_delta_pct, session_count_delta, marketing_channel_mix)
      Recomputes expected registrations, revenue, no-show rate, sponsor value, cost, ROI + GenAI explanation.
    """
    base_regs = float(event_row.get("confirmed_registrations", 250))
    base_ticket_rev = float(event_row.get("ticket_revenue", 45000.0))
    base_sponsor_rev = float(event_row.get("sponsor_revenue", 20000.0))
    base_exhibitor_rev = float(event_row.get("exhibitor_revenue", 5000.0))
    base_mkt_cost = float(event_row.get("marketing_cost", 30000.0))
    base_total_cost = float(event_row.get("cost", 55000.0))
    base_rev = base_ticket_rev + base_sponsor_rev + base_exhibitor_rev

    # Price elasticity (-0.65), marketing elasticity (+0.32), session richness (+0.025 per session)
    channel_boost = {
        "Balanced": 1.00,
        "Email & Referral Heavy": 1.08,
        "Paid Ads Aggressive": 1.12,
        "LinkedIn & Partner": 1.05,
    }.get(marketing_channel_mix, 1.0)
    channel_noshow_adj = {
        "Balanced": 0.0,
        "Email & Referral Heavy": -0.04,
        "Paid Ads Aggressive": +0.03,
        "LinkedIn & Partner": -0.02,
    }.get(marketing_channel_mix, 0.0)

    price_factor = max(0.35, 1.0 - 0.65 * (ticket_price_delta_pct / 100.0))
    mkt_factor = max(0.50, 1.0 + 0.32 * (marketing_budget_delta_pct / 100.0))
    sess_factor = max(0.75, 1.0 + 0.025 * session_count_delta)

    new_regs = round(base_regs * price_factor * mkt_factor * sess_factor * channel_boost)
    avg_ticket_price = base_ticket_rev / max(1.0, base_regs)
    new_avg_price = avg_ticket_price * (1.0 + ticket_price_delta_pct / 100.0)
    new_ticket_rev = round(new_regs * new_avg_price, 2)

    reg_ratio = new_regs / max(1.0, base_regs)
    new_sponsor_val = round(base_sponsor_rev * (0.75 + 0.25 * reg_ratio), 2)
    new_rev = round(new_ticket_rev + new_sponsor_val + base_exhibitor_rev * reg_ratio, 2)

    new_mkt_cost = base_mkt_cost * (1.0 + marketing_budget_delta_pct / 100.0)
    non_mkt_cost = max(1000.0, base_total_cost - base_mkt_cost)
    new_cost = round(non_mkt_cost + new_mkt_cost + session_count_delta * 650.0 + (new_regs - base_regs) * 28.0, 2)
    new_cost = max(1000.0, new_cost)

    # Higher ticket commitment & email/referral mix lower no-show rate
    new_noshow = float(
        np.clip(
            baseline_noshow_rate - 0.0012 * ticket_price_delta_pct - 0.0005 * marketing_budget_delta_pct + channel_noshow_adj,
            0.05,
            0.65,
        )
    )

    reg_delta_pct = round(100.0 * (new_regs - base_regs) / max(1.0, base_regs), 2)
    rev_delta_pct = round(100.0 * (new_rev - base_rev) / max(1.0, base_rev), 2)
    new_roi_pct = round(100.0 * (new_rev - new_cost) / new_cost, 2)
    base_roi_pct = round(100.0 * (base_rev - base_total_cost) / max(1.0, base_total_cost), 2)

    drivers = []
    if ticket_price_delta_pct != 0:
        drivers.append(f"Ticket price shift ({ticket_price_delta_pct:+.0f}%)")
    if marketing_budget_delta_pct != 0:
        drivers.append(f"Marketing budget change ({marketing_budget_delta_pct:+.0f}%)")
    if session_count_delta != 0:
        drivers.append(f"Session lineup change ({session_count_delta:+d} sessions)")
    drivers.append(f"{marketing_channel_mix} channel mix")

    risks = []
    if ticket_price_delta_pct > 15:
        risks.append("price elasticity may dampen early-bird conversion")
    if marketing_budget_delta_pct > 30:
        risks.append("diminishing marginal ad returns could compress ROI")
    if session_count_delta > 4:
        risks.append("room/speaker scheduling density and higher speaker fees")
    if not risks:
        risks.append("monitor room occupancy alerts if demand exceeds 90% capacity")

    explanation = generate_whatif_explanation(
        event_name=str(event_row.get("name", "Selected Event")),
        reg_delta_pct=reg_delta_pct,
        rev_delta_pct=rev_delta_pct,
        drivers=drivers,
        risks=risks,
    )

    return {
        "baseline_registrations": int(base_regs),
        "projected_registrations": int(new_regs),
        "reg_delta_pct": reg_delta_pct,
        "baseline_revenue": round(base_rev, 2),
        "projected_revenue": new_rev,
        "rev_delta_pct": rev_delta_pct,
        "projected_cost": new_cost,
        "projected_sponsor_value": new_sponsor_val,
        "baseline_noshow_pct": round(baseline_noshow_rate * 100, 1),
        "projected_noshow_pct": round(new_noshow * 100, 1),
        "baseline_roi_pct": base_roi_pct,
        "projected_roi_pct": new_roi_pct,
        "explanation": explanation,
    }

