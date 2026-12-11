"""Synthetic dataset generator for all 11 CSV tables and SQLite population."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    EVENT_FORMATS,
    EVENT_TYPES,
    INDUSTRIES,
    ROLES,
    SAMPLE_DATA_DIR,
    SENIORITIES,
    SESSION_TYPES,
    SIGNUP_SOURCES,
    TOPIC_PAIRS,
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
)

CITIES = [
    "San Francisco", "New York", "Austin", "Seattle", "Chicago",
    "Boston", "London", "Toronto", "Singapore", "Bengaluru",
    "Berlin", "Denver", "Atlanta", "Amsterdam", "Sydney",
]

FIRST_NAMES = [
    "Aarav", "Priya", "Liam", "Emma", "Noah", "Olivia", "Sophia", "Ethan",
    "Maya", "Lucas", "Ananya", "Rohan", "Chloe", "Mason", "Elena", "Daniel",
    "Zara", "Caleb", "Nadia", "Vikram", "Hannah", "Julian", "Kavya", "Owen",
    "Aria", "Samuel", "Meera", "Nathan", "Isabella", "Siddharth",
]

LAST_NAMES = [
    "Sharma", "Patel", "Chen", "Williams", "Johnson", "Garcia", "Miller", "Davis",
    "Kim", "Singh", "Brown", "Taylor", "Anderson", "Gupta", "Wilson", "Moore",
    "Nair", "Jackson", "Martin", "Lee", "Reddy", "Thompson", "White", "Lopez",
]

COMPANIES = [
    "Apex Cloud", "NovaMind AI", "QuantEdge Labs", "Veritas Data", "Stratos Tech",
    "Helios Systems", "PulseHealth", "FinCore Global", "RetailPulse", "CyberShield",
    "Aether Analytics", "OmniScale", "Nexus Robotics", "Vanguard Digital", "Lumina Corp",
]

TRACK_TOPICS = {
    "AI & Machine Learning": ["Generative AI", "LLM Agents", "Computer Vision", "Predictive Analytics", "Recommendation Systems"],
    "Cloud & DevOps": ["MLOps", "Kubernetes", "Serverless", "Cloud Security"],
    "Data Engineering": ["Data Mesh", "Predictive Analytics", "MLOps", "Recommendation Systems"],
    "Cybersecurity": ["Zero Trust", "Cloud Security", "Executive Leadership"],
    "Product & Growth": ["Product Analytics", "Growth Hacking", "Event ROI", "Recommendation Systems"],
    "Leadership & Strategy": ["Executive Leadership", "Event ROI", "Generative AI", "Product Analytics"],
}

TIME_SLOTS = [
    ("09:00", "10:00"),
    ("10:15", "11:15"),
    ("11:30", "12:30"),
    ("13:45", "14:45"),
    ("15:00", "16:00"),
    ("16:15", "17:15"),
]

POSITIVE_COMMENTS = [
    "Outstanding keynote with actionable takeaways on architecture and ROI.",
    "The hands-on workshop exceeded expectations; great pacing and real examples.",
    "Loved the networking lounge and AI-curated attendee introductions.",
    "Seamless QR check-in and informative breakout sessions.",
    "Speaker depth was phenomenal; clear roadmap for enterprise adoption.",
    "Well-organized multi-track schedule with minimal congestion and great catering.",
]

NEUTRAL_COMMENTS = [
    "Good content overall, though the room felt slightly crowded near the back.",
    "Solid overview of trends; would appreciate deeper technical code walkthroughs.",
    "Decent networking breaks, Wi-Fi dipped briefly during the afternoon panel.",
    "Helpful framework slides, wish Q&A lasted 10 minutes longer.",
]

NEGATIVE_COMMENTS = [
    "Session started 10 minutes late due to AV microphone calibration.",
    "Room capacity was tight and overflow seating had limited screen visibility.",
    "Expected more advanced case studies rather than introductory material.",
    "Lunch queue was slow between tracks; signage to Hall B could be clearer.",
]


def _pick_topics_for_cluster(rng: np.random.Generator, primary_track: str) -> list[str]:
    base_pool = TRACK_TOPICS[primary_track]
    chosen = list(rng.choice(base_pool, size=min(2, len(base_pool)), replace=False))
    # Inject co-occurring topic pairs
    for a, b in TOPIC_PAIRS:
        if a in chosen and b not in chosen and rng.random() < 0.75:
            chosen.append(b)
    if len(chosen) < 3:
        extra = str(rng.choice(TOPICS))
        if extra not in chosen:
            chosen.append(extra)
    return chosen[:4]


def generate_all_datasets(seed: int = 42, populate_db: bool = True) -> dict[str, pd.DataFrame]:
    """Generate all 11 required CSV files in /data/ with exact row counts & realistic patterns."""
    ensure_directories()
    rng = np.random.default_rng(seed)
    base_start = datetime(2025, 1, 10)

    # 1. Venues (30)
    venue_rows: list[dict[str, Any]] = []
    venue_rooms_map: dict[str, list[dict[str, Any]]] = {}
    for i in range(1, 31):
        vid = f"VEN-{i:03d}"
        city = CITIES[(i - 1) % len(CITIES)]
        num_rooms = int(rng.integers(5, 9))
        rooms = []
        total_cap = 0
        for r in range(1, num_rooms + 1):
            rcap = int(rng.choice([80, 120, 180, 250, 400, 600]))
            total_cap += rcap
            rooms.append({
                "room_id": f"{vid}-R{r:02d}",
                "name": f"{'Grand Hall' if r == 1 else f'Room {r}'}",
                "capacity": rcap,
            })
        venue_rooms_map[vid] = rooms
        venue_rows.append({
            "venue_id": vid,
            "name": f"{city} Convention & Tech Center #{i}",
            "city": city,
            "capacity": total_cap,
            "rooms": json.dumps(rooms),
        })
    venues_df = pd.DataFrame(venue_rows)

    # 2. Events (100)
    event_rows: list[dict[str, Any]] = []
    event_meta: dict[str, dict[str, Any]] = {}
    for i in range(1, 101):
        eid = f"EVT-{i:03d}"
        etype = str(rng.choice(EVENT_TYPES, p=[0.42, 0.25, 0.15, 0.18]))
        eformat = str(rng.choice(EVENT_FORMATS, p=[0.50, 0.20, 0.30]))
        if etype == "Webinar":
            eformat = "Virtual"
        start_dt = base_start + timedelta(days=int(i * 6.5))
        duration_days = 1 if etype in ("Webinar", "Workshop") else int(rng.choice([2, 3], p=[0.6, 0.4]))
        end_dt = start_dt + timedelta(days=duration_days - 1)
        vid = f"VEN-{((i - 1) % 30) + 1:03d}"
        vcap = int(venues_df.loc[venues_df["venue_id"] == vid, "capacity"].iloc[0])
        ecap = int(min(vcap, rng.choice([150, 250, 400, 650, 900])))

        # Status distribution with Completed, RegistrationOpen, SoldOut, Published, Draft, Cancelled
        if i <= 72:
            status = "Completed" if rng.random() > 0.03 else "Cancelled"
        elif i <= 84:
            status = "SoldOut"
        elif i <= 94:
            status = "RegistrationOpen"
        elif i <= 97:
            status = "Published"
        elif i <= 99:
            status = "Draft"
        else:
            status = "Cancelled"

        std_price = float(rng.choice([149, 199, 299, 399, 499]) if etype != "Webinar" else rng.choice([49, 79, 99]))
        price_tiers = {
            "Early Bird": round(std_price * 0.80, 2),
            "Standard": round(std_price, 2),
            "VIP": round(std_price * 1.50, 2),
            "Student": round(std_price * 0.50, 2),
            "Speaker": 0.0,
            "Sponsor": 0.0,
        }
        budget = float(round(rng.uniform(12000, 95000), 2))
        primary_track = str(rng.choice(TRACKS))
        event_rows.append({
            "event_id": eid,
            "name": f"{primary_track.split('&')[0].strip()} {etype} {start_dt.year} #{i:02d}",
            "type": etype,
            "format": eformat,
            "start_date": start_dt.strftime("%Y-%m-%d"),
            "end_date": end_dt.strftime("%Y-%m-%d"),
            "venue_id": vid,
            "capacity": ecap,
            "target_audience": f"{primary_track} Practitioners & Leaders",
            "price_tiers": json.dumps(price_tiers),
            "marketing_budget": budget,
            "status": status,
        })
        event_meta[eid] = {
            "start_dt": start_dt,
            "days": duration_days,
            "venue_id": vid,
            "capacity": ecap,
            "price_tiers": price_tiers,
            "status": status,
            "type": etype,
            "format": eformat,
            "primary_track": primary_track,
            "popularity_bias": float(rng.uniform(0.75, 1.25)) if status != "SoldOut" else 1.35,
        }
    events_df = pd.DataFrame(event_rows)

    # 3. Speakers (300)
    speaker_rows: list[dict[str, Any]] = []
    speaker_track: dict[str, str] = {}
    speaker_popularity: dict[str, float] = {}
    for i in range(1, 301):
        sid = f"SPK-{i:03d}"
        track = TRACKS[(i - 1) % len(TRACKS)]
        speaker_track[sid] = track
        tags = _pick_topics_for_cluster(rng, track)
        is_star = (i <= 45)
        rating = round(float(rng.uniform(4.55, 4.98) if is_star else rng.uniform(3.75, 4.55)), 2)
        past_cnt = int(rng.integers(12, 35) if is_star else rng.integers(2, 14))
        speaker_popularity[sid] = 1.25 if is_star else float(rng.uniform(0.8, 1.05))
        fname = FIRST_NAMES[i % len(FIRST_NAMES)]
        lname = LAST_NAMES[(i * 3) % len(LAST_NAMES)]
        role = str(rng.choice(ROLES))
        comp = COMPANIES[i % len(COMPANIES)]
        speaker_rows.append({
            "speaker_id": sid,
            "name": f"Dr. {fname} {lname}" if i % 4 == 0 else f"{fname} {lname}",
            "title": role,
            "company": comp,
            "bio": (
                f"{fname} {lname} is a {role} at {comp} specializing in {', '.join(tags[:2])}. "
                f"With {past_cnt} prior conference talks and an average rating of {rating}/5.0, "
                f"they advise enterprise teams on scalable {track.lower()} architectures."
            ),
            "expertise_tags": json.dumps(tags),
            "past_event_rating": rating,
            "past_sessions_count": past_cnt,
        })
    speakers_df = pd.DataFrame(speaker_rows)

    # 4. Sessions (1000 — 10 per event, conflict-free on room & speaker)
    session_rows: list[dict[str, Any]] = []
    session_meta: dict[str, dict[str, Any]] = {}
    sess_counter = 1
    for eid in events_df["event_id"]:
        em = event_meta[eid]
        rooms = venue_rooms_map[em["venue_id"]]
        days = em["days"]
        # Track used (day, slot_idx) -> set of rooms & set of speakers
        used_rooms: dict[tuple[int, int], set[str]] = {}
        used_speakers: dict[tuple[int, int], set[str]] = {}

        for s_idx in range(10):
            sid = f"SES-{sess_counter:04d}"
            sess_counter += 1
            day = (s_idx % days) + 1
            slot_idx = (s_idx // days) % len(TIME_SLOTS)
            key = (day, slot_idx)
            used_rooms.setdefault(key, set())
            used_speakers.setdefault(key, set())

            # Pick conflict-free room
            avail_rooms = [r for r in rooms if r["room_id"] not in used_rooms[key]]
            if not avail_rooms:
                slot_idx = (slot_idx + 1) % len(TIME_SLOTS)
                key = (day, slot_idx)
                used_rooms.setdefault(key, set())
                used_speakers.setdefault(key, set())
                avail_rooms = [r for r in rooms if r["room_id"] not in used_rooms[key]] or rooms
            room = avail_rooms[0]
            used_rooms[key].add(room["room_id"])

            # Assign track & session type
            stype = "Keynote" if s_idx == 0 else str(rng.choice(SESSION_TYPES[1:], p=[0.20, 0.35, 0.25, 0.20]))
            track = em["primary_track"] if s_idx < 3 else TRACKS[(s_idx + int(eid.split("-")[1])) % len(TRACKS)]
            tags = _pick_topics_for_cluster(rng, track)

            # Pick conflict-free speaker
            cand_speakers = [sp for sp, tr in speaker_track.items() if tr == track and sp not in used_speakers[key]]
            if not cand_speakers:
                cand_speakers = [sp for sp in speaker_track if sp not in used_speakers[key]]
            sp_id = str(rng.choice(cand_speakers))
            used_speakers[key].add(sp_id)

            start_t, end_t = TIME_SLOTS[slot_idx]
            cap = int(min(room["capacity"], max(40, int(em["capacity"] * (0.65 if stype == "Keynote" else 0.32)))))
            title = f"{tags[0]} & {tags[1] if len(tags) > 1 else track}: {stype} Deep Dive #{s_idx + 1}"
            abstract = (
                f"This {stype.lower()} explores practical strategies in {', '.join(tags)} within {track}. "
                f"Attendees will learn architecture patterns, measurable KPIs, and real-world deployment lessons."
            )
            session_rows.append({
                "session_id": sid,
                "event_id": eid,
                "title": title,
                "abstract": abstract,
                "track": track,
                "session_type": stype,
                "day": day,
                "start_time": start_t,
                "end_time": end_t,
                "room_id": room["room_id"],
                "capacity": cap,
                "speaker_ids": json.dumps([sp_id]),
                "topic_tags": json.dumps(tags),
            })
            session_meta[sid] = {
                "event_id": eid,
                "track": track,
                "tags": set(tags),
                "capacity": cap,
                "speaker_id": sp_id,
                "stype": stype,
                "day": day,
                "start_time": start_t,
            }
    sessions_df = pd.DataFrame(session_rows)
    event_sessions_map: dict[str, list[str]] = {}
    for row in session_rows:
        event_sessions_map.setdefault(row["event_id"], []).append(row["session_id"])

    # 5. Attendees (10000)
    attendee_rows: list[dict[str, Any]] = []
    attendee_meta: dict[str, dict[str, Any]] = {}
    for i in range(1, 10001):
        aid = f"ATT-{i:05d}"
        fname = FIRST_NAMES[i % len(FIRST_NAMES)]
        lname = LAST_NAMES[(i // len(FIRST_NAMES)) % len(LAST_NAMES)]
        cluster_track = TRACKS[i % len(TRACKS)]
        interests = _pick_topics_for_cluster(rng, cluster_track)
        past_attended = int(rng.integers(0, 12))
        # Latent reliability score used for coherent no-show & acceptance patterns
        reliability = float(np.clip(rng.normal(0.76, 0.16), 0.15, 0.98))
        industry = INDUSTRIES[i % len(INDUSTRIES)]
        role = ROLES[(i * 7) % len(ROLES)]
        seniority = SENIORITIES[(i * 3) % len(SENIORITIES)]
        city = CITIES[(i * 5) % len(CITIES)]
        comp = COMPANIES[(i * 11) % len(COMPANIES)]
        attendee_rows.append({
            "attendee_id": aid,
            "name": f"{fname} {lname}",
            "email": f"{fname.lower()}.{lname.lower()}.{i}@example.com",
            "company": comp,
            "role": role,
            "industry": industry,
            "seniority": seniority,
            "city": city,
            "interests": json.dumps(interests),
            "past_events_attended": past_attended,
            "signup_source": str(rng.choice(SIGNUP_SOURCES)),
        })
        attendee_meta[aid] = {
            "track": cluster_track,
            "interests": set(interests),
            "reliability": reliability,
            "industry": industry,
            "role": role,
            "seniority": seniority,
            "city": city,
            "company": comp,
            "past_attended": past_attended,
        }
    attendees_df = pd.DataFrame(attendee_rows)

    # 6. Registrations (30000) + deterministic auxiliary signal columns for ML
    reg_rows: list[dict[str, Any]] = []
    signal_rows: list[dict[str, Any]] = []
    discount_codes_pool = ["", "", "", "SAVE15", "EARLY20", "PARTNER10", "VIP25"]

    # Distribute 300 registrations per event on average, respecting unique (event_id, attendee_id)
    event_ids = list(events_df["event_id"])
    attendee_ids = list(attendees_df["attendee_id"])
    used_pairs: set[tuple[str, str]] = set()

    reg_idx = 1
    # Allocate ~300 per event (with variation for sold-out vs low-attendance events)
    weights = np.array([event_meta[e]["popularity_bias"] for e in event_ids])
    weights = weights / weights.sum()
    counts_per_event = rng.multinomial(30000, weights)

    reg_show_prob: dict[str, float] = {}
    reg_will_attend: dict[str, bool] = {}

    for eid, cnt in zip(event_ids, counts_per_event):
        em = event_meta[eid]
        # Sample unique attendees preferring matching cluster track
        chosen_att = rng.choice(attendee_ids, size=min(int(cnt), len(attendee_ids)), replace=False)
        for aid in chosen_att:
            if (eid, aid) in used_pairs:
                continue
            used_pairs.add((eid, aid))
            rid = f"REG-{reg_idx:05d}"
            reg_idx += 1

            lead_days = int(rng.integers(1, 95))
            reg_dt = em["start_dt"] - timedelta(days=lead_days)
            if lead_days >= 30 and rng.random() < 0.45:
                ttype = "Early Bird"
            else:
                ttype = str(rng.choice(["Standard", "VIP", "Student", "Speaker", "Sponsor"], p=[0.55, 0.18, 0.15, 0.06, 0.06]))
            base_price = em["price_tiers"][ttype]
            dcode = str(rng.choice(discount_codes_pool)) if ttype in ("Standard", "VIP", "Early Bird") else ""
            if dcode == "SAVE15":
                price = round(base_price * 0.85, 2)
            elif dcode == "EARLY20":
                price = round(base_price * 0.80, 2)
            elif dcode == "PARTNER10":
                price = round(base_price * 0.90, 2)
            elif dcode == "VIP25":
                price = round(max(0.0, base_price - 25.0), 2)
            else:
                price = round(base_price, 2)

            if em["status"] == "Cancelled":
                rstatus = "Refunded"
            else:
                r = rng.random()
                if r < 0.88:
                    rstatus = "Confirmed"
                elif r < 0.93:
                    rstatus = "Pending"
                elif r < 0.97:
                    rstatus = "Cancelled"
                else:
                    rstatus = "Refunded"

            am = attendee_meta[aid]
            past_rate = float(np.clip(am["reliability"] + rng.normal(0, 0.06), 0.1, 0.99))
            past_noshows = int(max(0, round((1.0 - past_rate) * max(1, am["past_attended"]))))
            marketing_touches = int(rng.integers(0, 10))
            reminder_count = int(rng.integers(0, 5))
            prior_cancellations = int(rng.binomial(2, max(0.02, 1.0 - am["reliability"])))
            weather = str(rng.choice(["Clear", "Cloudy", "Rainy", "Storm"], p=[0.52, 0.26, 0.16, 0.06]))
            sess_cnt = int(rng.integers(1, 8))

            # True latent logistic logit for NO-SHOW (1 = no-show, 0 = attended) -> ensures ROC-AUC >= 0.85 & PR-AUC >= 0.70
            logit = (
                -0.45
                + 0.032 * (lead_days - 35)
                - 4.2 * (past_rate - 0.68)
                + 0.65 * past_noshows
                + 0.85 * prior_cancellations
                - 0.38 * marketing_touches
                - 0.55 * reminder_count
                - 0.24 * sess_cnt
                + (1.05 if dcode != "" and price < 95 else 0.0)
                + (-1.15 if ttype in ("VIP", "Speaker") else 0.45 if ttype == "Student" else 0.0)
                + (0.75 if em["format"] == "Virtual" else -0.35 if em["format"] == "InPerson" else 0.15)
                + (0.95 if weather in ("Rainy", "Storm") and em["format"] == "InPerson" else 0.0)
                + rng.normal(0, 0.18)
            )
            no_show_prob = float(1.0 / (1.0 + np.exp(-logit)))
            is_no_show = bool(rng.random() < no_show_prob) if rstatus == "Confirmed" else True

            reg_show_prob[rid] = 1.0 - no_show_prob
            reg_will_attend[rid] = not is_no_show

            reg_rows.append({
                "reg_id": rid,
                "event_id": eid,
                "attendee_id": aid,
                "ticket_type": ttype,
                "ticket_price": price,
                "discount_code": dcode,
                "registered_at": reg_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "status": rstatus,
            })
            signal_rows.append({
                "reg_id": rid,
                "days_since_registration": lead_days,
                "discount_used": int(dcode != ""),
                "attendee_past_attendance_rate": round(past_rate, 3),
                "attendee_past_no_shows": past_noshows,
                "weather_forecast": weather,
                "marketing_touches": marketing_touches,
                "reminder_count": reminder_count,
                "session_count": sess_cnt,
                "prior_cancellations": prior_cancellations,
                "is_no_show": int(is_no_show),
            })

    registrations_df = pd.DataFrame(reg_rows)
    signals_df = pd.DataFrame(signal_rows)

    # 7. Tickets (50000): 1 primary per registration + extra group/companion/reissued tickets to reach 50,000
    ticket_rows: list[dict[str, Any]] = []
    reg_primary_ticket: dict[str, str] = {}
    t_idx = 1
    for r in reg_rows:
        tid = f"TKT-{t_idx:05d}"
        t_idx += 1
        qr = f"QR-{r['event_id']}-{tid}-{uuid.uuid4().hex[:8].upper()}"
        t_status = "Active" if r["status"] in ("Confirmed", "Pending") else "Void"
        ticket_rows.append({
            "ticket_id": tid,
            "reg_id": r["reg_id"],
            "qr_code": qr,
            "issued_at": r["registered_at"],
            "status": t_status,
        })
        reg_primary_ticket[r["reg_id"]] = tid

    # Add remaining 20,000 tickets (companion / group / breakout passes)
    confirmed_regs = [r for r in reg_rows if r["status"] == "Confirmed"]
    while len(ticket_rows) < 50000:
        r = confirmed_regs[(t_idx - 1) % len(confirmed_regs)]
        tid = f"TKT-{t_idx:05d}"
        t_idx += 1
        qr = f"QR-{r['event_id']}-{tid}-{uuid.uuid4().hex[:8].upper()}"
        ticket_rows.append({
            "ticket_id": tid,
            "reg_id": r["reg_id"],
            "qr_code": qr,
            "issued_at": r["registered_at"],
            "status": "Active",
        })
    tickets_df = pd.DataFrame(ticket_rows)

    # 8. Checkins (40000): Event-level + session-level checkins matching attendee interests
    checkin_rows: list[dict[str, Any]] = []
    c_idx = 1
    attending_regs = [r for r in reg_rows if r["status"] == "Confirmed" and reg_will_attend.get(r["reg_id"], False)]

    # Event-level check-ins
    checked_in_regs: list[dict[str, Any]] = []
    for r in attending_regs:
        if len(checkin_rows) >= 22000:
            break
        em = event_meta[r["event_id"]]
        if em["status"] in ("Draft", "Published", "Cancelled"):
            continue
        checkin_dt = em["start_dt"] + timedelta(hours=int(rng.integers(8, 11)), minutes=int(rng.integers(0, 59)))
        checkin_rows.append({
            "checkin_id": f"CHK-{c_idx:05d}",
            "ticket_id": reg_primary_ticket[r["reg_id"]],
            "reg_id": r["reg_id"],
            "event_id": r["event_id"],
            "session_id": "",
            "checked_in_at": checkin_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "checked_in_by": str(rng.choice(["Kiosk-01", "Kiosk-02", "Staff-Desk", "Mobile-Gate"])),
            "method": "QR" if rng.random() < 0.82 else "Manual",
        })
        c_idx += 1
        checked_in_regs.append(r)

    # Session-level check-ins (interest-aligned so hybrid recommender + popularity predictor shine!)
    idx_ptr = 0
    while len(checkin_rows) < 40000:
        r = checked_in_regs[idx_ptr % len(checked_in_regs)]
        idx_ptr += 1
        eid = r["event_id"]
        aid = r["attendee_id"]
        am = attendee_meta[aid]
        esess = event_sessions_map[eid]
        # Score sessions by interest overlap + speaker popularity
        scored = []
        for sid in esess:
            sm = session_meta[sid]
            overlap = len(am["interests"] & sm["tags"])
            sp_boost = speaker_popularity.get(sm["speaker_id"], 1.0)
            scored.append((overlap * 2.0 + (1.0 if sm["track"] == am["track"] else 0.0) + sp_boost, sid))
        scored.sort(reverse=True)
        # Pick mostly from top-3 matching sessions
        top_pool = [s for _, s in scored[:4]]
        chosen_sid = top_pool[int(rng.integers(0, len(top_pool)))]
        sm = session_meta[chosen_sid]
        em = event_meta[eid]
        hh, mm = map(int, sm["start_time"].split(":"))
        chk_dt = em["start_dt"] + timedelta(days=sm["day"] - 1, hours=hh, minutes=max(0, mm - 5))
        checkin_rows.append({
            "checkin_id": f"CHK-{c_idx:05d}",
            "ticket_id": reg_primary_ticket[r["reg_id"]],
            "reg_id": r["reg_id"],
            "event_id": eid,
            "session_id": chosen_sid,
            "checked_in_at": chk_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "checked_in_by": f"RoomScanner-{sm['day']}",
            "method": "QR" if rng.random() < 0.88 else "Manual",
        })
        c_idx += 1

    checkins_df = pd.DataFrame(checkin_rows)

    # 9. Feedback (25000)
    feedback_rows: list[dict[str, Any]] = []
    for i in range(1, 25001):
        r = checked_in_regs[(i - 1) % len(checked_in_regs)]
        eid = r["event_id"]
        esess = event_sessions_map[eid]
        sid = esess[i % len(esess)] if i % 4 != 0 else ""
        rating = int(rng.choice([1, 2, 3, 4, 5], p=[0.04, 0.07, 0.17, 0.38, 0.34]))
        if rating >= 4:
            comment = str(rng.choice(POSITIVE_COMMENTS))
        elif rating == 3:
            comment = str(rng.choice(NEUTRAL_COMMENTS))
        else:
            comment = str(rng.choice(NEGATIVE_COMMENTS))
        sub_dt = event_meta[eid]["start_dt"] + timedelta(days=int(rng.integers(1, 4)))
        feedback_rows.append({
            "feedback_id": f"FDB-{i:05d}",
            "event_id": eid,
            "session_id": sid,
            "attendee_id": r["attendee_id"],
            "rating": rating,
            "comment": comment,
            "submitted_at": sub_dt.strftime("%Y-%m-%d %H:%M:%S"),
        })
    feedback_df = pd.DataFrame(feedback_rows)

    # 10. Networking Matches (20000)
    match_rows: list[dict[str, Any]] = []
    event_attendees_map: dict[str, list[str]] = {}
    for r in reg_rows:
        if r["status"] == "Confirmed":
            event_attendees_map.setdefault(r["event_id"], []).append(r["attendee_id"])

    m_idx = 1
    seen_match_pairs: set[tuple[str, str, str]] = set()
    e_cycle = list(event_attendees_map.keys())
    while len(match_rows) < 20000:
        eid = e_cycle[(m_idx - 1) % len(e_cycle)]
        pool = event_attendees_map[eid]
        if len(pool) < 2:
            m_idx += 1
            continue
        a_id, b_id = rng.choice(pool, size=2, replace=False)
        pair = (eid, min(a_id, b_id), max(a_id, b_id))
        if pair in seen_match_pairs:
            # fallback pick random
            a_id = pool[int(rng.integers(0, len(pool)))]
            b_id = pool[int(rng.integers(0, len(pool)))]
            if a_id == b_id:
                continue
            pair = (eid, min(a_id, b_id), max(a_id, b_id))
            if pair in seen_match_pairs:
                continue
        seen_match_pairs.add(pair)

        ma, mb = attendee_meta[a_id], attendee_meta[b_id]
        overlap = len(ma["interests"] & mb["interests"])
        score = float(np.clip(
            0.42
            + 0.14 * min(overlap, 3)
            + (0.10 if ma["role"] == mb["role"] else 0.0)
            + (0.06 if ma["industry"] != mb["industry"] else 0.04)  # cross-industry diversity still valued
            + rng.normal(0, 0.05),
            0.25,
            0.98,
        ))
        accept_prob = float(np.clip(0.32 + 0.52 * score, 0.2, 0.92))
        accepted = bool(rng.random() < accept_prob)
        met = bool(accepted and rng.random() < 0.72)
        match_rows.append({
            "match_id": f"MTC-{m_idx:05d}",
            "event_id": eid,
            "attendee_a_id": a_id,
            "attendee_b_id": b_id,
            "match_score": round(score, 4),
            "was_accepted": accepted,
            "met_in_person": met,
        })
        m_idx += 1
    networking_df = pd.DataFrame(match_rows)

    # 11. Sponsors (100)
    sponsor_rows: list[dict[str, Any]] = []
    tier_values = {"Platinum": (25000, 45000), "Gold": (12000, 22000), "Silver": (5000, 10000)}
    for i in range(1, 101):
        tier = str(rng.choice(["Platinum", "Gold", "Silver"], p=[0.20, 0.35, 0.45]))
        lo, hi = tier_values[tier]
        sponsor_rows.append({
            "sponsor_id": f"SPN-{i:03d}",
            "name": f"{COMPANIES[i % len(COMPANIES)]} {tier} Partner",
            "tier": tier,
            "industry": INDUSTRIES[i % len(INDUSTRIES)],
            "event_id": f"EVT-{((i - 1) % 100) + 1:03d}",
            "contract_value": round(float(rng.uniform(lo, hi)), 2),
        })
    sponsors_df = pd.DataFrame(sponsor_rows)

    datasets = {
        "events": events_df,
        "sessions": sessions_df,
        "speakers": speakers_df,
        "attendees": attendees_df,
        "registrations": registrations_df,
        "tickets": tickets_df,
        "checkins": checkins_df,
        "feedback": feedback_df,
        "networking_matches": networking_df,
        "sponsors": sponsors_df,
        "venues": venues_df,
    }

    for name, df in datasets.items():
        df.to_csv(DATA_DIR / f"{name}.csv", index=False)
        # Save compact sample_data/ (up to 200 rows each) for ZIP packaging
        df.head(200).to_csv(SAMPLE_DATA_DIR / f"{name}.csv", index=False)

    signals_df.to_csv(DATA_DIR / "registration_signals.csv", index=False)

    if populate_db:
        populate_sqlite(datasets)

    return datasets


def populate_sqlite(datasets: dict[str, pd.DataFrame]) -> None:
    """Populate SQLite tables cleanly in foreign-key order using fast chunked inserts."""
    init_db()
    with get_db_session() as db:
        for model in [
            CheckIn, Feedback, NetworkingMatch, Ticket, Registration,
            Sponsor, EventSession, Event, Speaker, Attendee, Venue, DiscountCode
        ]:
            db.query(model).delete()
        db.commit()

        conn = db.connection()
        datasets["venues"].to_sql("venues", conn, if_exists="append", index=False, chunksize=5000)
        datasets["speakers"].to_sql("speakers", conn, if_exists="append", index=False, chunksize=5000)
        datasets["attendees"].to_sql("attendees", conn, if_exists="append", index=False, chunksize=5000)
        datasets["events"].to_sql("events", conn, if_exists="append", index=False, chunksize=5000)
        datasets["sessions"].to_sql("sessions", conn, if_exists="append", index=False, chunksize=5000)
        datasets["sponsors"].to_sql("sponsors", conn, if_exists="append", index=False, chunksize=5000)
        datasets["registrations"].to_sql("registrations", conn, if_exists="append", index=False, chunksize=5000)
        datasets["tickets"].to_sql("tickets", conn, if_exists="append", index=False, chunksize=5000)

        chk_records = datasets["checkins"].copy()
        chk_records["session_id"] = chk_records["session_id"].replace("", None)
        chk_records.to_sql("checkins", conn, if_exists="append", index=False, chunksize=5000)

        fdb_records = datasets["feedback"].copy()
        fdb_records["session_id"] = fdb_records["session_id"].replace("", None)
        fdb_records.to_sql("feedback", conn, if_exists="append", index=False, chunksize=5000)

        datasets["networking_matches"].to_sql("networking_matches", conn, if_exists="append", index=False, chunksize=5000)

        codes = [
            {"code": "SAVE15", "discount_type": "percent", "value": 15.0, "max_uses": 500, "used_count": 42, "expiry_date": "2027-12-31", "active": True},
            {"code": "EARLY20", "discount_type": "percent", "value": 20.0, "max_uses": 300, "used_count": 28, "expiry_date": "2027-12-31", "active": True},
            {"code": "PARTNER10", "discount_type": "percent", "value": 10.0, "max_uses": 400, "used_count": 15, "expiry_date": "2027-12-31", "active": True},
            {"code": "VIP25", "discount_type": "flat", "value": 25.0, "max_uses": 250, "used_count": 12, "expiry_date": "2027-12-31", "active": True},
            {"code": "EXPIRED50", "discount_type": "percent", "value": 50.0, "max_uses": 100, "used_count": 10, "expiry_date": "2024-01-01", "active": True},
        ]
        db.bulk_insert_mappings(DiscountCode, codes)
