"""Multi-day event hierarchy, conflict-free session scheduling, and event metrics."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from typing import Any

from src.database import Event, EventSession, Speaker, Venue, get_db_session, log_audit, with_db_retry


def _parse_hhmm(hhmm: str) -> int:
    h, m = map(int, hhmm.strip().split(":"))
    return h * 60 + m


def _slots_overlap(s1: str, e1: str, s2: str, e2: str) -> bool:
    a1, b1 = _parse_hhmm(s1), _parse_hhmm(e1)
    a2, b2 = _parse_hhmm(s2), _parse_hhmm(e2)
    return max(a1, a2) < min(b1, b2)


def get_sessions_by_event(event_id: str) -> list[dict[str, Any]]:
    """Return all sessions for an event sorted by day and start_time."""
    def _query():
        with get_db_session() as db:
            rows = (
                db.query(EventSession)
                .filter(EventSession.event_id == event_id)
                .order_by(EventSession.day, EventSession.start_time)
                .all()
            )
            return [_session_to_dict(r) for r in rows]

    return with_db_retry(_query)


def get_sessions_by_track(event_id: str, track: str) -> list[dict[str, Any]]:
    """Return all sessions for a specific event and track."""
    def _query():
        with get_db_session() as db:
            rows = (
                db.query(EventSession)
                .filter(EventSession.event_id == event_id, EventSession.track == track)
                .order_by(EventSession.day, EventSession.start_time)
                .all()
            )
            return [_session_to_dict(r) for r in rows]

    return with_db_retry(_query)


def get_speaker_schedule(speaker_id: str, event_id: str | None = None) -> list[dict[str, Any]]:
    """Return all sessions assigned to a given speaker (optionally filtered by event)."""
    def _query():
        with get_db_session() as db:
            q = db.query(EventSession)
            if event_id:
                q = q.filter(EventSession.event_id == event_id)
            rows = q.order_by(EventSession.event_id, EventSession.day, EventSession.start_time).all()
            result = []
            for r in rows:
                sids = _safe_json_list(r.speaker_ids)
                if speaker_id in sids:
                    result.append(_session_to_dict(r))
            return result

    return with_db_retry(_query)


def get_event_hierarchy(event_id: str) -> dict[int, dict[str, list[dict[str, Any]]]]:
    """Build nested hierarchy: Event -> Day -> Track -> Session (with enriched Speaker details)."""
    sessions = get_sessions_by_event(event_id)
    with get_db_session() as db:
        speakers = {s.speaker_id: s for s in db.query(Speaker).all()}

    hierarchy: dict[int, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for sess in sessions:
        enriched_speakers = []
        for sid in sess["speaker_ids"]:
            sp = speakers.get(sid)
            if sp:
                enriched_speakers.append({
                    "speaker_id": sp.speaker_id,
                    "name": sp.name,
                    "title": sp.title,
                    "company": sp.company,
                    "rating": sp.past_event_rating,
                })
            else:
                # Graceful handling of missing speaker
                enriched_speakers.append({
                    "speaker_id": sid,
                    "name": "TBA (Speaker Pending)",
                    "title": "Guest Speaker",
                    "company": "N/A",
                    "rating": 0.0,
                })
        sess["speakers"] = enriched_speakers
        hierarchy[int(sess["day"])][sess["track"]].append(sess)

    return {day: dict(tracks) for day, tracks in sorted(hierarchy.items())}


def compute_event_metrics(event_id: str) -> dict[str, Any]:
    """Compute structural metrics: total sessions, total capacity, tracks count, keynote count, speaker diversity."""
    sessions = get_sessions_by_event(event_id)
    if not sessions:
        return {
            "event_id": event_id,
            "total_sessions": 0,
            "total_capacity": 0,
            "tracks_count": 0,
            "keynote_count": 0,
            "speaker_diversity": 0.0,
            "unique_speakers": 0,
        }

    tracks = {s["track"] for s in sessions}
    keynotes = sum(1 for s in sessions if s["session_type"] == "Keynote")
    total_cap = sum(int(s["capacity"]) for s in sessions)

    all_sp = []
    for s in sessions:
        all_sp.extend(s["speaker_ids"])
    unique_sp = set(all_sp)
    diversity = round(len(unique_sp) / max(1, len(all_sp)), 3)

    return {
        "event_id": event_id,
        "total_sessions": len(sessions),
        "total_capacity": total_cap,
        "tracks_count": len(tracks),
        "keynote_count": keynotes,
        "speaker_diversity": diversity,
        "unique_speakers": len(unique_sp),
    }


def schedule_session(
    event_id: str,
    title: str,
    abstract: str,
    track: str,
    session_type: str,
    day: int,
    start_time: str,
    end_time: str,
    room_id: str,
    expected_attendees: int,
    speaker_ids: list[str],
    topic_tags: list[str],
    actor: str = "Organizer",
) -> tuple[bool, str, dict[str, Any] | None]:
    """
    Validate and schedule a session enforcing:
      (a) no speaker double-booked in same time slot;
      (b) no room double-booked in same time slot;
      (c) valid session duration within slot;
      (d) room capacity >= expected attendees;
      plus missing speaker validation and cancelled event check.
    """
    try:
        start_m = _parse_hhmm(start_time)
        end_m = _parse_hhmm(end_time)
    except Exception:
        return False, "Invalid time format. Use HH:MM (e.g., 09:00).", None

    if start_m >= end_m or (end_m - start_m) > 240 or start_m < 7 * 60 or end_m > 21 * 60:
        return False, "Session duration must be within valid 07:00-21:00 slot (1-240 mins).", None

    if not speaker_ids:
        return False, "At least one valid speaker must be assigned.", None

    def _create():
        with get_db_session() as db:
            ev = db.query(Event).filter(Event.event_id == event_id).first()
            if not ev:
                return False, f"Event {event_id} not found.", None
            if ev.status == "Cancelled":
                return False, f"Cannot schedule session: Event {event_id} is Cancelled.", None

            ev_days = (datetime.strptime(ev.end_date, "%Y-%m-%d") - datetime.strptime(ev.start_date, "%Y-%m-%d")).days + 1
            if day < 1 or day > max(1, ev_days):
                return False, f"Day {day} is outside event duration (1-{ev_days}).", None

            venue = db.query(Venue).filter(Venue.venue_id == ev.venue_id).first()
            rooms = json.loads(venue.rooms) if venue else []
            room_obj = next((r for r in rooms if r["room_id"] == room_id), None)
            if not room_obj:
                return False, f"Room {room_id} does not belong to venue {ev.venue_id}.", None

            if int(room_obj["capacity"]) < int(expected_attendees):
                return (
                    False,
                    f"Room capacity ({room_obj['capacity']}) is below expected attendees ({expected_attendees}).",
                    None,
                )

            # Check speakers exist
            valid_speakers = {s.speaker_id for s in db.query(Speaker).filter(Speaker.speaker_id.in_(speaker_ids)).all()}
            missing_sp = [sp for sp in speaker_ids if sp not in valid_speakers]
            if missing_sp:
                return False, f"Missing speaker(s) not found in database: {', '.join(missing_sp)}.", None

            # Check conflicts on same event + day
            same_day_sessions = (
                db.query(EventSession)
                .filter(EventSession.event_id == event_id, EventSession.day == day)
                .all()
            )
            for existing in same_day_sessions:
                if _slots_overlap(start_time, end_time, existing.start_time, existing.end_time):
                    if existing.room_id == room_id:
                        return (
                            False,
                            f"Room conflict: {room_id} is already booked by {existing.session_id} ({existing.start_time}-{existing.end_time}).",
                            None,
                        )
                    ex_speakers = set(_safe_json_list(existing.speaker_ids))
                    overlap_sp = ex_speakers & set(speaker_ids)
                    if overlap_sp:
                        return (
                            False,
                            f"Speaker conflict: {', '.join(sorted(overlap_sp))} already booked in {existing.session_id} ({existing.start_time}-{existing.end_time}).",
                            None,
                        )

            count = db.query(EventSession).count()
            new_sid = f"SES-{count + 1:04d}"
            while db.query(EventSession).filter(EventSession.session_id == new_sid).first():
                count += 1
                new_sid = f"SES-{count + 1:04d}"

            new_sess = EventSession(
                session_id=new_sid,
                event_id=event_id,
                title=title.strip(),
                abstract=abstract.strip(),
                track=track,
                session_type=session_type,
                day=int(day),
                start_time=start_time,
                end_time=end_time,
                room_id=room_id,
                capacity=int(expected_attendees),
                speaker_ids=json.dumps(speaker_ids),
                topic_tags=json.dumps(topic_tags),
            )
            db.add(new_sess)
            log_audit("SCHEDULE_SESSION", actor, "Session", new_sid, "SUCCESS", f"Event={event_id}, Room={room_id}")
            return True, f"Session {new_sid} scheduled successfully.", _session_to_dict(new_sess)

    return with_db_retry(_create)


def create_event(
    name: str,
    event_type: str,
    event_format: str,
    start_date: str,
    end_date: str,
    venue_id: str,
    capacity: int,
    target_audience: str,
    standard_price: float,
    marketing_budget: float,
    status: str = "RegistrationOpen",
    actor: str = "Organizer",
) -> tuple[bool, str, dict[str, Any] | None]:
    """Create a new event with multi-tier pricing."""
    try:
        sd = datetime.strptime(start_date, "%Y-%m-%d")
        ed = datetime.strptime(end_date, "%Y-%m-%d")
        if ed < sd:
            return False, "End date cannot be earlier than start date.", None
    except ValueError:
        return False, "Invalid date format. Use YYYY-MM-DD.", None

    price_tiers = {
        "Early Bird": round(standard_price * 0.80, 2),
        "Standard": round(standard_price, 2),
        "VIP": round(standard_price * 1.50, 2),
        "Student": round(standard_price * 0.50, 2),
        "Speaker": 0.0,
        "Sponsor": 0.0,
    }

    def _create():
        with get_db_session() as db:
            venue = db.query(Venue).filter(Venue.venue_id == venue_id).first()
            if not venue:
                return False, f"Venue {venue_id} not found.", None
            if capacity > venue.capacity:
                return False, f"Event capacity ({capacity}) exceeds venue capacity ({venue.capacity}).", None

            cnt = db.query(Event).count() + 1
            eid = f"EVT-{cnt:03d}"
            while db.query(Event).filter(Event.event_id == eid).first():
                cnt += 1
                eid = f"EVT-{cnt:03d}"

            ev = Event(
                event_id=eid,
                name=name.strip(),
                type=event_type,
                format=event_format,
                start_date=start_date,
                end_date=end_date,
                venue_id=venue_id,
                capacity=int(capacity),
                target_audience=target_audience.strip(),
                price_tiers=json.dumps(price_tiers),
                marketing_budget=float(marketing_budget),
                status=status,
            )
            db.add(ev)
            log_audit("CREATE_EVENT", actor, "Event", eid, "SUCCESS", f"Name={name}")
            return True, f"Event {eid} created successfully.", {
                "event_id": eid,
                "name": ev.name,
                "status": ev.status,
                "price_tiers": price_tiers,
            }

    return with_db_retry(_create)


def _safe_json_list(val: str | list | None) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if not val:
        return []
    try:
        parsed = json.loads(val)
        return [str(x) for x in parsed] if isinstance(parsed, list) else [str(parsed)]
    except Exception:
        return [x.strip() for x in str(val).split(",") if x.strip()]


def _session_to_dict(r: EventSession) -> dict[str, Any]:
    return {
        "session_id": r.session_id,
        "event_id": r.event_id,
        "title": r.title,
        "abstract": r.abstract,
        "track": r.track,
        "session_type": r.session_type,
        "day": r.day,
        "start_time": r.start_time,
        "end_time": r.end_time,
        "room_id": r.room_id,
        "capacity": r.capacity,
        "speaker_ids": _safe_json_list(r.speaker_ids),
        "topic_tags": _safe_json_list(r.topic_tags),
    }

