"""SQLite database schema, SQLAlchemy ORM models, lock-safe session handling, and audit logging."""

from __future__ import annotations

import csv
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Generator, TypeVar

from sqlalchemy import (
    Boolean,
    Column,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
    text,
)
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from src.config import DATABASE_URL, LOGS_DIR, ensure_directories

Base = declarative_base()
T = TypeVar("T")


class Venue(Base):
    __tablename__ = "venues"
    venue_id = Column(String(32), primary_key=True)
    name = Column(String(200), nullable=False)
    city = Column(String(100), nullable=False)
    capacity = Column(Integer, nullable=False)
    rooms = Column(Text, nullable=False)  # JSON list of {room_id, name, capacity}


class Event(Base):
    __tablename__ = "events"
    event_id = Column(String(32), primary_key=True)
    name = Column(String(250), nullable=False)
    type = Column(String(50), nullable=False)
    format = Column(String(50), nullable=False)
    start_date = Column(String(32), nullable=False)
    end_date = Column(String(32), nullable=False)
    venue_id = Column(String(32), ForeignKey("venues.venue_id"), nullable=False)
    capacity = Column(Integer, nullable=False)
    target_audience = Column(String(250), nullable=False)
    price_tiers = Column(Text, nullable=False)  # JSON dict of prices
    marketing_budget = Column(Float, nullable=False)
    status = Column(String(50), nullable=False)


class Speaker(Base):
    __tablename__ = "speakers"
    speaker_id = Column(String(32), primary_key=True)
    name = Column(String(200), nullable=False)
    title = Column(String(200), nullable=False)
    company = Column(String(200), nullable=False)
    bio = Column(Text, nullable=False)
    expertise_tags = Column(Text, nullable=False)
    past_event_rating = Column(Float, nullable=False)
    past_sessions_count = Column(Integer, nullable=False)


class EventSession(Base):
    __tablename__ = "sessions"
    session_id = Column(String(32), primary_key=True)
    event_id = Column(String(32), ForeignKey("events.event_id"), nullable=False)
    title = Column(String(300), nullable=False)
    abstract = Column(Text, nullable=False)
    track = Column(String(100), nullable=False)
    session_type = Column(String(50), nullable=False)
    day = Column(Integer, nullable=False)
    start_time = Column(String(16), nullable=False)
    end_time = Column(String(16), nullable=False)
    room_id = Column(String(64), nullable=False)
    capacity = Column(Integer, nullable=False)
    speaker_ids = Column(Text, nullable=False)
    topic_tags = Column(Text, nullable=False)


class Attendee(Base):
    __tablename__ = "attendees"
    attendee_id = Column(String(32), primary_key=True)
    name = Column(String(200), nullable=False)
    email = Column(String(250), nullable=False, unique=True)
    company = Column(String(200), nullable=False)
    role = Column(String(100), nullable=False)
    industry = Column(String(100), nullable=False)
    seniority = Column(String(50), nullable=False)
    city = Column(String(100), nullable=False)
    interests = Column(Text, nullable=False)
    past_events_attended = Column(Integer, nullable=False)
    signup_source = Column(String(80), nullable=False)


class Registration(Base):
    __tablename__ = "registrations"
    reg_id = Column(String(32), primary_key=True)
    event_id = Column(String(32), ForeignKey("events.event_id"), nullable=False)
    attendee_id = Column(String(32), ForeignKey("attendees.attendee_id"), nullable=False)
    ticket_type = Column(String(50), nullable=False)
    ticket_price = Column(Float, nullable=False)
    discount_code = Column(String(64), nullable=True)
    registered_at = Column(String(40), nullable=False)
    status = Column(String(40), nullable=False)


class Ticket(Base):
    __tablename__ = "tickets"
    ticket_id = Column(String(32), primary_key=True)
    reg_id = Column(String(32), ForeignKey("registrations.reg_id"), nullable=False)
    qr_code = Column(String(128), nullable=False, unique=True)
    issued_at = Column(String(40), nullable=False)
    status = Column(String(40), nullable=False)


class CheckIn(Base):
    __tablename__ = "checkins"
    checkin_id = Column(String(32), primary_key=True)
    ticket_id = Column(String(32), ForeignKey("tickets.ticket_id"), nullable=False)
    reg_id = Column(String(32), ForeignKey("registrations.reg_id"), nullable=False)
    event_id = Column(String(32), ForeignKey("events.event_id"), nullable=False)
    session_id = Column(String(32), ForeignKey("sessions.session_id"), nullable=True)
    checked_in_at = Column(String(40), nullable=False)
    checked_in_by = Column(String(100), nullable=False)
    method = Column(String(20), nullable=False)


class Feedback(Base):
    __tablename__ = "feedback"
    feedback_id = Column(String(32), primary_key=True)
    event_id = Column(String(32), ForeignKey("events.event_id"), nullable=False)
    session_id = Column(String(32), ForeignKey("sessions.session_id"), nullable=True)
    attendee_id = Column(String(32), ForeignKey("attendees.attendee_id"), nullable=False)
    rating = Column(Integer, nullable=False)
    comment = Column(Text, nullable=False)
    submitted_at = Column(String(40), nullable=False)


class NetworkingMatch(Base):
    __tablename__ = "networking_matches"
    match_id = Column(String(32), primary_key=True)
    event_id = Column(String(32), ForeignKey("events.event_id"), nullable=False)
    attendee_a_id = Column(String(32), ForeignKey("attendees.attendee_id"), nullable=False)
    attendee_b_id = Column(String(32), ForeignKey("attendees.attendee_id"), nullable=False)
    match_score = Column(Float, nullable=False)
    was_accepted = Column(Boolean, nullable=False)
    met_in_person = Column(Boolean, nullable=False)


class Sponsor(Base):
    __tablename__ = "sponsors"
    sponsor_id = Column(String(32), primary_key=True)
    name = Column(String(200), nullable=False)
    tier = Column(String(50), nullable=False)
    industry = Column(String(100), nullable=False)
    event_id = Column(String(32), ForeignKey("events.event_id"), nullable=False)
    contract_value = Column(Float, nullable=False)


class DiscountCode(Base):
    __tablename__ = "discount_codes"
    code = Column(String(64), primary_key=True)
    discount_type = Column(String(20), nullable=False)  # percent / flat
    value = Column(Float, nullable=False)
    max_uses = Column(Integer, nullable=False)
    used_count = Column(Integer, nullable=False, default=0)
    expiry_date = Column(String(32), nullable=False)
    active = Column(Boolean, nullable=False, default=True)


class WaitlistEntry(Base):
    __tablename__ = "waitlist"
    waitlist_id = Column(String(32), primary_key=True)
    event_id = Column(String(32), ForeignKey("events.event_id"), nullable=False)
    session_id = Column(String(32), ForeignKey("sessions.session_id"), nullable=True)
    attendee_id = Column(String(32), ForeignKey("attendees.attendee_id"), nullable=False)
    ticket_type = Column(String(50), nullable=False)
    created_at = Column(String(40), nullable=False)
    status = Column(String(32), nullable=False)  # Waiting / Promoted / Cancelled


def get_engine(db_url: str = DATABASE_URL):
    """Create SQLAlchemy engine with WAL mode and busy timeout for SQLite concurrency."""
    connect_args = {"check_same_thread": False, "timeout": 30} if db_url.startswith("sqlite") else {}
    engine = create_engine(db_url, connect_args=connect_args, future=True)
    if db_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_conn, _connection_record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA busy_timeout=30000;")
            cursor.close()
    return engine


ENGINE = get_engine()
SessionLocal = sessionmaker(bind=ENGINE, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(engine=ENGINE) -> None:
    """Create all tables if they do not exist."""
    ensure_directories()
    Base.metadata.create_all(bind=engine)


@contextmanager
def get_db_session(engine=ENGINE) -> Generator[Session, None, None]:
    """Yield a transactional SQLAlchemy session with graceful rollback."""
    maker = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    session = maker()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def with_db_retry(fn: Callable[[], T], retries: int = 3, delay: float = 0.25) -> T:
    """Retry transient SQLite lock errors cleanly."""
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            return fn()
        except OperationalError as exc:
            last_err = exc
            if "locked" in str(exc).lower() and attempt < retries - 1:
                time.sleep(delay * (attempt + 1))
                continue
            raise
    assert last_err is not None
    raise last_err


def _append_csv_row(path: Path, fieldnames: list[str], row: dict[str, Any]) -> None:
    ensure_directories()
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def log_audit(
    action_type: str,
    actor: str,
    entity_type: str,
    entity_id: str,
    status: str = "SUCCESS",
    details: str = "",
) -> None:
    """Append an event to /logs/audit_log.csv."""
    fields = ["timestamp", "action_type", "actor", "entity_type", "entity_id", "status", "details"]
    _append_csv_row(
        LOGS_DIR / "audit_log.csv",
        fields,
        {
            "timestamp": datetime.utcnow().isoformat(timespec="seconds"),
            "action_type": action_type,
            "actor": actor,
            "entity_type": entity_type,
            "entity_id": entity_id,
            "status": status,
            "details": details,
        },
    )


def log_genai(
    task_type: str,
    entity_id: str,
    model_used: str,
    temperature: float,
    word_count: int,
    rubric_score: float,
    output_path: str,
    status: str = "SUCCESS",
) -> None:
    """Append a GenAI generation event to /logs/genai_log.csv."""
    fields = [
        "timestamp",
        "task_type",
        "entity_id",
        "model_used",
        "temperature",
        "word_count",
        "rubric_score",
        "output_path",
        "status",
    ]
    _append_csv_row(
        LOGS_DIR / "genai_log.csv",
        fields,
        {
            "timestamp": datetime.utcnow().isoformat(timespec="seconds"),
            "task_type": task_type,
            "entity_id": entity_id,
            "model_used": model_used,
            "temperature": temperature,
            "word_count": word_count,
            "rubric_score": round(rubric_score, 2),
            "output_path": output_path,
            "status": status,
        },
    )

