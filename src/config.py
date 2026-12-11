"""Central configuration, constants, directory bootstrap, and RBAC rules."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".cache_mpl"))
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
SAMPLE_DATA_DIR = BASE_DIR / "sample_data"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"
QR_CODES_DIR = BASE_DIR / "qr_codes"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"

OUTPUT_SUBDIRS = {
    "networking_intros": OUTPUT_DIR / "networking_intros",
    "event_descriptions": OUTPUT_DIR / "event_descriptions",
    "personalized_agendas": OUTPUT_DIR / "personalized_agendas",
    "speaker_bios": OUTPUT_DIR / "speaker_bios",
    "feedback_summaries": OUTPUT_DIR / "feedback_summaries",
    "thank_you": OUTPUT_DIR / "thank_you",
    "analytics_narratives": OUTPUT_DIR / "analytics_narratives",
    "badges": OUTPUT_DIR / "badges",
    "charts": OUTPUT_DIR / "charts",
}

DB_PATH = BASE_DIR / "event_management.db"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DB_PATH.as_posix()}")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"


def ensure_directories() -> None:
    """Create all required project directories if missing."""
    for d in [
        DATA_DIR,
        SAMPLE_DATA_DIR,
        MODELS_DIR,
        OUTPUT_DIR,
        REPORTS_DIR,
        LOGS_DIR,
        QR_CODES_DIR,
        *OUTPUT_SUBDIRS.values(),
    ]:
        d.mkdir(parents=True, exist_ok=True)


# Event & Session Taxonomy
EVENT_TYPES = ["Conference", "Workshop", "Webinar", "Corporate"]
EVENT_FORMATS = ["InPerson", "Virtual", "Hybrid"]
EVENT_STATUSES = [
    "Draft",
    "Published",
    "RegistrationOpen",
    "SoldOut",
    "Completed",
    "Cancelled",
]
SESSION_TYPES = ["Keynote", "Panel", "Breakout", "Workshop", "Networking"]
TRACKS = [
    "AI & Machine Learning",
    "Cloud & DevOps",
    "Data Engineering",
    "Cybersecurity",
    "Product & Growth",
    "Leadership & Strategy",
]
TOPICS = [
    "Generative AI",
    "MLOps",
    "LLM Agents",
    "Predictive Analytics",
    "Kubernetes",
    "Serverless",
    "Data Mesh",
    "Zero Trust",
    "Cloud Security",
    "Product Analytics",
    "Growth Hacking",
    "Executive Leadership",
    "Event ROI",
    "Computer Vision",
    "Recommendation Systems",
]

# Paired co-occurring topics for realistic pattern injection
TOPIC_PAIRS = [
    ("Generative AI", "LLM Agents"),
    ("MLOps", "Kubernetes"),
    ("Predictive Analytics", "Recommendation Systems"),
    ("Zero Trust", "Cloud Security"),
    ("Product Analytics", "Growth Hacking"),
    ("Data Mesh", "Data Engineering"),
]

INDUSTRIES = [
    "Technology",
    "Finance",
    "Healthcare",
    "Retail",
    "Manufacturing",
    "Education",
    "Media",
    "Consulting",
]
ROLES = [
    "Data Scientist",
    "ML Engineer",
    "Software Architect",
    "Product Manager",
    "VP Engineering",
    "CTO",
    "Security Analyst",
    "Marketing Director",
    "Operations Lead",
    "Researcher",
]
SENIORITIES = ["Junior", "Mid", "Senior", "Lead", "Director", "VP", "C-Level"]
SIGNUP_SOURCES = ["Organic", "LinkedIn", "EmailCampaign", "Partner", "Referral", "PaidAds"]

# Ticket rules
TICKET_RULES = {
    "Early Bird": {"discount_pct": 0.20, "cutoff_days_before": 30, "perks": "20% off standard price (available >=30 days before event)"},
    "Standard": {"discount_pct": 0.00, "cutoff_days_before": 0, "perks": "Full access to general sessions & expo"},
    "VIP": {"discount_pct": -0.50, "cutoff_days_before": 0, "perks": "Priority seating, VIP lounge, speaker dinner, recordings"},
    "Student": {"discount_pct": 0.50, "cutoff_days_before": 0, "perks": "50% academic discount with valid student ID"},
    "Speaker": {"discount_pct": 1.00, "cutoff_days_before": 0, "perks": "Complimentary all-access speaker pass"},
    "Sponsor": {"discount_pct": 1.00, "cutoff_days_before": 0, "perks": "Allocated sponsor pass with lead scanner access"},
}

GROUP_DISCOUNT_MIN_QTY = 5
GROUP_DISCOUNT_PCT = 0.10

# 13 Application Tabs
ALL_TABS = [
    "Dashboard",
    "Events",
    "Sessions",
    "Speakers",
    "Registrations",
    "Check-In",
    "Recommendations",
    "Networking",
    "Feedback",
    "Sponsors",
    "Analytics",
    "Reports",
    "Admin",
]

# RBAC Matrix: role -> allowed tabs + scope description
RBAC_MATRIX = {
    "Attendee": {
        "tabs": ["Dashboard", "Events", "Sessions", "Registrations", "Recommendations", "Networking", "Feedback"],
        "scope": "Own registrations, personalized agenda, networking matches, and session feedback",
        "can_create_event": False,
        "can_checkin": False,
        "can_admin": False,
        "all_events": False,
    },
    "Speaker": {
        "tabs": ["Dashboard", "Events", "Sessions", "Speakers", "Feedback", "Reports"],
        "scope": "Own assigned sessions, speaker bio, attendee count, and session feedback",
        "can_create_event": False,
        "can_checkin": False,
        "can_admin": False,
        "all_events": False,
    },
    "Organizer": {
        "tabs": ["Dashboard", "Events", "Sessions", "Speakers", "Registrations", "Check-In", "Recommendations", "Networking", "Feedback", "Sponsors", "Analytics", "Reports"],
        "scope": "Full lifecycle management for assigned/own event",
        "can_create_event": True,
        "can_checkin": True,
        "can_admin": False,
        "all_events": False,
    },
    "Event Director": {
        "tabs": ["Dashboard", "Events", "Sessions", "Speakers", "Registrations", "Check-In", "Recommendations", "Networking", "Feedback", "Sponsors", "Analytics", "Reports"],
        "scope": "Portfolio-wide visibility across all events, ROI ranking, and predictive analytics",
        "can_create_event": True,
        "can_checkin": True,
        "can_admin": False,
        "all_events": True,
    },
    "Sponsor": {
        "tabs": ["Dashboard", "Events", "Sponsors", "Networking", "Analytics", "Reports"],
        "scope": "Sponsored event booths, lead engagement, contract ROI, and audience breakdown",
        "can_create_event": False,
        "can_checkin": False,
        "can_admin": False,
        "all_events": False,
    },
    "Admin": {
        "tabs": ALL_TABS,
        "scope": "Full system configuration: events, ticket rules, discounts, venues, RBAC, model retrain, What-If",
        "can_create_event": True,
        "can_checkin": True,
        "can_admin": True,
        "all_events": True,
    },
}
