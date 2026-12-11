# EventSphere AI — AI-Powered Event Management & Registration System

An end-to-end **AI-Powered Event Management & Registration System** for conferences, workshops, webinars, and corporate events. Built with **Python, Streamlit, SQLite/SQLAlchemy, XGBoost, SHAP, Scikit-Learn SVD/TF-IDF, LangChain (`ChatOpenAI`), Plotly, ReportLab, and QR/Badge Imaging**.

---

## 1. Setup Instructions

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
copy .env.example .env
# Optional: set OPENAI_API_KEY in .env (deterministic local grounded synthesizer activates automatically if omitted or rate-limited)

# 4. Generate datasets (11 CSVs + SQLite DB), train ML models, evaluate recommenders, and generate charts
python -c "from src.data_generator import generate_all_datasets; generate_all_datasets()"
python scripts/run_pipeline.py
python scripts/generate_diagrams.py

# 5. Launch Streamlit Workspace
streamlit run app.py

# 6. Run automated evaluation & edge-case test suite
pytest -v
```

---

## 2. Project Structure

```text
├── app.py                     # Streamlit 13-tab + Live Simulator + RBAC workspace
├── requirements.txt           # Pinned Python dependencies
├── .env.example               # Environment variable template
├── event_management.db        # SQLite database (WAL mode, FK-enforced)
├── src/
│   ├── config.py              # Paths, taxonomy, ticket rules, RBAC matrix
│   ├── database.py            # SQLAlchemy ORM models, lock-retry, audit & genai logging
│   ├── data_generator.py      # 11 synthetic CSV datasets (exact counts & injected patterns)
│   ├── event_engine.py        # Multi-day hierarchy & conflict-free session scheduler
│   ├── ticketing.py           # 6 ticket types, discounts, QR codes, refunds, transfers, waitlist
│   ├── checkin.py             # QR decoding (pyzbar/OpenCV), lookup, walk-in, badge print, capacity tracker
│   ├── ml_models.py           # XGBoost No-Show Classifier + SHAP + Session Popularity Predictor
│   ├── recommenders.py        # Hybrid Session Recommender (0.6 Content + 0.4 SVD) & Networking Matchmaker
│   ├── genai_service.py       # 7 GenAI workflows via LangChain ChatOpenAI + rubric evaluator + PDF export
│   ├── roi_simulator.py       # Event/Channel/Ticket ROI engine & What-If scenario simulator
│   └── ui_theme.py            # SaaS light indigo-purple Streamlit theme
├── data/                      # Full 11 CSV datasets (events=100 ... tickets=50,000)
├── sample_data/               # Compact 200-row sample CSVs for lightweight distribution
├── models/                    # Persisted joblib XGBoost models
├── output/                    # Predictions, recommendations, ROI CSV, GenAI markdown/PDFs, badges, charts
├── logs/                      # audit_log.csv and genai_log.csv
├── qr_codes/                  # Generated ticket QR PNGs
├── reports/                   # Final 30-40 page Project Report (PDF & DOCX)
└── tests/                     # Automated pytest evaluation & edge-case suite
```

---

## 3. Event Schema & Hierarchy

The system enforces a strict 5-level relational hierarchy:

`Event -> Day -> Track -> Session -> Speaker`

- **Events** (`events.csv` / `events`): `event_id, name, type, format, start_date, end_date, venue_id (FK), capacity, target_audience, price_tiers, marketing_budget, status`
- **Scheduling Invariants Enforced by `src/event_engine.py`**:
  1. **No Speaker Double-Booking**: A speaker cannot appear in overlapping `[start_time, end_time]` slots on the same `(event_id, day)`.
  2. **No Room Double-Booking**: A room cannot host overlapping sessions on the same `(event_id, day)`.
  3. **Valid Slot Window**: `07:00 <= start_time < end_time <= 21:00`, duration 1–240 minutes, within event day bounds.
  4. **Room Capacity Guard**: `room.capacity >= expected_attendees`.
- **Core API**: `get_sessions_by_event()`, `get_sessions_by_track()`, `get_speaker_schedule()`, `get_event_hierarchy()`, `compute_event_metrics()`.

---

## 4. Session Taxonomy

| Dimension | Allowed Values |
|---|---|
| **Event Types** | `Conference`, `Workshop`, `Webinar`, `Corporate` |
| **Event Formats** | `InPerson`, `Virtual`, `Hybrid` |
| **Event Statuses** | `Draft`, `Published`, `RegistrationOpen`, `SoldOut`, `Completed`, `Cancelled` |
| **Session Types** | `Keynote`, `Panel`, `Breakout`, `Workshop`, `Networking` |
| **Tracks** | `AI & Machine Learning`, `Cloud & DevOps`, `Data Engineering`, `Cybersecurity`, `Product & Growth`, `Leadership & Strategy` |
| **Topic Tags** | 15 technical/strategy tags with realistic co-occurring pairs (e.g., `Generative AI` + `LLM Agents`, `MLOps` + `Kubernetes`) |

---

## 5. Ticket Rules & Lifecycle Policies

| Ticket Type | Pricing Rule | Perks & Eligibility |
|---|---|---|
| **Early Bird** | 20% off Standard | Valid only `>= 30 days` before `start_date` |
| **Standard** | 100% base tier price | General sessions & expo access |
| **VIP** | +50% over Standard | Priority seating, VIP lounge, speaker dinner, recordings |
| **Student** | 50% off Standard | Academic discount |
| **Speaker** | Free ($0) | Complimentary all-access speaker pass |
| **Sponsor** | Free ($0) | Allocated sponsor pass with lead scanner access |

- **Group Bookings**: `5+` registrations receive an automatic **10% discount**.
- **Discount Codes**: Supports percentage (`SAVE15`, `EARLY20`, `PARTNER10`) and flat (`VIP25`) codes with expiry date and `max_uses` validation.
- **Refund Policy**: `>= 14 days` before event = **100% refund**; `7–14 days` = **50% refund**; `< 7 days` = **0% (no refund)**. Auto-promotes waitlisted attendees.
- **Ticket Transfer**: Allowed **once** per registration before the event; issues a new QR token (`-XFER-`) and voids the original ticket.
- **Guards**: Blocks duplicate active registrations per `(email, event_id)`, blocks `Cancelled`/`Draft` events, and auto-waitlists when capacity is full or `SoldOut`.

---

## 6. Role-Based Access Control (RBAC) Matrix

| Role | Permitted Tabs | Scope & Permissions |
|---|---|---|
| **Attendee** | `Dashboard, Events, Sessions, Registrations, Recommendations, Networking, Feedback` | Own registrations, personalized agenda, networking matches, feedback |
| **Speaker** | `Dashboard, Events, Sessions, Speakers, Feedback, Reports` | Own assigned sessions, speaker bio studio, session feedback |
| **Organizer** | `12 Tabs` (all except `Admin`) | Full lifecycle management for assigned event, check-in kiosk, event creation |
| **Event Director** | `12 Tabs` (all except `Admin`) | Portfolio-wide visibility across all 100 events, ROI rankings, analytics |
| **Sponsor** | `Dashboard, Events, Sponsors, Networking, Analytics, Reports` | Sponsored booths, lead engagement, contract ROI |
| **Admin** | `All 13 Tabs` | Full system config, ticket rules, discount codes, RBAC, model retrain, logs |

---

## 7. Data Schema (11 CSV Tables)

| File | Rows | Key Columns |
|---|---|---|
| `events.csv` | 100 | `event_id, name, type, format, start_date, end_date, venue_id, capacity, target_audience, price_tiers, marketing_budget, status` |
| `sessions.csv` | 1,000 | `session_id, event_id, title, abstract, track, session_type, day, start_time, end_time, room_id, capacity, speaker_ids, topic_tags` |
| `speakers.csv` | 300 | `speaker_id, name, title, company, bio, expertise_tags, past_event_rating, past_sessions_count` |
| `attendees.csv` | 10,000 | `attendee_id, name, email, company, role, industry, seniority, city, interests, past_events_attended, signup_source` |
| `registrations.csv` | 30,000 | `reg_id, event_id, attendee_id, ticket_type, ticket_price, discount_code, registered_at, status` |
| `tickets.csv` | 50,000 | `ticket_id, reg_id, qr_code, issued_at, status` |
| `checkins.csv` | 40,000 | `checkin_id, ticket_id, reg_id, event_id, session_id, checked_in_at, checked_in_by, method` |
| `feedback.csv` | 25,000 | `feedback_id, event_id, session_id, attendee_id, rating, comment, submitted_at` |
| `networking_matches.csv` | 20,000 | `match_id, event_id, attendee_a_id, attendee_b_id, match_score, was_accepted, met_in_person` |
| `sponsors.csv` | 100 | `sponsor_id, name, tier, industry, event_id, contract_value` |
| `venues.csv` | 30 | `venue_id, name, city, capacity, rooms` |

