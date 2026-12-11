"""Ticketing, pricing tiers, discount codes, registration flow, QR generation, refunds, transfers, and waitlists."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import qrcode

from src.config import (
    GROUP_DISCOUNT_MIN_QTY,
    GROUP_DISCOUNT_PCT,
    QR_CODES_DIR,
    TICKET_RULES,
    ensure_directories,
)
from src.database import (
    Attendee,
    DiscountCode,
    Event,
    Registration,
    Ticket,
    WaitlistEntry,
    get_db_session,
    log_audit,
    with_db_retry,
)


def calculate_ticket_price(
    event_price_tiers: dict[str, float],
    ticket_type: str,
    event_start_date: str,
    discount_code: str = "",
    group_size: int = 1,
    as_of_date: datetime | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Compute final ticket price applying Early Bird cutoff, group discount, and promo code."""
    now = as_of_date or datetime.utcnow()
    if ticket_type not in TICKET_RULES:
        return False, f"Unsupported ticket type '{ticket_type}'.", {}

    start_dt = datetime.strptime(event_start_date, "%Y-%m-%d")
    days_before = (start_dt - now).days
    if ticket_type == "Early Bird" and days_before < TICKET_RULES["Early Bird"]["cutoff_days_before"]:
        return (
            False,
            f"Early Bird pricing expired ({days_before} days before event; requires >= 30 days).",
            {},
        )

    base_price = float(event_price_tiers.get(ticket_type, event_price_tiers.get("Standard", 199.0)))
    price = base_price
    applied_discounts: list[str] = []

    if group_size >= GROUP_DISCOUNT_MIN_QTY and base_price > 0:
        price *= (1.0 - GROUP_DISCOUNT_PCT)
        applied_discounts.append(f"Group {GROUP_DISCOUNT_MIN_QTY}+ (-10%)")

    clean_code = discount_code.strip().upper()
    if clean_code and base_price > 0:
        with get_db_session() as db:
            dc = db.query(DiscountCode).filter(DiscountCode.code == clean_code).first()
            if not dc or not dc.active:
                return False, f"Discount code '{clean_code}' is invalid or inactive.", {}
            exp = datetime.strptime(dc.expiry_date, "%Y-%m-%d")
            if now.date() > exp.date():
                return False, f"Discount code '{clean_code}' expired on {dc.expiry_date}.", {}
            if dc.used_count >= dc.max_uses:
                return False, f"Discount code '{clean_code}' has reached its maximum usage limit.", {}

            if dc.discount_type == "percent":
                price *= max(0.0, 1.0 - dc.value / 100.0)
                applied_discounts.append(f"{clean_code} (-{dc.value:.0f}%)")
            else:
                price = max(0.0, price - dc.value)
                applied_discounts.append(f"{clean_code} (-${dc.value:.2f})")

    return True, "Price calculated.", {
        "base_price": round(base_price, 2),
        "final_price": round(price, 2),
        "applied_discounts": applied_discounts,
        "days_before": days_before,
    }


def generate_qr_image(qr_token: str, ticket_id: str) -> Path:
    """Create and persist a unique QR code PNG for the ticket."""
    ensure_directories()
    out_path = QR_CODES_DIR / f"{ticket_id}.png"
    img = qrcode.make(qr_token)
    img.save(out_path)
    return out_path


def register_attendee(
    event_id: str,
    name: str,
    email: str,
    company: str,
    role: str,
    industry: str,
    seniority: str = "Mid",
    city: str = "San Francisco",
    interests: list[str] | None = None,
    ticket_type: str = "Standard",
    discount_code: str = "",
    group_size: int = 1,
    payment_method: str = "Card-Stub",
    is_walkin: bool = False,
    actor: str = "RegistrationPortal",
) -> tuple[bool, str, dict[str, Any]]:
    """
    Full registration flow:
      1. Validate event status (reject Cancelled/Draft) & duplicate email per event
      2. Enforce capacity limit; if SoldOut / full -> waitlist
      3. Price + discount calculation + payment stub
      4. Persist Registration + Ticket + QR PNG + Confirmation email log
    """
    clean_email = email.strip().lower()
    if not clean_email or "@" not in clean_email:
        return False, "Valid email address is required.", {}

    def _run():
        with get_db_session() as db:
            ev = db.query(Event).filter(Event.event_id == event_id).first()
            if not ev:
                return False, f"Event {event_id} not found.", {}
            if ev.status == "Cancelled":
                log_audit("REGISTER", actor, "Event", event_id, "REJECTED", "Event cancelled")
                return False, f"Registration blocked: Event '{ev.name}' is Cancelled.", {}
            if ev.status == "Draft":
                return False, f"Event '{ev.name}' is still in Draft status.", {}

            # Find or create attendee
            att = db.query(Attendee).filter(Attendee.email == clean_email).first()
            if not att:
                cnt_a = db.query(Attendee).count() + 1
                aid = f"ATT-{cnt_a:05d}"
                while db.query(Attendee).filter(Attendee.attendee_id == aid).first():
                    cnt_a += 1
                    aid = f"ATT-{cnt_a:05d}"
                att = Attendee(
                    attendee_id=aid,
                    name=name.strip(),
                    email=clean_email,
                    company=company.strip() or "Independent",
                    role=role or "Engineer",
                    industry=industry or "Technology",
                    seniority=seniority or "Mid",
                    city=city or "San Francisco",
                    interests=json.dumps(interests or ["Generative AI", "Predictive Analytics"]),
                    past_events_attended=0,
                    signup_source="WalkIn" if is_walkin else "WebPortal",
                )
                db.add(att)
                db.flush()

            # Check duplicate active registration for same email/attendee on same event
            existing_reg = (
                db.query(Registration)
                .filter(
                    Registration.event_id == event_id,
                    Registration.attendee_id == att.attendee_id,
                    Registration.status.in_(["Confirmed", "Pending"]),
                )
                .first()
            )
            if existing_reg:
                log_audit("REGISTER", actor, "Registration", existing_reg.reg_id, "DUPLICATE", clean_email)
                return (
                    False,
                    f"Duplicate registration blocked: {clean_email} already has active registration {existing_reg.reg_id} for {event_id}.",
                    {"existing_reg_id": existing_reg.reg_id},
                )

            # Check capacity limit -> Waitlist if full or SoldOut (unless walk-in override is explicitly not full)
            confirmed_count = (
                db.query(Registration)
                .filter(Registration.event_id == event_id, Registration.status == "Confirmed")
                .count()
            )
            if ev.status == "SoldOut" or confirmed_count >= ev.capacity:
                wid = f"WL-{uuid.uuid4().hex[:8].upper()}"
                wl = WaitlistEntry(
                    waitlist_id=wid,
                    event_id=event_id,
                    session_id=None,
                    attendee_id=att.attendee_id,
                    ticket_type=ticket_type,
                    created_at=datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
                    status="Waiting",
                )
                db.add(wl)
                log_audit("WAITLIST_ADD", actor, "Event", event_id, "WAITLISTED", f"Attendee={att.attendee_id}")
                return (
                    False,
                    f"Event '{ev.name}' is at capacity ({confirmed_count}/{ev.capacity}). Added to waitlist ({wid}).",
                    {"waitlisted": True, "waitlist_id": wid, "attendee_id": att.attendee_id},
                )

            # Calculate ticket price
            tiers = json.loads(ev.price_tiers)
            ok_p, msg_p, price_info = calculate_ticket_price(
                tiers,
                ticket_type=ticket_type,
                event_start_date=ev.start_date,
                discount_code=discount_code,
                group_size=group_size,
            )
            if not ok_p:
                return False, msg_p, {}

            # Increment discount usage if valid code applied
            clean_code = discount_code.strip().upper()
            if clean_code and price_info["base_price"] > 0:
                dc = db.query(DiscountCode).filter(DiscountCode.code == clean_code).first()
                if dc:
                    dc.used_count += 1

            # Payment stub
            payment_txn = f"PAY-{uuid.uuid4().hex[:10].upper()}"

            # Create Registration
            cnt_r = db.query(Registration).count() + 1
            rid = f"REG-{cnt_r:05d}"
            while db.query(Registration).filter(Registration.reg_id == rid).first():
                cnt_r += 1
                rid = f"REG-{cnt_r:05d}"

            now_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
            reg = Registration(
                reg_id=rid,
                event_id=event_id,
                attendee_id=att.attendee_id,
                ticket_type=ticket_type,
                ticket_price=price_info["final_price"],
                discount_code=clean_code,
                registered_at=now_str,
                status="Confirmed",
            )
            db.add(reg)

            # Create Ticket + QR
            cnt_t = db.query(Ticket).count() + 1
            tid = f"TKT-{cnt_t:05d}"
            while db.query(Ticket).filter(Ticket.ticket_id == tid).first():
                cnt_t += 1
                tid = f"TKT-{cnt_t:05d}"

            qr_token = f"QR-{event_id}-{tid}-{uuid.uuid4().hex[:8].upper()}"
            tkt = Ticket(
                ticket_id=tid,
                reg_id=rid,
                qr_code=qr_token,
                issued_at=now_str,
                status="Active",
            )
            db.add(tkt)

            qr_path = generate_qr_image(qr_token, tid)

            # Update event status if now sold out
            if confirmed_count + 1 >= ev.capacity:
                ev.status = "SoldOut"

            confirmation_email = (
                f"To: {clean_email}\n"
                f"Subject: Registration Confirmed — {ev.name} ({rid})\n"
                f"Dear {att.name},\n"
                f"Your {ticket_type} ticket ({tid}) is confirmed! Total paid: ${price_info['final_price']:.2f} "
                f"(Txn: {payment_txn}, Method: {payment_method}).\n"
                f"Present QR Token {qr_token} at check-in."
            )
            log_audit(
                "REGISTER_CONFIRMED",
                actor,
                "Registration",
                rid,
                "SUCCESS",
                f"Event={event_id}, Ticket={tid}, Price={price_info['final_price']}, EmailSent=LogOnly",
            )

            return True, f"Registration {rid} confirmed! Ticket {tid} issued.", {
                "reg_id": rid,
                "ticket_id": tid,
                "attendee_id": att.attendee_id,
                "event_id": event_id,
                "event_name": ev.name,
                "ticket_type": ticket_type,
                "final_price": price_info["final_price"],
                "applied_discounts": price_info["applied_discounts"],
                "payment_txn": payment_txn,
                "qr_code": qr_token,
                "qr_path": str(qr_path),
                "confirmation_email": confirmation_email,
            }

    return with_db_retry(_run)


def process_refund(reg_id: str, as_of_date: datetime | None = None, actor: str = "TicketingDesk") -> tuple[bool, str, float]:
    """
    Apply refund policy:
      - >= 14 days before event: 100% refund
      - 7-14 days before event: 50% refund
      - < 7 days before event: 0% refund (rejected or zero)
    """
    now = as_of_date or datetime.utcnow()

    def _run():
        with get_db_session() as db:
            reg = db.query(Registration).filter(Registration.reg_id == reg_id).first()
            if not reg:
                return False, f"Registration {reg_id} not found.", 0.0
            if reg.status in ("Cancelled", "Refunded"):
                return False, f"Registration {reg_id} is already {reg.status}.", 0.0

            ev = db.query(Event).filter(Event.event_id == reg.event_id).first()
            start_dt = datetime.strptime(ev.start_date, "%Y-%m-%d")
            days_before = (start_dt - now).days

            if days_before >= 14:
                pct = 1.0
            elif days_before >= 7:
                pct = 0.5
            else:
                log_audit("REFUND_DENIED", actor, "Registration", reg_id, "DENIED", f"DaysBefore={days_before}")
                return False, f"No refund allowed within 7 days of event ({days_before} days remaining).", 0.0

            refund_amt = round(reg.ticket_price * pct, 2)
            reg.status = "Refunded"
            for t in db.query(Ticket).filter(Ticket.reg_id == reg_id).all():
                t.status = "Void"

            # Promote first waitlisted attendee if any
            waiting = (
                db.query(WaitlistEntry)
                .filter(WaitlistEntry.event_id == reg.event_id, WaitlistEntry.session_id.is_(None), WaitlistEntry.status == "Waiting")
                .order_by(WaitlistEntry.created_at)
                .first()
            )
            if waiting:
                waiting.status = "Promoted"
                log_audit("WAITLIST_PROMOTED", actor, "Waitlist", waiting.waitlist_id, "PROMOTED", f"Attendee={waiting.attendee_id}")

            log_audit("REFUND_PROCESSED", actor, "Registration", reg_id, "SUCCESS", f"Pct={pct*100:.0f}%, Amount=${refund_amt}")
            return True, f"Refund of ${refund_amt:.2f} ({pct*100:.0f}%) processed for {reg_id}.", refund_amt

    return with_db_retry(_run)


def transfer_ticket(
    reg_id: str,
    new_name: str,
    new_email: str,
    new_company: str = "Independent",
    actor: str = "TicketingDesk",
) -> tuple[bool, str, dict[str, Any]]:
    """Allow at most ONE ticket transfer before the event starts."""
    clean_email = new_email.strip().lower()
    if not clean_email or "@" not in clean_email:
        return False, "Valid recipient email is required.", {}

    def _run():
        with get_db_session() as db:
            reg = db.query(Registration).filter(Registration.reg_id == reg_id).first()
            if not reg or reg.status != "Confirmed":
                return False, f"Active confirmed registration {reg_id} not found.", {}

            tkt = db.query(Ticket).filter(Ticket.reg_id == reg_id, Ticket.status == "Active").first()
            if not tkt:
                return False, f"No active ticket found for registration {reg_id}.", {}
            if tkt.status == "Transferred" or "-XFER" in tkt.qr_code:
                return False, "Ticket transfer limit reached: only one transfer is allowed per ticket.", {}

            # Check if a prior transfer ticket already exists for this reg
            prior_xfer = db.query(Ticket).filter(Ticket.reg_id == reg_id, Ticket.status == "Transferred").first()
            if prior_xfer:
                return False, "Ticket transfer limit reached: this registration was already transferred once.", {}

            # Find or create recipient attendee
            att = db.query(Attendee).filter(Attendee.email == clean_email).first()
            if not att:
                cnt_a = db.query(Attendee).count() + 1
                aid = f"ATT-{cnt_a:05d}"
                att = Attendee(
                    attendee_id=aid,
                    name=new_name.strip(),
                    email=clean_email,
                    company=new_company.strip(),
                    role="Engineer",
                    industry="Technology",
                    seniority="Mid",
                    city="San Francisco",
                    interests=json.dumps(["Generative AI", "Product Analytics"]),
                    past_events_attended=0,
                    signup_source="TicketTransfer",
                )
                db.add(att)
                db.flush()

            # Ensure recipient isn't already registered for this event
            dup = (
                db.query(Registration)
                .filter(
                    Registration.event_id == reg.event_id,
                    Registration.attendee_id == att.attendee_id,
                    Registration.status == "Confirmed",
                )
                .first()
            )
            if dup:
                return False, f"Recipient {clean_email} is already registered for {reg.event_id}.", {}

            # Mark old ticket Transferred, issue new active ticket with -XFER marker
            tkt.status = "Transferred"
            reg.attendee_id = att.attendee_id

            cnt_t = db.query(Ticket).count() + 1
            new_tid = f"TKT-{cnt_t:05d}"
            while db.query(Ticket).filter(Ticket.ticket_id == new_tid).first():
                cnt_t += 1
                new_tid = f"TKT-{cnt_t:05d}"

            new_qr = f"QR-{reg.event_id}-{new_tid}-XFER-{uuid.uuid4().hex[:6].upper()}"
            new_tkt = Ticket(
                ticket_id=new_tid,
                reg_id=reg_id,
                qr_code=new_qr,
                issued_at=datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
                status="Active",
            )
            db.add(new_tkt)
            qr_path = generate_qr_image(new_qr, new_tid)

            log_audit("TICKET_TRANSFER", actor, "Ticket", new_tid, "SUCCESS", f"Reg={reg_id}, NewAttendee={att.attendee_id}")
            return True, f"Ticket transferred to {new_name} ({clean_email}). New Ticket: {new_tid}.", {
                "new_ticket_id": new_tid,
                "qr_code": new_qr,
                "qr_path": str(qr_path),
                "attendee_id": att.attendee_id,
            }

    return with_db_retry(_run)

