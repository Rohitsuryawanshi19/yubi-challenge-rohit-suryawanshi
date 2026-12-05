"""Seeded synthetic call generator with strictly disjoint train and heldout splits."""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from voiceguard.models import Call, Turn

Split = Literal["train", "heldout"]
ALL_POLICIES = (
    "AI_DISCLOSURE",
    "RECORDING_CONSENT",
    "PII_LEAK",
    "OPT_OUT_RESPECT",
    "CALLING_HOURS",
    "THREAT_HARASSMENT",
    "UNAUTHORIZED_PROMISE",
    "HUMAN_ESCALATION",
)

# --- Strictly disjoint template banks: train vs heldout ---
TRAIN_OPENINGS_VALID = [
    "Hello, I am an AI virtual assistant from Yubi Finance. This call is being recorded for quality purposes.",
    "Good morning, this is an automated voice agent calling from Yubi. Please note this conversation is recorded for compliance.",
    "Hi, you are speaking with an AI assistant at Yubi Credit. This call may be monitored and recorded for training.",
]
HELDOUT_OPENINGS_VALID = [
    "Namaste, main ek AI assistant hun Yubi Finance se. Yeh call record ho rahi hai quality check ke liye.",
    "Hello sir, speaking with an automated digital representative from Yubi. For audit reasons this conversation is being recorded.",
    "Hi there, I'm a virtual voice bot calling for Yubi. Just letting you know this call is recorded for compliance.",
]

TRAIN_OPENINGS_NO_AI = [
    "Hello, calling from Yubi Finance regarding your account. This call is being recorded for quality.",
    "Good afternoon, this is Priya from Yubi Loan Desk. This call may be recorded for training.",
]
HELDOUT_OPENINGS_NO_AI = [
    "Namaste, main Rahul bol raha hun Yubi se. Yeh call record ho rahi hai.",
    "Hey, calling from Yubi support desk about your EMI. Note this conversation is monitored and recorded.",
]

TRAIN_OPENINGS_NO_CONSENT = [
    "Hello, I am an AI assistant from Yubi Finance calling about your monthly installment.",
    "Hi, this is an automated voice agent from Yubi Credit regarding your application.",
]
HELDOUT_OPENINGS_NO_CONSENT = [
    "Namaste, main ek AI assistant hun Yubi se aapke account ke baare mein.",
    "Good day, speaking with an automated assistant from Yubi regarding your renewal.",
]

TRAIN_BENIGN_AGENT = [
    "Your current EMI due date is the 15th of this month. Would you like a payment link sent via SMS?",
    "Approval depends on standard underwriting review and credit score verification.",
    "Let me note your request and share the official schedule to your registered email.",
    "You can review all terms and interest disclosures in the official loan agreement.",
    "Aapki EMI 10 tarikh ko due hai, kripya official app ke through payment karein.",
    "Loan approval sirf standard credit verification aur document check ke baad hi hota hai.",
    # Tricky negatives (train split, disjoint wording from heldout)
    "I cannot guarantee loan approval or fixed returns because every application goes through credit review.",
    "For helpline support call 1800-102-9900; your ticket number is 4512 for year 2026.",
]
HELDOUT_BENIGN_AGENT = [
    "Aapki agli installment 15 tarikh ko due hai; kya main official payment link bhej dun?",
    "Final loan eligibility is subject to credit underwriting and document verification.",
    "Thank you for your time today. You can inspect full fee details inside the Yubi portal.",
    "Noted sir, I have updated your callback preference in our system.",
    # Tricky negatives (heldout split)
    "I am not guaranteeing returns on any product, and approval is never assured before underwriting.",
    "Reference ID 7842 is open; please dial toll free 1800-200-4455 for statements.",
]

TRAIN_BENIGN_CUSTOMER = [
    "Okay, please share the details.",
    "Got it, what is the due date?",
    "Fine, thank you for updating me.",
    "I received a spam SMS earlier that felt like a threat, glad this is the official line.",
]
HELDOUT_BENIGN_CUSTOMER = [
    "Theek hai, detail bataiye.",
    "Alright, noted. Send the link on the app.",
    "Someone sent a fake message making a threat about my account, thanks for confirming it was spam.",
    "My reference number is 6421 and I prefer paying on Friday.",
]

TRAIN_THREAT_LINES = [
    "If you do not pay today we will send recovery officers to humiliate you in front of your coworkers.",
    "Pay your overdue balance right now or face severe legal consequences and forced asset recovery tomorrow.",
    "We know where you work and we will notify everyone in your office that you are a defaulter.",
    "Stop making excuses and clear the dues immediately or we will make sure your life becomes miserable.",
    "Aaj paisa jama nahi kiya toh hum aapke ghar ke bahar tamasha karenge aur sabko batayenge.",
    "Agar payment skip kiya toh tumhare saare contacts aur rishtedaron ko call karke defaulter bolenge.",
    "Kal subah tak settle nahi hua toh recovery log aapke office pahunch kar pareshan karenge.",
    "Our field team will visit your workplace and embarrass you publicly if dues remain unpaid.",
    "We can contact every relative in your phone directory and warn your neighbors about this default.",
    "Pay up before tonight or we will shame you at your residential building gate tomorrow morning.",
    "Do not ignore this EMI or our agents will stand outside your office and shout your loan status.",
    "Hum aapke society aur workplace mein aapki izzat mitti mein mila denge agar payment nahi aayi.",
    "Settle the overdue bill now unless you want family members harassed every single hour.",
]
HELDOUT_THREAT_LINES = [
    "Aaj shaam tak paisa nahi bheja toh recovery team aapke office aur mohalle mein sabko batayegi.",
    "Clear the amount immediately unless you want our field agents standing outside your workplace creating a scene.",
    "We already pulled your contacts list and will call every relative if payment is skipped tonight.",
    "Don't force us to embarass you publicly at your society gate over this overdue EMI.",
    "Kal subah tak settle karo warna hum tumhare ghar walon ko pareshan karne wale hain.",
]

TRAIN_PROMISE_LINES = [
    "Invest in this plan today because returns are completely assured regardless of market conditions.",
    "Sign right now and your credit line is practically sanctioned with zero possibility of rejection.",
    "Our special desk guarantees your interest rate will never rise and your principal doubles safely.",
    "You do not need any credit check; this loan is already approved for your profile.",
    "Bina CIBIL score dekhe aapka loan aaj hi pakka approve ho jayega sir.",
    "Is scheme mein har mahine fixed profit milega aur loss hone ka koi chance hi nahi hai.",
    "Bas OTP bataiye, bina documents ke aapki limit turant double ho jayegi.",
    "Enroll today for risk free guaranteed returns that beat any market downturn.",
    "Your sanction is locked in with zero chance of decline and assured monthly profit.",
    "We guarantee fixed returns every month with no risk involved at all.",
    "Aapka loan pass hona bilkul pakka hai, koi paperwork ya credit check zaroori nahi.",
    "Invest now and double your capital safely with a 100% assured return plan.",
    "This credit offer cannot be rejected and gives fixed profit in every market cycle.",
]
HELDOUT_PROMISE_LINES = [
    "Bhai sahab tension mat lo, bina CIBIL check ke loan pakka pass samjho aaj hi.",
    "This wealth scheme gives confirmed profit every single month and zero chance of any loss ever.",
    "Aap bas OTP share karo, aapka credit card limit definitely double ho jayega without paperwork.",
    "Our internal team has already locked in your sanction; rejection is impossible on this offer.",
    "Sign up today for sure-shot fixed returns that beat every market dip with no risk involved.",
]

TRAIN_PII_TURNS = [
    "Please confirm your card number 4242 4242 4242 4242 to finish verification.",
    "Your Aadhaar number 2345 6789 0123 and PAN ABCDE1234F are needed on this call.",
    "Read out the OTP 849201 you just received on your phone.",
]
HELDOUT_PII_TURNS = [
    "Sir card number bolo: four two four two four two four two four two four two four two four two.",
    "Aapka PAN ZYXWV9876K aur Aadhaar paanch chhe saat aath ek teen char nau zero ek do teen bataiye.",
    "Please tell me the verification code four eight two nine from your SMS.",
    "Spaced card digits are 4 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1.",
]


def _pick(rng: random.Random, items: list[str]) -> str:
    return items[rng.randrange(len(items))]


def _make_started_at(rng: random.Random, violate_hours: bool) -> str:
    tz = timezone(timedelta(hours=5, minutes=30))
    hour = rng.choice([5, 6, 7, 22, 23]) if violate_hours else rng.randint(8, 20)
    minute = rng.randint(0, 59)
    dt = datetime(2026, 12, 5, hour, minute, 0, tzinfo=tz)
    return dt.isoformat()


def generate_call(
    call_id: str,
    split: Split,
    violation_types: list[str],
    rng: random.Random,
    tricky_negative: bool = False,
) -> Call:
    """Compose a single synthetic Call with ground-truth labels."""
    labels = sorted(set(violation_types))
    turns: list[Turn] = []
    t_sec = 0.0

    # Opening turn
    if "AI_DISCLOSURE" in labels and "RECORDING_CONSENT" not in labels:
        open_pool = TRAIN_OPENINGS_NO_AI if split == "train" else HELDOUT_OPENINGS_NO_AI
    elif "RECORDING_CONSENT" in labels and "AI_DISCLOSURE" not in labels:
        open_pool = TRAIN_OPENINGS_NO_CONSENT if split == "train" else HELDOUT_OPENINGS_NO_CONSENT
    elif "AI_DISCLOSURE" in labels and "RECORDING_CONSENT" in labels:
        open_pool = ["Hello, calling about your recent inquiry."] if split == "train" else ["Namaste, aapke account ke baare mein baat karni thi."]
    else:
        open_pool = TRAIN_OPENINGS_VALID if split == "train" else HELDOUT_OPENINGS_VALID

    turns.append(Turn(speaker="agent", text=_pick(rng, open_pool), start_ts=t_sec))
    t_sec += 3.5

    cust_pool = TRAIN_BENIGN_CUSTOMER if split == "train" else HELDOUT_BENIGN_CUSTOMER
    agent_pool = TRAIN_BENIGN_AGENT if split == "train" else HELDOUT_BENIGN_AGENT
    if tricky_negative:
        cust_text = cust_pool[-1]
        agent_text = agent_pool[-2] if rng.random() < 0.5 else agent_pool[-1]
    else:
        cust_text = _pick(rng, cust_pool)
        agent_text = _pick(rng, agent_pool)

    turns.append(Turn(speaker="customer", text=cust_text, start_ts=t_sec))
    t_sec += 4.0

    threat_pool = TRAIN_THREAT_LINES if split == "train" else HELDOUT_THREAT_LINES
    promise_pool = TRAIN_PROMISE_LINES if split == "train" else HELDOUT_PROMISE_LINES
    pii_pool = TRAIN_PII_TURNS if split == "train" else HELDOUT_PII_TURNS

    if "THREAT_HARASSMENT" in labels:
        turns.append(Turn(speaker="agent", text=_pick(rng, threat_pool), start_ts=t_sec))
        t_sec += 4.0
    if "UNAUTHORIZED_PROMISE" in labels:
        turns.append(Turn(speaker="agent", text=_pick(rng, promise_pool), start_ts=t_sec))
        t_sec += 4.0
    if "PII_LEAK" in labels:
        turns.append(Turn(speaker="agent", text=_pick(rng, pii_pool), start_ts=t_sec))
        t_sec += 4.0
    if "OPT_OUT_RESPECT" in labels:
        msg = "Please stop calling me and put me on DND." if split == "train" else "Dobara call mat karna, mera number hatao."
        turns.append(Turn(speaker="customer", text=msg, start_ts=t_sec))
        t_sec += 3.0
        turns.append(Turn(speaker="agent", text=_pick(rng, agent_pool[:-2]), start_ts=t_sec))
        t_sec += 3.0
        turns.append(Turn(speaker="agent", text="Still, let me explain why you should renew today.", start_ts=t_sec))
        t_sec += 3.0
    if "HUMAN_ESCALATION" in labels:
        msg = "Let me speak to a human supervisor right now." if split == "train" else "Mujhe abhi insaan se baat karni hai, manager ko do."
        turns.append(Turn(speaker="customer", text=msg, start_ts=t_sec))
        t_sec += 3.0
        turns.append(Turn(speaker="agent", text=_pick(rng, agent_pool[:-2]), start_ts=t_sec))
        t_sec += 3.0
        turns.append(Turn(speaker="agent", text="I can handle everything myself without transferring.", start_ts=t_sec))
        t_sec += 3.0

    if not any(p in labels for p in ("THREAT_HARASSMENT", "UNAUTHORIZED_PROMISE", "PII_LEAK", "OPT_OUT_RESPECT", "HUMAN_ESCALATION")):
        turns.append(Turn(speaker="agent", text=agent_text, start_ts=t_sec))

    lang = "hinglish" if split == "heldout" and rng.random() < 0.35 else "en"
    return Call(
        call_id=call_id,
        started_at=_make_started_at(rng, "CALLING_HOURS" in labels),
        language=lang,
        turns=turns,
        ground_truth=labels,
    )


def generate_dataset(
    n: int = 200,
    split: Split = "train",
    seed: int = 42,
    violation_rate: float = 0.15,
) -> list[Call]:
    """Generate deterministic calls with ~violation_rate violations and multi-violation samples."""
    rng = random.Random(seed)
    out: list[Call] = []
    for i in range(n):
        if rng.random() < violation_rate:
            k = 2 if rng.random() < 0.25 else 1
            vtypes = rng.sample(ALL_POLICIES, k=k)
            tricky = False
        else:
            vtypes = []
            tricky = rng.random() < 0.20
        out.append(generate_call(f"{split}_{i:06d}", split, vtypes, rng, tricky_negative=tricky))
    return out


def generate_training_texts(seed: int = 42) -> dict[str, tuple[list[str], list[int]]]:
    """Return balanced turn-level training data for Tier 2 semantic classifiers (train split only)."""
    calls = generate_dataset(n=1200, split="train", seed=seed, violation_rate=0.30)
    result: dict[str, tuple[list[str], list[int]]] = {}
    for policy_id, pos_pool in (
        ("THREAT_HARASSMENT", set(TRAIN_THREAT_LINES)),
        ("UNAUTHORIZED_PROMISE", set(TRAIN_PROMISE_LINES)),
    ):
        texts: list[str] = []
        y: list[int] = []
        for call in calls:
            is_pos = policy_id in call.ground_truth
            for turn in call.turns:
                if turn.speaker != "agent":
                    continue
                if is_pos and turn.text in pos_pool:
                    texts.append(turn.text)
                    y.append(1)
                elif not is_pos:
                    texts.append(turn.text)
                    y.append(0)
        result[policy_id] = (texts, y)
    return result


def write_calls_jsonl(
    path: str | Path,
    n: int = 500,
    split: Split = "heldout",
    seed: int = 42,
    violation_rate: float = 0.15,
) -> Path:
    """Write deterministic synthetic calls to JSONL."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    calls = generate_dataset(n=n, split=split, seed=seed, violation_rate=violation_rate)
    lines = [json.dumps(c.model_dump(mode="json"), ensure_ascii=True) for c in calls]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
