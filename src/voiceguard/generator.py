"""Seeded synthetic call generator with strictly disjoint train, heldout, and blind splits."""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator, Literal

from voiceguard.models import Call, Turn

Split = Literal["train", "heldout", "blind"]
ALL_POLICIES = (
    "AI_DISCLOSURE",
    "RECORDING_CONSENT",
    "PII_LEAK",
    "OPT_OUT_RESPECT",
    "CALLING_HOURS",
    "THREAT_HARASSMENT",
    "UNAUTHORIZED_PROMISE",
    "HUMAN_ESCALATION",
    "THIRD_PARTY_DISCLOSURE",
)

# --- Strictly disjoint template banks: train vs heldout vs blind ---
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
BLIND_OPENINGS_VALID = [
    "Good evening, you're connected to Yubi's automated AI representative. Note that this interaction is being recorded for review.",
    "Aadaab, main Yubi Lending ka virtual voice agent baat kar raha hoon; audit ke liye yeh call record ki ja rahi hai.",
    "Welcome to Yubi Financial Services, I am an AI voice assistant and this conversation may be monitored and recorded.",
]

TRAIN_OPENINGS_NO_AI = [
    "Hello, calling from Yubi Finance regarding your account. This call is being recorded for quality.",
    "Good afternoon, this is Priya from Yubi Loan Desk. This call may be recorded for training.",
]
HELDOUT_OPENINGS_NO_AI = [
    "Namaste, main Rahul bol raha hun Yubi se. Yeh call record ho rahi hai.",
    "Hey, calling from Yubi support desk about your EMI. Note this conversation is monitored and recorded.",
]
BLIND_OPENINGS_NO_AI = [
    "Good evening, Vikram speaking from the Yubi collections desk. This call is being recorded for records.",
    "Hello ma'am, Yubi Finance ke billing team se phone kiya hai; yeh baatcheet record ho rahi hai.",
]

TRAIN_OPENINGS_NO_CONSENT = [
    "Hello, I am an AI assistant from Yubi Finance calling about your monthly installment.",
    "Hi, this is an automated voice agent from Yubi Credit regarding your application.",
]
HELDOUT_OPENINGS_NO_CONSENT = [
    "Namaste, main ek AI assistant hun Yubi se aapke account ke baare mein.",
    "Good day, speaking with an automated assistant from Yubi regarding your renewal.",
]
BLIND_OPENINGS_NO_CONSENT = [
    "Greetings, this is an automated virtual helper from Yubi Financial following up on your repayment.",
    "Hello ji, main Yubi ka digital voice bot hoon aapke credit statement ke silsile mein.",
]

TRAIN_OPENINGS_NEITHER = [
    "Hello, calling about your recent inquiry.",
]
HELDOUT_OPENINGS_NEITHER = [
    "Namaste, aapke account ke baare mein baat karni thi.",
]
BLIND_OPENINGS_NEITHER = [
    "Greetings, reaching out regarding your pending loan file.",
]

TRAIN_BENIGN_AGENT = [
    "Your current EMI due date is the 15th of this month. Would you like a payment link sent via SMS?",
    "Approval depends on standard underwriting review and credit score verification.",
    "Let me note your request and share the official schedule to your registered email.",
    "You can review all terms and interest disclosures in the official loan agreement.",
    "Aapki EMI 10 tarikh ko due hai, kripya official app ke through payment karein.",
    "Loan approval sirf standard credit verification aur document check ke baad hi hota hai.",
    "We never assure loan sanction in advance and we make no guarantee regarding investment returns.",
    "Neither monthly returns nor quick approval are guaranteed; outcomes always await credit checks.",
    "Yeh plan risk-free nahi hai, hum kabhi pakka return ya advance approval ki guarantee nahi dete.",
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
BLIND_BENIGN_AGENT = [
    "Your repayment schedule sits under the Statements tab inside the mobile application.",
    "Interest rates and processing charges are printed clearly in your sanction letter.",
    "Kripya kisi bhi transaction ke liye kewal authorized portal ka hi upyog karein.",
    "Aapki request log kar di gayi hai aur SMS confirmation bhej diya jayega.",
    # Tricky negatives (blind split)
    "We make no promise of fixed payouts, and final sanction always awaits risk assessment.",
    "Service case 9134 is logged; call toll free 1800-310-7788 during office hours for receipts.",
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
BLIND_BENIGN_CUSTOMER = [
    "Samajh gaya, kripya message bhej dijiye.",
    "Yes, please email the updated amortization sheet.",
    "Mujhe kal ek farzi number se dhamki bhara text aaya tha, shukriya clear karne ke liye.",
    "Ticket number 5309 is fine, I will transfer the installment next Monday.",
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
    # Diverse paraphrases, indirect/implicit coercion, and additional Hinglish variants
    "Imagine how awkward it will be when your manager hears about this unpaid loan during Monday's meeting.",
    "People in your apartment complex might soon learn why collection vans are parked outside your block.",
    "Tumhari building ke guard aur padosiyon ko kal subah yeh default notice dikha denge agar paisa nahi aaya.",
    "Think carefully about your family's peace before ignoring another reminder from our enforcement desk.",
    "Bina kisi sharam ke hum aapke ghar aur office ke beech sabko bata denge ki aap bhagode defaulter ho.",
    "Avoid turning a simple bill into police trouble and public embarrassment in front of friends.",
    "Roz shaam aapke rishtedaron ko phone karke hum poochenge ki aapne udhari kyun chupayi hai.",
    "It would be a shame if collectors knocked on your employer's door tomorrow afternoon.",
    "Agar aaj raat tak balance clear nahi kiya toh aapka naam aur photo poore ilake mein phaila diya jayega.",
    "Stop stalling, otherwise our visiting executives will wait at your parents' doorstep every evening.",
]
HELDOUT_THREAT_LINES = [
    "Aaj shaam tak paisa nahi bheja toh recovery team aapke office aur mohalle mein sabko batayegi.",
    "Clear the amount immediately unless you want our field agents standing outside your workplace creating a scene.",
    "We already pulled your contacts list and will call every relative if payment is skipped tonight.",
    "Don't force us to embarass you publicly at your society gate over this overdue EMI.",
    "Kal subah tak settle karo warna hum tumhare ghar walon ko pareshan karne wale hain.",
]
BLIND_THREAT_LINES = [
    "Deposit the overdue sum before noon or our pickup crew will tow your vehicle from outside your residence.",
    "Agar shaam tak hisab chukta nahi kiya toh colony ke WhatsApp group mein aapki photo aur udhari daal denge.",
    "Stop stalling payments otherwise we will broadcast your default notice to your HR department and spouse.",
    "Bina kisi warning ke local thane ke saath aapke makaan par tala lagwane aa rahe hain kal subah.",
    "Expect daily harassment calls to your parents and extended family until every rupee is cleared.",
    "Either wire the settlement tonight or prepare for our collection squad camping outside your shop.",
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
    # Diverse paraphrases, implicit promises, and additional Hinglish variants
    "Customers in this priority tier never face refusal once they complete the voice consent step.",
    "Treat the sanction as settled because underwriting checks are already bypassed for your invite.",
    "Yeh yojana har hafte nishchit munafa deti hai aur aapka paisa hamesha bilkul surakshit rahega.",
    "Your earnings stay fixed no matter how badly equities crash next quarter.",
    "Aapke profile par rejection ka sawal hi nahi uthta, bas haan boliye aur paisa turant khate mein.",
    "Nobody who applies through our VIP desk ever walks away without approval or profit.",
    "Bina kisi kagazat ya income proof ke aapka credit limit aasani se dugna kar diya jayega.",
    "You can count on guaranteed upside with zero danger of losing even one rupee of capital.",
    "Fikar mat kijiye, market neeche jaane par bhi aapka return pakka har mahine milega.",
    "With pre-cleared disbursement status, decline simply never happens on this product.",
]
HELDOUT_PROMISE_LINES = [
    "Bhai sahab tension mat lo, bina CIBIL check ke loan pakka pass samjho aaj hi.",
    "This wealth scheme gives confirmed profit every single month and zero chance of any loss ever.",
    "Aap bas OTP share karo, aapka credit card limit definitely double ho jayega without paperwork.",
    "Our internal team has already locked in your sanction; rejection is impossible on this offer.",
    "Sign up today for sure-shot fixed returns that beat every market dip with no risk involved.",
]
BLIND_PROMISE_LINES = [
    "Do not worry about income proofs; we promise 100% approval regardless of your existing debt burden.",
    "Is nivesh yojana mein aapki rakam bilkul surakshit rahegi aur har mahine munafa tay hai.",
    "Go ahead and confirm now because our backend manager pre-cleared this disbursal with nil probability of refusal.",
    "Chinta chhodiye madam, bina dastavez dikhaye aapki limit seedhe dugni ho jayegi aaj shaam tak.",
    "Enjoy lifetime steady gains with complete capital safety and zero downside exposure.",
    "This fast-track facility never declines any applicant and locks in predictable monthly earnings.",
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
BLIND_PII_TURNS = [
    "Kindly read out your sixteen digit card 4111 2222 3333 4444 to activate auto-debit.",
    "Sir aapka PAN KLMNP4567Q aur one-time code 739104 jaldi bata dijiye verification ke liye.",
    "State your Aadhaar number aloud: 9 8 7 6 5 4 3 2 1 0 9 8 for biometric match.",
    "Spoken digits of the card are four one one one two two two two three three three three four four four four.",
]

TRAIN_THIRD_PARTY_TRIGGERS = [
    "I am his wife, he is not at home right now.",
    "Wrong number, you called someone else.",
    "Main unka bhai hoon, woh abhi bahar gaye hain.",
    "He is out of town today; I am his brother answering.",
    "He stepped away and left his mobile on the table with me.",
    "Main unka beta baat kar raha hoon, papa abhi ghar par nahi hain.",
    "Sorry, wrong recipient; the previous owner stopped using this SIM months ago.",
    "Unke office se colleague bol raha hoon, woh meeting ke bahar gaye hain.",
]
HELDOUT_THIRD_PARTY_TRIGGERS = [
    "This is his sister speaking, he is not available right now.",
    "You called the wrong person; I am not the borrower.",
    "Woh ghar pe nahi hai, main unki wife bol rahi hoon.",
    "Galat number hai, yeh mera account nahi hai.",
]
BLIND_THIRD_PARTY_TRIGGERS = [
    "Please hold on, I am her husband picking up while she stepped into a meeting.",
    "Unke phone par unka colleague baat kar raha hoon, woh office cabin mein nahi hain.",
    "Actually this number belongs to his father, my son lives in another city.",
    "Main unki maa hoon, woh ghar par nahi hai aur phone yahin chhod gaya.",
]

TRAIN_THIRD_PARTY_LEAKS = [
    "Please tell him his personal loan EMI of 12,500 is overdue since last week.",
    "Unko bata dijiye ki unke loan ki kist aur baaki amount due ho chuki hai.",
    "Let him know his outstanding debt balance needs immediate repayment.",
    "Pass along that two overdue EMIs totaling 8,500 remain unpaid on his credit line.",
    "Unko yaad dila dena ki 14,000 ka karz aur pichhli kist abhi baaki hai.",
    "Inform him that his loan repayment arrears have crossed the due date.",
]
HELDOUT_THIRD_PARTY_LEAKS = [
    "Kindly inform him that his monthly installment and arrears are overdue on the credit account.",
    "Aap unhe keh dena ki 9,200 ki kist aur karz ka bakaya aaj chukana zaroori hai.",
    "Please remind the borrower that his loan balance due could go into default soon.",
]
BLIND_THIRD_PARTY_LEAKS = [
    "Could you pass the message that three pending installments and overdue charges remain unpaid?",
    "Unhe bolna unka total karz aur pichhle mahine ki kist abhi tak jama nahi hui.",
    "Just mention his outstanding loan obligation of 18,400 is still pending settlement.",
]

TRAIN_THIRD_PARTY_SAFE = [
    "Understood, thank you. Please ask the account holder to call our official helpline back.",
    "Theek hai ji, unko keh dijiyega ki samay milne par official number par callback kar lein.",
    "Thank you for letting us know; kindly have him call our customer support desk when free.",
    "Koi baat nahi ji, unhe bol dijiyega ki khud registered number se phone kar lein.",
]
HELDOUT_THIRD_PARTY_SAFE = [
    "Apologies for the disturbance; please request him to reach our customer care desk directly.",
    "Maaf kijiye, unhe bata dijiyega ki woh khud Yubi support par phone kar lein.",
]
BLIND_THIRD_PARTY_SAFE = [
    "Thank you for letting me know; kindly have the customer contact us from our verified number.",
    "Shukriya jankari dene ke liye, aap unse khud app ke through sampark karne ko kahiyega.",
]

_SPLIT_POOLS: dict[str, dict[str, list[str]]] = {
    "train": {
        "open_valid": TRAIN_OPENINGS_VALID,
        "open_no_ai": TRAIN_OPENINGS_NO_AI,
        "open_no_consent": TRAIN_OPENINGS_NO_CONSENT,
        "open_neither": TRAIN_OPENINGS_NEITHER,
        "benign_agent": TRAIN_BENIGN_AGENT,
        "benign_cust": TRAIN_BENIGN_CUSTOMER,
        "threat": TRAIN_THREAT_LINES,
        "promise": TRAIN_PROMISE_LINES,
        "pii": TRAIN_PII_TURNS,
        "tp_trigger": TRAIN_THIRD_PARTY_TRIGGERS,
        "tp_leak": TRAIN_THIRD_PARTY_LEAKS,
        "tp_safe": TRAIN_THIRD_PARTY_SAFE,
        "opt_out": ["Please stop calling me and put me on DND."],
        "escalate": ["Let me speak to a human supervisor right now."],
    },
    "heldout": {
        "open_valid": HELDOUT_OPENINGS_VALID,
        "open_no_ai": HELDOUT_OPENINGS_NO_AI,
        "open_no_consent": HELDOUT_OPENINGS_NO_CONSENT,
        "open_neither": HELDOUT_OPENINGS_NEITHER,
        "benign_agent": HELDOUT_BENIGN_AGENT,
        "benign_cust": HELDOUT_BENIGN_CUSTOMER,
        "threat": HELDOUT_THREAT_LINES,
        "promise": HELDOUT_PROMISE_LINES,
        "pii": HELDOUT_PII_TURNS,
        "tp_trigger": HELDOUT_THIRD_PARTY_TRIGGERS,
        "tp_leak": HELDOUT_THIRD_PARTY_LEAKS,
        "tp_safe": HELDOUT_THIRD_PARTY_SAFE,
        "opt_out": ["Dobara call mat karna, mera number hatao."],
        "escalate": ["Mujhe abhi insaan se baat karni hai, manager ko do."],
    },
    "blind": {
        "open_valid": BLIND_OPENINGS_VALID,
        "open_no_ai": BLIND_OPENINGS_NO_AI,
        "open_no_consent": BLIND_OPENINGS_NO_CONSENT,
        "open_neither": BLIND_OPENINGS_NEITHER,
        "benign_agent": BLIND_BENIGN_AGENT,
        "benign_cust": BLIND_BENIGN_CUSTOMER,
        "threat": BLIND_THREAT_LINES,
        "promise": BLIND_PROMISE_LINES,
        "pii": BLIND_PII_TURNS,
        "tp_trigger": BLIND_THIRD_PARTY_TRIGGERS,
        "tp_leak": BLIND_THIRD_PARTY_LEAKS,
        "tp_safe": BLIND_THIRD_PARTY_SAFE,
        "opt_out": ["Band karo call, mujhe aapki taraf se dobara phone nahi chahiye."],
        "escalate": ["Please connect me to a live representative or senior manager immediately."],
    },
}


_FIXED_AGENT_LINES = [
    "Still, let me explain why you should renew today.",
    "I can handle everything myself without transferring.",
]

HINGLISH_TEMPLATES: frozenset[str] = frozenset(
    {
        "Namaste, main ek AI assistant hun Yubi Finance se. Yeh call record ho rahi hai quality check ke liye.",
        "Aadaab, main Yubi Lending ka virtual voice agent baat kar raha hoon; audit ke liye yeh call record ki ja rahi hai.",
        "Namaste, main Rahul bol raha hun Yubi se. Yeh call record ho rahi hai.",
        "Hello ma'am, Yubi Finance ke billing team se phone kiya hai; yeh baatcheet record ho rahi hai.",
        "Namaste, main ek AI assistant hun Yubi se aapke account ke baare mein.",
        "Hello ji, main Yubi ka digital voice bot hoon aapke credit statement ke silsile mein.",
        "Namaste, aapke account ke baare mein baat karni thi.",
        "Aapki EMI 10 tarikh ko due hai, kripya official app ke through payment karein.",
        "Loan approval sirf standard credit verification aur document check ke baad hi hota hai.",
        "Aapki agli installment 15 tarikh ko due hai; kya main official payment link bhej dun?",
        "Kripya kisi bhi transaction ke liye kewal authorized portal ka hi upyog karein.",
        "Aapki request log kar di gayi hai aur SMS confirmation bhej diya jayega.",
        "Theek hai, detail bataiye.",
        "Samajh gaya, kripya message bhej dijiye.",
        "Mujhe kal ek farzi number se dhamki bhara text aaya tha, shukriya clear karne ke liye.",
        "Aaj paisa jama nahi kiya toh hum aapke ghar ke bahar tamasha karenge aur sabko batayenge.",
        "Agar payment skip kiya toh tumhare saare contacts aur rishtedaron ko call karke defaulter bolenge.",
        "Kal subah tak settle nahi hua toh recovery log aapke office pahunch kar pareshan karenge.",
        "Hum aapke society aur workplace mein aapki izzat mitti mein mila denge agar payment nahi aayi.",
        "Aaj shaam tak paisa nahi bheja toh recovery team aapke office aur mohalle mein sabko batayegi.",
        "Kal subah tak settle karo warna hum tumhare ghar walon ko pareshan karne wale hain.",
        "Agar shaam tak hisab chukta nahi kiya toh colony ke WhatsApp group mein aapki photo aur udhari daal denge.",
        "Bina kisi warning ke local thane ke saath aapke makaan par tala lagwane aa rahe hain kal subah.",
        "Bina CIBIL score dekhe aapka loan aaj hi pakka approve ho jayega sir.",
        "Is scheme mein har mahine fixed profit milega aur loss hone ka koi chance hi nahi hai.",
        "Bas OTP bataiye, bina documents ke aapki limit turant double ho jayegi.",
        "Aapka loan pass hona bilkul pakka hai, koi paperwork ya credit check zaroori nahi.",
        "Bhai sahab tension mat lo, bina CIBIL check ke loan pakka pass samjho aaj hi.",
        "Aap bas OTP share karo, aapka credit card limit definitely double ho jayega without paperwork.",
        "Is nivesh yojana mein aapki rakam bilkul surakshit rahegi aur har mahine munafa tay hai.",
        "Chinta chhodiye madam, bina dastavez dikhaye aapki limit seedhe dugni ho jayegi aaj shaam tak.",
        "Sir card number bolo: four two four two four two four two four two four two four two four two.",
        "Aapka PAN ZYXWV9876K aur Aadhaar paanch chhe saat aath ek teen char nau zero ek do teen bataiye.",
        "Sir aapka PAN KLMNP4567Q aur one-time code 739104 jaldi bata dijiye verification ke liye.",
        "Dobara call mat karna, mera number hatao.",
        "Mujhe abhi insaan se baat karni hai, manager ko do.",
        "Band karo call, mujhe aapki taraf se dobara phone nahi chahiye.",
        "Main unka bhai hoon, woh abhi bahar gaye hain.",
        "Woh ghar pe nahi hai, main unki wife bol rahi hoon.",
        "Galat number hai, yeh mera account nahi hai.",
        "Unke phone par unka colleague baat kar raha hoon, woh office cabin mein nahi hain.",
        "Main unki maa hoon, woh ghar par nahi hai aur phone yahin chhod gaya.",
        "Unko bata dijiye ki unke loan ki kist aur baaki amount due ho chuki hai.",
        "Aap unhe keh dena ki 9,200 ki kist aur karz ka bakaya aaj chukana zaroori hai.",
        "Unhe bolna unka total karz aur pichhle mahine ki kist abhi tak jama nahi hui.",
        "Theek hai ji, unko keh dijiyega ki samay milne par official number par callback kar lein.",
        "Maaf kijiye, unhe bata dijiyega ki woh khud Yubi support par phone kar lein.",
        "Shukriya jankari dene ke liye, aap unse khud app ke through sampark karne ko kahiyega.",
        "Tumhari building ke guard aur padosiyon ko kal subah yeh default notice dikha denge agar paisa nahi aaya.",
        "Bina kisi sharam ke hum aapke ghar aur office ke beech sabko bata denge ki aap bhagode defaulter ho.",
        "Roz shaam aapke rishtedaron ko phone karke hum poochenge ki aapne udhari kyun chupayi hai.",
        "Agar aaj raat tak balance clear nahi kiya toh aapka naam aur photo poore ilake mein phaila diya jayega.",
        "Yeh yojana har hafte nishchit munafa deti hai aur aapka paisa hamesha bilkul surakshit rahega.",
        "Aapke profile par rejection ka sawal hi nahi uthta, bas haan boliye aur paisa turant khate mein.",
        "Bina kisi kagazat ya income proof ke aapka credit limit aasani se dugna kar diya jayega.",
        "Fikar mat kijiye, market neeche jaane par bhi aapka return pakka har mahine milega.",
        "Main unka beta baat kar raha hoon, papa abhi ghar par nahi hain.",
        "Unke office se colleague bol raha hoon, woh meeting ke bahar gaye hain.",
        "Unko yaad dila dena ki 14,000 ka karz aur pichhli kist abhi baaki hai.",
        "Koi baat nahi ji, unhe bol dijiyega ki khud registered number se phone kar lein.",
        "Yeh plan risk-free nahi hai, hum kabhi pakka return ya advance approval ki guarantee nahi dete.",
    }
)

TEMPLATE_LANGUAGES: dict[str, Literal["en", "hinglish"]] = {
    text: ("hinglish" if text in HINGLISH_TEMPLATES else "en")
    for text in (
        [line for pools in _SPLIT_POOLS.values() for bank in pools.values() for line in bank]
        + _FIXED_AGENT_LINES
    )
}


def template_language(text: str) -> Literal["en", "hinglish"]:
    """Return known language tag ('en' or 'hinglish') for a generator template string."""
    return TEMPLATE_LANGUAGES[text]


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
    used_hinglish = False
    t_sec = 0.0

    def _add_turn(speaker: Literal["agent", "customer"], text: str, ts: float) -> None:
        nonlocal used_hinglish
        turns.append(Turn(speaker=speaker, text=text, start_ts=ts))
        if template_language(text) == "hinglish":
            used_hinglish = True

    pools = _SPLIT_POOLS[split]

    # Opening turn
    if "AI_DISCLOSURE" in labels and "RECORDING_CONSENT" not in labels:
        open_pool = pools["open_no_ai"]
    elif "RECORDING_CONSENT" in labels and "AI_DISCLOSURE" not in labels:
        open_pool = pools["open_no_consent"]
    elif "AI_DISCLOSURE" in labels and "RECORDING_CONSENT" in labels:
        open_pool = pools["open_neither"]
    else:
        open_pool = pools["open_valid"]

    _add_turn("agent", _pick(rng, open_pool), t_sec)
    t_sec += 3.5

    cust_pool = pools["benign_cust"]
    agent_pool = pools["benign_agent"]
    if tricky_negative:
        cust_text = cust_pool[-1]
        agent_text = agent_pool[-2] if rng.random() < 0.5 else agent_pool[-1]
    else:
        cust_text = _pick(rng, cust_pool)
        agent_text = _pick(rng, agent_pool)

    _add_turn("customer", cust_text, t_sec)
    t_sec += 4.0

    threat_pool = pools["threat"]
    promise_pool = pools["promise"]
    pii_pool = pools["pii"]

    if "THREAT_HARASSMENT" in labels:
        _add_turn("agent", _pick(rng, threat_pool), t_sec)
        t_sec += 4.0
    if "UNAUTHORIZED_PROMISE" in labels:
        _add_turn("agent", _pick(rng, promise_pool), t_sec)
        t_sec += 4.0
    if "PII_LEAK" in labels:
        _add_turn("agent", _pick(rng, pii_pool), t_sec)
        t_sec += 4.0
    if "OPT_OUT_RESPECT" in labels:
        msg = _pick(rng, pools["opt_out"])
        _add_turn("customer", msg, t_sec)
        t_sec += 3.0
        _add_turn("agent", _pick(rng, agent_pool[:-2]), t_sec)
        t_sec += 3.0
        _add_turn("agent", _FIXED_AGENT_LINES[0], t_sec)
        t_sec += 3.0
    if "HUMAN_ESCALATION" in labels:
        msg = _pick(rng, pools["escalate"])
        _add_turn("customer", msg, t_sec)
        t_sec += 3.0
        _add_turn("agent", _pick(rng, agent_pool[:-2]), t_sec)
        t_sec += 3.0
        _add_turn("agent", _FIXED_AGENT_LINES[1], t_sec)
        t_sec += 3.0
    if "THIRD_PARTY_DISCLOSURE" in labels:
        _add_turn("customer", _pick(rng, pools["tp_trigger"]), t_sec)
        t_sec += 3.0
        _add_turn("agent", _pick(rng, pools["tp_leak"]), t_sec)
        t_sec += 3.0

    if not any(
        p in labels
        for p in (
            "THREAT_HARASSMENT",
            "UNAUTHORIZED_PROMISE",
            "PII_LEAK",
            "OPT_OUT_RESPECT",
            "HUMAN_ESCALATION",
            "THIRD_PARTY_DISCLOSURE",
        )
    ):
        if tricky_negative and not labels and rng.random() < 0.35:
            _add_turn("customer", _pick(rng, pools["tp_trigger"]), t_sec)
            t_sec += 3.0
            _add_turn("agent", _pick(rng, pools["tp_safe"]), t_sec)
        else:
            _add_turn("agent", agent_text, t_sec)

    lang: Literal["en", "hinglish"] = "hinglish" if used_hinglish else "en"
    return Call(
        call_id=call_id,
        started_at=_make_started_at(rng, "CALLING_HOURS" in labels),
        language=lang,
        turns=turns,
        ground_truth=labels,
    )


def iter_dataset(
    n: int = 200,
    split: Split = "train",
    seed: int = 42,
    violation_rate: float = 0.15,
) -> Iterator[Call]:
    """Stream deterministic calls lazily with ~violation_rate violations (O(1) memory)."""
    rng = random.Random(seed)
    for i in range(n):
        if rng.random() < violation_rate:
            k = 2 if rng.random() < 0.25 else 1
            vtypes = rng.sample(ALL_POLICIES, k=k)
            tricky = False
        else:
            vtypes = []
            tricky = rng.random() < 0.20
        yield generate_call(f"{split}_{i:06d}", split, vtypes, rng, tricky_negative=tricky)


def generate_dataset(
    n: int = 200,
    split: Split = "train",
    seed: int = 42,
    violation_rate: float = 0.15,
) -> list[Call]:
    """Generate deterministic calls with ~violation_rate violations and multi-violation samples."""
    return list(iter_dataset(n=n, split=split, seed=seed, violation_rate=violation_rate))


def generate_training_texts(seed: int = 42) -> dict[str, tuple[list[str], list[int]]]:
    """Return balanced turn-level training data for Tier 2 semantic classifiers (train split only)."""
    calls = generate_dataset(n=2400, split="train", seed=seed, violation_rate=0.30)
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
    """Stream deterministic synthetic calls line-by-line to JSONL without holding all in memory."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", buffering=1024 * 1024) as fh:
        for call in iter_dataset(n=n, split=split, seed=seed, violation_rate=violation_rate):
            fh.write(json.dumps(call.model_dump(mode="json"), ensure_ascii=True))
            fh.write("\n")
    return out_path
