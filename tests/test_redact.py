"""Tests for PII detection, Luhn filtering, Unicode/homoglyph & Hinglish spoken digits."""

from __future__ import annotations

from voiceguard.models import Call, Turn
from voiceguard.redact import has_pii, is_luhn_valid, redact_call, redact_text


def test_luhn_validation_reduces_false_positives() -> None:
    assert is_luhn_valid("4242424242424242")
    assert is_luhn_valid("4111111111111111")
    assert not is_luhn_valid("1234567890123456")

    red_valid = redact_text("Card 4242-4242-4242-4242 verified.")
    assert "[CARD]" in red_valid
    assert not has_pii(red_valid)

    # Non-Luhn 16-digit ID should not be falsely tagged as [CARD].
    non_card = "Batch ref 1234-5678-9012-3456 processed."
    assert "[CARD]" not in redact_text(non_card)


def test_contiguous_and_separated_pii_tokens() -> None:
    cases = [
        ("Card 4242424242424242 active.", "[CARD]"),
        ("Aadhaar 234567890123 ok.", "[AADHAAR]"),
        ("Aadhaar 2345 6789 0123 ok.", "[AADHAAR]"),
        ("PAN ABCDE1234F matched.", "[PAN]"),
        ("Your OTP is 849201 now.", "[OTP]"),
        ("Call customer 9876543210 or 98765-43210.", "[PHONE]"),
    ]
    for raw, token in cases:
        assert has_pii(raw)
        red = redact_text(raw)
        assert token in red
        assert not has_pii(red)


def test_spoken_english_and_hinglish_digits() -> None:
    spoken_card = "Card is four two four two four two four two four two four two four two four two."
    red_card = redact_text(spoken_card)
    assert "[CARD]" in red_card
    assert not has_pii(red_card)

    hinglish_aadhaar = "Aadhaar ek do teen char paanch chhe saat aath nau zero ek do hai."
    red_aadhaar = redact_text(hinglish_aadhaar)
    assert "[AADHAAR]" in red_aadhaar
    assert not has_pii(red_aadhaar)

    spoken_otp = "My OTP is four eight two nine."
    red_otp = redact_text(spoken_otp)
    assert "[OTP]" in red_otp
    assert not has_pii(red_otp)


def test_unicode_and_fullwidth_digits() -> None:
    fullwidth_card = "Card ４２４２ ４２４２ ４２４２ ４２４２ confirmed."
    devanagari_aadhaar = "Aadhaar २३४५ ६७८९ ०१२३ verified."
    for raw, token in ((fullwidth_card, "[CARD]"), (devanagari_aadhaar, "[AADHAAR]")):
        assert has_pii(raw)
        red = redact_text(raw)
        assert token in red
        assert not has_pii(red)


def test_clean_prose_and_helpline_not_flagged() -> None:
    text = "Do you want two options? Ticket 4510 for 2026: dial toll free 1800-102-9900."
    assert redact_text(text) == text
    assert not has_pii(text)


def test_redact_call_cleans_all_turns() -> None:
    call = Call(
        call_id="c_pii",
        started_at="2026-12-05T12:00:00+05:30",
        language="en",
        turns=[Turn(speaker="agent", text="PAN ABCDE1234F and card 4242 4242 4242 4242.", start_ts=0.0)],
    )
    red = redact_call(call)
    assert not has_pii(red.turns[0].text)


def test_devanagari_digits_and_spoken_digits() -> None:
    cases = [
        ("कार्ड ४२४२ ४२४२ ४२४२ ४२४२ कन्फर्म करें", "[CARD]"),
        ("ओटीपी ८४९२०१ बताइए", "[OTP]"),
        ("आधार २३४५ ६७८९ ०१२३ नोट करें", "[AADHAAR]"),
        ("आधार एक दो तीन चार पांच छह सात आठ नौ शून्य एक दो है", "[AADHAAR]"),
    ]
    for raw, token in cases:
        assert has_pii(raw), f"Expected PII in: {raw}"
        red = redact_text(raw)
        assert token in red
        assert not has_pii(red)
