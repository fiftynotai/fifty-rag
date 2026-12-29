"""detect_lang tests — the Arabic-script-present heuristic with English default."""

from __future__ import annotations

from fifty_rag.retrieve.lang import detect_lang


def test_arabic_query_detected_as_ar() -> None:
    assert detect_lang("ما هي سياسة الإجازات؟") == "ar"


def test_english_query_detected_as_en() -> None:
    assert detect_lang("What is the leave guide?") == "en"


def test_mixed_script_detected_as_ar() -> None:
    """Any Arabic-script character present routes to 'ar', even amid Latin text."""
    assert detect_lang("leave guide سياسة") == "ar"


def test_empty_string_defaults_to_en() -> None:
    assert detect_lang("") == "en"


def test_digits_and_punctuation_default_to_en() -> None:
    assert detect_lang("12345 ?!.,-") == "en"


def test_arabic_presentation_forms_detected_as_ar() -> None:
    """A codepoint in the Arabic Presentation Forms-B block still counts as Arabic."""
    assert detect_lang("ﹰ query") == "ar"
