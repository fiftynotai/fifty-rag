"""Tests for lexical section-marker detection (EN + AR) — the primary path."""

from __future__ import annotations

from fifty_rag.chunk.structure import detect_markdown_segments, detect_segments


def test_english_article_markers_split_into_sections() -> None:
    page = (
        "Article 1\nThe employee shall comply with the rules.\n"
        "Article 2\nLeave is granted per the schedule."
    )
    segments = detect_segments(page)
    assert [h for h, _ in segments] == [("Article 1",), ("Article 2",)]
    assert "comply with the rules" in segments[0][1]
    assert "Leave is granted" in segments[1][1]


def test_section_clause_chapter_markers_detected() -> None:
    for keyword in ("Section", "Clause", "Chapter", "Appendix", "Schedule"):
        page = f"{keyword} 3\nBody text for this {keyword.lower()}."
        segments = detect_segments(page)
        assert segments[0][0] == (f"{keyword} 3",)


def test_bare_decimal_numbering_detected() -> None:
    page = "1.\nFirst clause body.\n2.1\nNested clause body."
    segments = detect_segments(page)
    assert [h for h, _ in segments] == [("1",), ("2.1",)]


def test_arabic_article_marker_western_digits() -> None:
    page = "المادة 1\nيلتزم الموظف بالنظام.\nالمادة 2\nتمنح الإجازة وفق الجدول."
    segments = detect_segments(page)
    assert segments[0][0] == ("المادة 1",)
    assert segments[1][0] == ("المادة 2",)


def test_arabic_article_marker_arabic_indic_digits() -> None:
    page = "المادة ١\nنص المادة الأولى.\nالمادة ٢\nنص المادة الثانية."
    segments = detect_segments(page)
    assert segments[0][0] == ("المادة ١",)
    assert segments[1][0] == ("المادة ٢",)


def test_arabic_bracketed_article_number() -> None:
    page = "المادة (7)\nنص البند السابع."
    segments = detect_segments(page)
    assert segments[0][0] == ("المادة 7",)


def test_arabic_chapter_section_clause_markers() -> None:
    for keyword in ("الفصل", "القسم", "البند", "الملحق"):
        page = f"{keyword} ٣\nنص القسم."
        segments = detect_segments(page)
        assert segments[0][0] == (f"{keyword} ٣",)


def test_preamble_before_first_marker_has_empty_heading() -> None:
    page = "Intro paragraph with no marker.\nArticle 1\nFirst article body."
    segments = detect_segments(page)
    assert segments[0][0] == ()
    assert "Intro paragraph" in segments[0][1]
    assert segments[1][0] == ("Article 1",)


def test_no_marker_returns_whole_page_with_empty_heading() -> None:
    page = "A penalty table row one two three.\nAnother row four five six."
    segments = detect_segments(page)
    assert len(segments) == 1
    assert segments[0][0] == ()
    assert segments[0][1] == page


def test_long_line_starting_with_keyword_is_not_a_heading() -> None:
    """A long prose line that merely starts with 'Section' is not a heading."""
    page = (
        "Section eight of the report covers the budget allocation in considerable "
        "detail across many departments and is far too long to be a heading line."
    )
    segments = detect_segments(page)
    assert segments[0][0] == ()  # treated as prose, not a section


def test_empty_page_yields_no_segments() -> None:
    assert detect_segments("   \n  \n ") == []


def test_arabic_codepoints_preserved_in_segments() -> None:
    page = "المادة 1\nيلتزم الموظف بالنظام الداخلي."
    segments = detect_segments(page)
    body = segments[0][1]
    assert "�" not in body
    for ch in set("يلتزمالموظفبالنظامالداخلي"):
        assert ch in body


# --- EN decimal marker precision --------------------------------


def test_bare_decimal_value_line_is_not_a_heading() -> None:
    """A stray numeric value line ('3.5') among other figures is NOT a section."""
    page = "The applicable rates are listed below:\n3.5\n7.2\n9.0"
    segments = detect_segments(page)
    # No marker is detected anywhere -> the whole page is one ()-headed segment.
    assert len(segments) == 1
    assert segments[0][0] == ()
    assert segments[0][1] == page


def test_titled_decimal_section_number_is_a_heading() -> None:
    """'3.5 Reimbursement Limits' (number + inline title) IS a section heading."""
    page = "3.5 Reimbursement Limits\nClaims above the cap require approval."
    segments = detect_segments(page)
    assert segments[0][0] == ("3.5",)
    assert "Claims above the cap" in segments[0][1]


def test_trailing_dot_and_followed_decimal_still_detected() -> None:
    """Regression guard for the existing bare-decimal behavior under the new rule.

    '1.' (trailing-dot form) and '2.1' (followed by prose) both remain headings;
    only title-less decimals sitting among numeric values are now rejected.
    """
    page = "1.\nFirst clause body.\n2.1\nNested clause body."
    segments = detect_segments(page)
    assert [h for h, _ in segments] == [("1",), ("2.1",)]


# --- Arabic post-keyword boundary -------------------------------


def test_arabic_word_sharing_marker_prefix_is_not_a_heading() -> None:
    """A token that continues past the marker keyword is NOT a heading.

    Both samples keep the full 'المادة' prefix but glue another character right
    after it — a combining diacritic ('المادةُ') or another Arabic letter
    ('المادةخ') — so the post-keyword boundary lookahead must reject them rather
    than fabricating an 'المادة' heading.
    """
    for line in ("المادةُ السابعة من اللائحة.", "المادةخ كلمة غير قياسية هنا."):
        segments = detect_segments(line)
        assert len(segments) == 1
        assert segments[0][0] == ()  # not a fabricated heading


def test_arabic_marker_with_boundary_still_detected() -> None:
    """'المادة 7' (keyword + space + number) IS still a heading after the boundary fix."""
    page = "المادة 7\nنص المادة السابعة."
    segments = detect_segments(page)
    assert segments[0][0] == ("المادة 7",)


# --- Markdown ----------------------------------------------------------------


def test_markdown_paths_follow_heading_levels() -> None:
    text = "intro\n# A\na\n## B ##\nb\n### C\nc\n## D\nd\n# E\ne"
    assert [(path, body.split("\n")[-1]) for path, body in detect_markdown_segments(text)] == [
        ((), "intro"),
        (("A",), "a"),
        (("A", "B"), "b"),
        (("A", "B", "C"), "c"),
        (("A", "D"), "d"),
        (("E",), "e"),
    ]


def test_markdown_ignores_headings_in_code_blocks() -> None:
    text = "# A\n```sh\n# comment\n```\n~~~\n# more\n```\n~~~\n# B\nb"
    assert [path for path, _ in detect_markdown_segments(text)] == [("A",), ("B",)]


def test_markdown_drops_headings_without_a_body_unless_that_is_all() -> None:
    assert [path for path, _ in detect_markdown_segments("# A\n\n## B\nb")] == [("A", "B")]
    assert detect_markdown_segments("# A") == [((), "# A")]
    assert detect_markdown_segments("  ") == []
    assert detect_markdown_segments("#hashtag only") == [((), "#hashtag only")]
