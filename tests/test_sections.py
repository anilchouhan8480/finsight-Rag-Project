from finsight.ingest.sections import find_section_headings, is_toc_page, match_item


def test_item_heading_shapes():
    assert match_item("Item 1A. Risk Factors") == ("1A", "Risk Factors")
    assert match_item("ITEM 7 — MANAGEMENT'S DISCUSSION") == ("7", "MANAGEMENT'S DISCUSSION")
    assert match_item("Item 8.") == ("8", "")
    # Cross-references inside prose are not headings.
    assert match_item("Item 7 of this report discusses liquidity") is None


def test_longest_increasing_sequence_drops_outliers():
    lines = [
        ("toc-fragment", "ITEM 8 Financial Statements and Supplementary Data (continued)"),
        ("a", "Item 1. Business"),
        ("b", "Item 1A. Risk Factors"),
        ("xref", "Item 1. Business is described above"),
        ("c", "Item 7. Management's Discussion and Analysis"),
        ("d", "Item 8. Financial Statements and Supplementary Data"),
    ]
    headings = find_section_headings("10-K", lines)
    assert list(headings) == ["a", "b", "c", "d"]
    assert headings["c"].title.startswith("Management's Discussion")


def test_10q_items_restart_in_part_two():
    lines = [
        ("p1", "PART I - FINANCIAL INFORMATION"),
        ("i1", "Item 1. Financial Statements"),
        ("i2", "Item 2. Management's Discussion and Analysis"),
        ("p2", "PART II - OTHER INFORMATION"),
        ("ii1a", "Item 1A. Risk Factors"),
    ]
    headings = find_section_headings("10-Q", lines)
    assert [h.title for h in headings.values()] == [
        "Financial Statements",
        "Management's Discussion and Analysis (MD&A)",
        "Risk Factors",
    ]


def test_non_sec_forms_have_no_items_and_toc_detection():
    assert find_section_headings("Earnings", [("a", "Item 1. Business")]) == {}
    toc = ["Item 1. Business | 3", "Item 1A. Risk Factors | 9", "Item 2. Properties | 20",
           "Item 7. MD&A | 25"]  # fmt: skip
    assert is_toc_page(toc)
    assert not is_toc_page(toc[:2])
