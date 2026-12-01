from finsight.models import DocumentInfo, SearchFilter
from finsight.retrieval.query_analysis import QueryAnalyzer, company_aliases, detect_years
from finsight.statements import classify_statement, detect_statements


def _doc(company: str, company_id: str, year: int, ticker: str | None = None) -> DocumentInfo:
    return DocumentInfo(
        doc_id=f"{company_id}-{year}", company=company, company_id=company_id, ticker=ticker,
        doc_type="10-K", fiscal_year=year, chunks=10, tables=2, pages=50,
    )  # fmt: skip


ANALYZER = QueryAnalyzer(
    [
        _doc("Apple Inc.", "aapl", 2022, "AAPL"),
        _doc("Apple Inc.", "aapl", 2023, "AAPL"),
        _doc("MICROSOFT CORP", "msft", 2023, "MSFT"),
        _doc("Johnson & Johnson", "johnson-and-johnson", 2022),
        _doc("3M", "3m", 2018),
    ]
)


def test_company_aliases():
    assert company_aliases("Apple Inc.") == {"apple"}
    assert {"johnson & johnson", "johnson and johnson"} <= company_aliases("Johnson & Johnson")
    assert "american" not in company_aliases("American Express Company")


def test_detects_companies_by_name_possessive_and_ticker_in_order():
    assert ANALYZER.detect_companies("Compare Microsoft's and Apple's margins") == ["msft", "aapl"]
    assert ANALYZER.detect_companies("Did MSFT grow faster than AAPL?") == ["msft", "aapl"]
    assert ANALYZER.detect_companies("What did 3M spend on capex?") == ["3m"]
    assert ANALYZER.detect_companies("johnson and johnson talc litigation") == [
        "johnson-and-johnson"
    ]
    assert ANALYZER.detect_companies("pineapple prices and the msft ticker in lowercase") == []


def test_detects_fiscal_years():
    assert detect_years("FY23 vs fiscal 2022 and calendar year 2021") == [2021, 2022, 2023]
    assert detect_years("Revenue was $2,023 million in 2019, up from 2018.") == [2018, 2019]


def test_comparison_is_decomposed_into_filtered_sub_queries():
    plan = ANALYZER.plan("Compare Apple and Microsoft R&D spending in fiscal 2023")
    assert [s.filter.company_ids for s in plan.sub_queries] == [["aapl"], ["msft"]]
    assert all(s.filter.fiscal_years == [2023] for s in plan.sub_queries)
    assert plan.sub_queries[0].label == "Apple Inc. · FY2023"


def test_missing_year_relaxes_to_later_filing_with_note():
    plan = ANALYZER.plan("What was Apple's revenue in 2021?")
    assert plan.sub_queries[0].filter.fiscal_years == [2022]
    assert "No FY2021 filing indexed" in plan.notes[0]


def test_user_filters_override_detection_and_auto_filter_can_be_disabled():
    flt = SearchFilter(company_ids=["msft"], fiscal_years=[2023])
    plan = ANALYZER.plan("What was Apple's revenue?", user_filter=flt)
    assert plan.sub_queries[0].filter.company_ids == ["msft"]
    unfiltered = ANALYZER.plan("What was Apple's revenue in 2023?", auto_filter=False)
    assert unfiltered.sub_queries[0].filter.is_empty()
    assert unfiltered.companies == ["aapl"]


def test_statement_tables_are_classified_from_their_caption():
    statement = (
        "Item 8.\nCONSOLIDATED STATEMENTS OF OPERATIONS\n(In millions)\n2023 | 2022\nSales | 5 | 4"
    )
    assert classify_statement(statement) == "income_statement"
    assert classify_statement("Consolidated Balance Sheets\nCash | 5 | 4") == "balance_sheet"
    assert classify_statement("Statements of Cash Flows\nCapex | (5) | (4)") == "cash_flow"
    assert (
        classify_statement("Consolidated Statements of Comprehensive Income\nNet | 5 | 4")
        == "comprehensive_income"
    )
    # Only the caption counts, not a row that mentions a statement.
    assert classify_statement("Segments\nSee statements of operations | 5 | 4") is None


def test_metric_questions_map_to_the_statements_they_need():
    assert detect_statements("What is the FY2018 capital expenditure amount for 3M?") == [
        "cash_flow"
    ]
    assert detect_statements("What is Amazon's FY2017 days payable outstanding?") == [
        "balance_sheet",
        "income_statement",
    ]
    assert detect_statements("Who is the chief executive officer?") == []
