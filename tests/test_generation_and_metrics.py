from finsight.eval.datasets import EvalExample
from finsight.eval.metrics import (
    citation_coverage,
    extract_numbers,
    numeric_match,
    retrieval_metrics,
    token_f1,
)
from finsight.generation.citations import attribute_citations, parse_citations
from finsight.models import Chunk, ScoredChunk


def _chunk(doc_id: str, page_start: int, page_end: int | None = None, text: str = "x") -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}:{page_start}", doc_id=doc_id, company="Acme", company_id="acme",
        doc_type="10-K", fiscal_year=2023, page_start=page_start,
        page_end=page_end or page_start, text=text,
    )  # fmt: skip


def test_parse_citations_normalizes_and_drops_invalid_refs():
    contexts = [ScoredChunk(chunk=_chunk("d", p)) for p in (1, 2, 3)]
    answer, citations, invalid = parse_citations(
        "Sales rose [2]. Costs fell [1, 3]. Margin [9]. Founded [2023]. Debt [Source 3][N1].",
        contexts,
    )
    assert answer == "Sales rose [2]. Costs fell [1][3]. Margin. Founded [2023]. Debt [3][1]."
    assert [c.ref for c in citations] == [2, 1, 3]
    assert citations[0].page_start == 2
    assert invalid == [9]


def test_uncited_sentences_are_attributed_by_matching_figures():
    contexts = [
        ScoredChunk(chunk=_chunk("d", 1, text="Operating lease costs were $462 million.")),
        ScoredChunk(chunk=_chunk("d", 2, text="Research and development | $18,497 | $12,914")),
    ]
    answer = (
        "R&D rose to $18,497 million in fiscal 2026 from $12,914 million.\nLeases cost $462M [1]."
    )
    repaired, changed = attribute_citations(answer, contexts)
    assert changed
    assert repaired == (
        "R&D rose to $18,497 million in fiscal 2026 from $12,914 million [2].\n"
        "Leases cost $462M [1]."
    )
    assert attribute_citations("Nothing matches here at all.", contexts) == (
        "Nothing matches here at all.",
        False,
    )


def test_echoed_labels_abbreviations_and_form_numbers_are_not_misread():
    chunk = _chunk(
        "nvda", 44, text="During fiscal 2026 we spent $6.1 billion on capital expenditures."
    )
    contexts = [ScoredChunk(chunk=chunk)]
    echoed = f"[{chunk.source_label}] NVIDIA spent $6.1 billion (see p. 44 of the 10-K)."
    assert attribute_citations(echoed, contexts) == (
        "[1] NVIDIA spent $6.1 billion (see p. 44 of the 10-K).",
        True,
    )
    assert attribute_citations("Capex was $6.1 billion (p. 44).", contexts) == (
        "Capex was $6.1 billion (p. 44) [1].",
        True,
    )


def test_numeric_match_is_unit_and_format_aware():
    assert numeric_match("Capex was $1,577 million in FY2018 [1].", "$1577.00")
    assert numeric_match("Capex was $1.577 billion.", "$1577.00")
    assert numeric_match("The ratio was 0.957.", "0.96")
    assert not numeric_match("Capex was $1,373 million in 2018.", "$1577.00")
    assert numeric_match("No numbers here", "Yes, it is capital intensive") is None
    assert extract_numbers("In 2023 it fell to (1,234) from 5%") == [-1234.0, 5.0]


def test_token_f1_and_citation_coverage():
    assert token_f1("The capex was 1577", "capex was 1577") == 1.0
    assert token_f1("totally different", "capex was 1577") == 0.0
    assert citation_coverage("Sales were $5 billion [1]. Costs were $2 billion.") == 0.5
    assert citation_coverage("No figures in this answer.") is None


def test_retrieval_metrics_are_page_and_document_aware():
    example = EvalExample(
        id="q", question="?", answer="1", doc_ids=["good"], evidence_pages=[10, 20]
    )
    contexts = [_chunk("other", 10), _chunk("good", 3), _chunk("good", 9, 11)]
    metrics = retrieval_metrics(contexts, example)
    assert metrics == {"page_hit": 1.0, "page_recall": 0.5, "mrr": 1 / 3, "doc_hit": 1.0}
    assert retrieval_metrics([_chunk("other", 10)], example)["page_hit"] == 0.0
