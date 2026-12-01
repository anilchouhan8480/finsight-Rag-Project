from finsight.generation import ExtractiveGenerator
from finsight.generation.prompts import NOT_FOUND
from finsight.models import Chunk, ScoredChunk
from finsight.pipeline import PipelineOptions, interleave, reserve_slots


class LowScoreReranker:
    name = "stub-reranker"

    def rerank(self, query, hits):
        return [h.model_copy(update={"rerank_score": 0.001}) for h in hits]


class ExplodingGenerator:
    name = "stub-llm"

    def generate(self, question, contexts):
        raise RuntimeError("provider unavailable")


class UncitedGenerator:
    name = "stub-llm"

    def generate(self, question, contexts):
        return "Globex reported net income of $7,654 million in 2023."


def test_ingest_builds_catalog_and_reingest_replaces(make_pipeline, filing_pdfs):
    pipeline = make_pipeline()
    docs = {d.doc_id: d for d in pipeline.documents()}
    assert set(docs) == {"acme-10-k-2023", "acme-10-k-2022", "glbx-10-k-2023"}
    assert (docs["acme-10-k-2023"].company_id, docs["acme-10-k-2023"].pages) == ("acme", 6)

    path, filing = filing_pdfs[0]
    before = len(pipeline.retriever.chunks)
    result = pipeline.ingest_file(path, filing.meta)
    assert result.replaced
    assert len(pipeline.retriever.chunks) == pipeline.store.count() == before


def test_question_is_routed_to_the_right_filing_with_citations(make_pipeline, tmp_path):
    trace_file = tmp_path / "traces.jsonl"
    pipeline = make_pipeline(trace_file=trace_file)
    result = pipeline.answer(
        "What was Acme Robotics' research and development expense in fiscal 2023?"
    )
    assert {hit.chunk.doc_id for hit in result.contexts} == {"acme-10-k-2023"}
    assert "1,234" in result.answer
    assert result.citations
    assert all(c.doc_id == "acme-10-k-2023" for c in result.citations)
    assert {"plan_ms", "retrieve_ms", "generate_ms", "total_ms"} <= set(result.timings_ms)
    assert '"question": "What was Acme Robotics' in trace_file.read_text(encoding="utf-8")


def test_comparison_gets_evidence_from_every_company(make_pipeline):
    pipeline = make_pipeline()
    plan, contexts, _ = pipeline.retrieve(
        "Compare research and development expense of Acme and Globex in 2023"
    )
    assert [s.filter.company_ids for s in plan.sub_queries] == [["acme"], ["glbx"]]
    assert {hit.chunk.company_id for hit in contexts[:2]} == {"acme", "glbx"}


def test_abstains_without_calling_the_generator_when_evidence_is_weak(make_pipeline):
    pipeline = make_pipeline(abstain_threshold=0.05)
    pipeline.reranker = LowScoreReranker()
    pipeline.generator = ExplodingGenerator()
    result = pipeline.answer("What is the boiling point of water on Mars?")
    assert result.abstained
    assert result.answer == NOT_FOUND
    assert "abstention threshold" in result.warnings[-1]


def test_routed_questions_let_the_llm_judge_weak_evidence(make_pipeline):
    pipeline = make_pipeline(abstain_threshold=0.05)
    pipeline.reranker = LowScoreReranker()
    pipeline.generator = UncitedGenerator()
    answered = pipeline.answer("What was Globex net income in 2023?")
    assert not answered.abstained
    assert "7,654" in answered.answer

    # Without an LLM to judge the evidence, weak scores still stop the answer.
    pipeline.generator = ExtractiveGenerator()
    assert pipeline.answer("What was Globex net income in 2023?").abstained


def test_llm_failure_falls_back_to_extractive_answer(make_pipeline):
    pipeline = make_pipeline()
    pipeline.generator = ExplodingGenerator()
    result = pipeline.answer("What were Globex net sales in 2023?")
    assert result.generator == "extractive (fallback)"
    assert any("LLM call failed" in w for w in result.warnings)
    assert "54,321" in result.answer


def test_uncited_llm_answers_get_citations_attributed(make_pipeline):
    pipeline = make_pipeline()
    pipeline.generator = UncitedGenerator()
    result = pipeline.answer("What was Globex net income in 2023?")
    assert len(result.citations) == 1
    ref = result.citations[0].ref
    assert result.answer == f"Globex reported net income of $7,654 million in 2023 [{ref}]."
    assert "7,654" in result.citations[0].text
    assert any("attributed automatically" in w for w in result.warnings)


def test_interleave_round_robins_and_dedupes():
    def hit(name: str) -> ScoredChunk:
        chunk = Chunk(
            chunk_id=name, doc_id="d", company="C", company_id="c", doc_type="10-K",
            page_start=1, page_end=1, text=name,
        )  # fmt: skip
        return ScoredChunk(chunk=chunk)

    merged = interleave([[hit("a1"), hit("a2"), hit("a3")], [hit("b1"), hit("a1")]], budget=4)
    assert [h.chunk.chunk_id for h in merged] == ["a1", "b1", "a2", "a3"]
    pinned = reserve_slots(merged, [hit("s1"), hit("a1")], budget=4)
    assert [h.chunk.chunk_id for h in pinned] == ["a1", "b1", "a2", "s1"]


def test_statement_routing_pins_the_income_statement(make_pipeline):
    pipeline = make_pipeline()
    question = "How did currency exchange rates affect Globex revenue in 2023?"
    _, plain, _ = pipeline.retrieve(question, PipelineOptions(statement_routing=False, top_k=2))
    plan, routed, _ = pipeline.retrieve(question, PipelineOptions(top_k=2))
    assert plan.statements == ["income_statement"]
    assert routed[0].chunk.chunk_id == plain[0].chunk.chunk_id
    assert routed[-1].chunk.statement == "income_statement"
    assert routed[-1].chunk.doc_id == "glbx-10-k-2023"
