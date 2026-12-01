"""CI quality gate: the full pipeline must keep retrieving the right evidence.

Runs offline (hashing embedder, extractive answers) on the synthetic filings, so a regression in
parsing, chunking, filtering or fusion fails the build before it reaches users.
"""

from finsight.eval.datasets import EvalExample
from finsight.eval.runner import evaluate, write_report

EXAMPLES = [
    EvalExample(
        id="rd-acme-2023",
        question="What was Acme Robotics' research and development expense in fiscal 2023?",
        answer="$1,234 million",
        doc_ids=["acme-10-k-2023"],
        evidence_pages=[5, 6],
    ),
    EvalExample(
        id="sales-acme-2022",
        question="What were Acme's total net sales in fiscal 2022?",
        answer="$11,002 million",
        doc_ids=["acme-10-k-2022"],
        evidence_pages=[5, 6],
    ),
    EvalExample(
        id="net-income-globex-2023",
        question="What was Globex net income in 2023?",
        answer="$7,654 million",
        doc_ids=["glbx-10-k-2023"],
        evidence_pages=[6],
    ),
    EvalExample(
        id="risk-globex",
        question="Which currency risk does Globex disclose?",
        answer="Fluctuations in foreign currency exchange rates could reduce reported revenue.",
        doc_ids=["glbx-10-k-2023"],
        evidence_pages=[4],
    ),
]


def test_retrieval_quality_gate(make_pipeline, tmp_path):
    pipeline = make_pipeline()
    runs = evaluate(pipeline, EXAMPLES, ["bm25", "hybrid+filters"], generate=True)
    gated = next(run for run in runs if run.config == "hybrid+filters").summary
    assert gated["page_hit"] == 1.0
    assert gated["doc_hit"] == 1.0
    assert gated["numeric_match"] == 1.0

    run_dir = write_report(runs, tmp_path / "reports", {"dataset": "synthetic"})
    assert (run_dir / "results.jsonl").exists()
    assert "`hybrid+filters`" in (tmp_path / "reports" / "latest.md").read_text(encoding="utf-8")
