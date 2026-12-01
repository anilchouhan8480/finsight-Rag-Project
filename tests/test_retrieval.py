import pytest

from finsight.index.bm25 import BM25Index, tokenize
from finsight.retrieval.fusion import reciprocal_rank_fusion


def test_tokenizer_keeps_financial_terms():
    tokens = tokenize("What was Apple's R&D and PP&E spend in FY23? It was $1,577.5 million.")
    assert {"apple", "r&d", "pp&e", "fy", "2023", "1,577.5", "million"} <= set(tokens)
    assert "was" not in tokens


def test_bm25_prefers_rare_matching_terms_and_respects_allowed_rows():
    index = BM25Index()
    index.add("rd", "Research and development expense increased to 1,234 million")
    index.add("sales", "Net sales increased in every segment")
    index.add("generic", "Expense discipline improved operating margin")
    ranked = index.search("research and development expense", k=3)
    assert ranked[0][0] == "rd"
    assert [doc for doc, _ in index.search("expense", k=3, allowed={2})] == ["generic"]
    assert index.search("unrelated words", k=3) == []


def test_rrf_rewards_agreement_between_retrievers():
    dense = ["a", "b", "c"]
    sparse = ["d", "b", "e"]
    fused = [doc for doc, _ in reciprocal_rank_fusion([dense, sparse], k=60)]
    # "b" is 2nd in both lists, which beats being 1st in only one; ties break by id.
    assert fused == ["b", "a", "d", "c", "e"]


def test_rrf_weights_and_duplicates():
    fused = dict(reciprocal_rank_fusion([["x", "x", "y"], ["y"]], k=1, weights=[1.0, 3.0]))
    assert fused["x"] == pytest.approx(1 / 2)
    assert fused["y"] == pytest.approx(1 / 3 + 3 / 2)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["x"]], weights=[1.0, 2.0])
