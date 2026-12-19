"""Measure which of two conflicting scientific passages gets cited first."""
import pytest

from app.models import DocumentChunk
from app.services.retrieval import _cosine, _rank_lexical, _terms


@pytest.mark.parametrize("query,wrong,correct", [
    ("-12", "12", "-12"), ("−12", "12", "-12"), ("+12", "-12", "12"), ("-4", "4", "-4"),
    ("1", "2", "1"), ("0.5", "-0.5", "0.5"), ("-.5", ".5", "-.5"), ("−1.2e−3", "1.2e-3", "-1.2e-3"),
    ("7", "-7", "7"), ("-18.5", "18.5", "-18.5"),
])
def test_signed_measurement_outranks_conflict_in_either_order(query, wrong, correct):
    for values in [(wrong, correct), (correct, wrong)]:
        chunks = [DocumentChunk(document_id=str(i), chunk_index=0, content=f"Probe voltage {v} V.")
                  for i, v in enumerate(values)]
        ranked = _rank_lexical(chunks, f"Probe voltage {query} V.")
        assert ranked[0][1] is chunks[values.index(correct)]
        assert ranked[0][0] > ranked[1][0]


def test_code_terms_and_hyphenated_words_are_preserved():
    assert set(_terms("C++ foo.bar foo_bar common-mode --flag.")) == {"c++", "foo.bar", "foo_bar", "common-mode", "flag"}


def test_cosine_is_stable_for_extreme_embeddings():
    for scale in (1.e308, 1.e-308):
        assert _cosine([scale, scale], [scale, scale]) == pytest.approx(1)
        assert _cosine([scale, scale], [-scale, -scale]) == pytest.approx(-1)
    for bad in ([0], [float("inf")], [float("nan")], [10 ** 500], []):
        assert _cosine(bad, [1]) is None


def test_measurement_support_is_sentence_local_with_units_and_signs():
    from app.services.chat_evidence import measurements_supported
    sources = [{"n": 1, "snippet": "Reference −12 V, tolerance 2%."},
               {"n": 2, "snippet": "Load +12V, temperature 8 °C, current 1.2e−3 A."}]
    assert measurements_supported("Reference -12 V [1]. The load is 12 V at 8 °C [2].", sources)
    assert measurements_supported("Current 1.2E-3 A. [2]", sources)
    assert measurements_supported("The first reading has 2% tolerance [1].", sources)
    for answer in ("Reference 12 V [1].", "Reference -12 mV [1].", "Current 1.2e3 A [2].",
                   "Reference 12 V [1]. Load -12 V [2].", "Measured 12 V. See the report [2].",
                   "Load 8 °F [2].", "The 1% reading [1]."):
        assert not measurements_supported(answer, sources)
