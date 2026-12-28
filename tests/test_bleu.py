import pytest
import sacrebleu

from audio_evals.evaluator.bleu import BLEU


@pytest.mark.parametrize(
    "lang,text",
    [("13a", "yes"), ("13a", "thank you"), ("13a", "how are you"), ("zh", "你好")],
)
def test_bleu_uses_available_ngram_orders_for_short_translations(lang, text):
    result = BLEU(lang)(text, text)

    assert result["bleu"] == pytest.approx(100)
    assert result["pred"] == result["ref"] == text


def test_bleu_keeps_chinese_tokenization_for_partial_matches():
    result = BLEU("zh")("你好", "您好")

    assert 0 < result["bleu"] < 100


@pytest.mark.parametrize("prediction", ["", "no", "a completely unrelated sentence"])
def test_bleu_requires_a_matching_unigram(prediction):
    assert BLEU()(prediction, "one two three four")["bleu"] == 0


def test_bleu_keeps_the_four_gram_score_for_longer_pairs():
    prediction = "one two three five"
    reference = "one two three four"

    assert BLEU()(prediction, reference)["bleu"] == pytest.approx(
        sacrebleu.corpus_bleu([prediction], [[reference]]).score
    )
