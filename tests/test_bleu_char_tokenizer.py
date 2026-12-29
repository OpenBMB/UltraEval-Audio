import pytest
import sacrebleu

from audio_evals.evaluator.bleu import BLEU


def test_bleu_char_tokenizer_scores_unsegmented_text():
    hypothesis, reference = "abcdefgh", "abcdwxyz"
    expected = sacrebleu.corpus_bleu([hypothesis], [[reference]], tokenize="char").score
    assert expected > 0
    assert BLEU(lang="char")(hypothesis, reference)["bleu"] == pytest.approx(expected)
