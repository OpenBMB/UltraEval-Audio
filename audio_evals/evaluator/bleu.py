import sacrebleu

from audio_evals.evaluator.base import Evaluator


class BLEU(Evaluator):
    def __init__(self, lang: str = "13a"):
        self.lang = "13a"
        if lang == "zh":
            self.lang = "zh"
        elif lang == "ja":
            self.lang = "ja-mecab"

    def _eval(self, pred: str, label: str, **kwargs):
        # A single translation may not contain any four-grams.
        res = sacrebleu.corpus_bleu(
            [pred], [[label]], tokenize=self.lang, use_effective_order=True
        )
        # SacreBLEU 1.5.1 smooths even a pair with no matching unigrams.
        return {"bleu": res.score if res.counts[0] else 0.0}
