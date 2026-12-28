from types import SimpleNamespace

from audio_evals import registry as registry_module
from audio_evals.agg.base import NaiveMean
from audio_evals.agg.scale import scaled_name_and_factor
from audio_evals.agg.sp import WeightedAverage
from audio_evals.evaluator.alpaca_eval import ChatbotEvaluator
from audio_evals.evaluator.voice_bench import (
    QaReferenceEvaluator,
    VoiceBenchQaOpenEvaluator,
)


def test_scaled_name_and_factor_keeps_judge_ratings_raw():
    assert scaled_name_and_factor("gpt_rating") == ("gpt_rating", 1.0)
    assert scaled_name_and_factor("gpt_rating_en") == ("gpt_rating_en", 1.0)
    assert scaled_name_and_factor("geval") == ("geval", 1.0)
    assert scaled_name_and_factor("geval_v2") == ("geval_v2", 1.0)
    assert scaled_name_and_factor("geval(%)") == ("geval(%)", 1.0)
    # 0/1 reference QA pass rate must remain a 0-100 percentage.
    assert scaled_name_and_factor("gpt_score") == ("gpt_score(%)", 100.0)


def test_naive_mean_and_weighted_average_keep_judge_ratings_raw():
    assert NaiveMean(["gpt_rating"])([{"gpt_rating": 4}, {"gpt_rating": 5}]) == {
        "gpt_rating": 4.5
    }
    assert NaiveMean(["geval"])([{"geval": 6}, {"geval": 8}]) == {"geval": 7.0}
    assert NaiveMean(["gpt_score"])([{"gpt_score": 1}, {"gpt_score": 0}]) == {
        "gpt_score(%)": 50.0
    }
    assert WeightedAverage("weight")(
        [{"geval": 6, "weight": 1}, {"geval": 8, "weight": 3}]
    ) == {"geval": 7.5}


def test_voice_bench_open_and_reference_aggregate_on_expected_scales(monkeypatch):
    def run_judge(evaluator_cls, replies):
        it = iter(replies)
        model = SimpleNamespace(inference=lambda *args, **kwargs: next(it))
        prompt = SimpleNamespace(load=lambda **kwargs: kwargs)
        monkeypatch.setattr(
            registry_module,
            "registry",
            SimpleNamespace(
                get_model=lambda name: model, get_prompt=lambda name: prompt
            ),
        )
        return evaluator_cls("judge")("answer", "reference", question="question")

    open_scores = [
        run_judge(VoiceBenchQaOpenEvaluator, ["4", "4", "4"]),
        run_judge(VoiceBenchQaOpenEvaluator, ["5", "5", "5"]),
    ]
    assert "gpt_rating" in open_scores[0]
    assert "gpt_score" not in open_scores[0]
    assert NaiveMean()(open_scores) == {"gpt_rating": 4.5}

    ref_scores = [
        run_judge(QaReferenceEvaluator, ["Yes", "Yes", "No"]),
        run_judge(QaReferenceEvaluator, ["No", "No", "Yes"]),
    ]
    assert "gpt_score" in ref_scores[0]
    assert NaiveMean()(ref_scores) == {"gpt_score(%)": 50.0}


def test_chatbot_evaluator_aggregates_geval_on_raw_scale(monkeypatch):
    replies = iter(["Good response. [[6]]", "Great response. [[8]]"])
    model = SimpleNamespace(inference=lambda *args, **kwargs: next(replies))
    prompt = SimpleNamespace(load=lambda **kwargs: kwargs)
    monkeypatch.setattr(
        registry_module,
        "registry",
        SimpleNamespace(get_model=lambda name: model, get_prompt=lambda name: prompt),
    )

    evaluator = ChatbotEvaluator("judge")
    details = [
        evaluator("answer 1", "ref 1", instruction="q1"),
        evaluator("answer 2", "ref 2", instruction="q2"),
    ]
    assert NaiveMean(["geval"])(details) == {"geval": 7.0}
