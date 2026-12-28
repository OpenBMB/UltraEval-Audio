from types import SimpleNamespace

import pytest

from audio_evals import registry as registry_module
from audio_evals.evaluator.alpaca_eval import AlpacaEvaluator


@pytest.fixture
def alpaca_judge(monkeypatch):
    def score(reply: str) -> int:
        model = SimpleNamespace(inference=lambda *args, **kwargs: reply)
        monkeypatch.setattr(
            registry_module,
            "registry",
            SimpleNamespace(get_model=lambda name: model),
        )
        return AlpacaEvaluator("judge")("pred", "ref", instruction="inst")["acc"]

    return score


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("[{'model': 'model_1', 'rank': 1}, {'model': 'model_2', 'rank': 2}]", 1),
        ("[{'model': 'model_2', 'rank': 1}, {'model': 'model_1', 'rank': 2}]", 0),
        ("[{'model': 'model_1', 'rank': 2}, {'model': 'model_2', 'rank': 1}]", 0),
        ("[{'model': 'model_2', 'rank': 2}, {'model': 'model_1', 'rank': 1}]", 1),
        ("[{'model': 'model_1', 'rank': '2'}, {'model': 'model_2', 'rank': '1'}]", 0),
        (
            "{'ranking': [{'model': 'model_2', 'rank': 2}, {'model': 'model_1', 'rank': 1}]}",
            1,
        ),
        (
            "```python\n[{'model': 'model_1', 'rank': 2}, {'model': 'model_2', 'rank': 1}]\n```",
            0,
        ),
        ("[{'model': 'model_1', 'rank': 1}, {'model': 'model_2', 'rank': 1}]", 0),
        ("[{'model': 'model_1'}, {'model': 'model_2'}]", 1),
        ("[{'model': 'model_2'}, {'model': 'model_1'}]", 0),
    ],
)
def test_alpaca_evaluator_uses_rank_not_list_position(alpaca_judge, reply, expected):
    assert alpaca_judge(reply) == expected
