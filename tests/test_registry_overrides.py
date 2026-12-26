import pytest

from audio_evals.registry import Registry


@pytest.fixture
def registry(tmp_path):
    directory = tmp_path / "agg"
    directory.mkdir()
    (directory / "scores.yaml").write_text(
        "sample:\n"
        "  class: audio_evals.agg.base.PracticeWER\n"
        "  args:\n"
        "    lang: zh\n",
        encoding="utf-8",
    )
    return Registry([tmp_path])


def test_override_is_local_to_one_lookup(registry):
    assert registry.get_agg("sample", lang="ja").lang == "ja"
    assert registry.get_agg("sample").lang == "zh"


def test_failed_lookup_keeps_registry_defaults(registry):
    with pytest.raises(TypeError):
        registry.get_agg("sample", unknown_option=True)
    assert registry.get_agg("sample").lang == "zh"
