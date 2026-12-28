from audio_evals.registry import registry


def test_web_questions_s2t_uses_the_spoken_test_split():
    spoken = registry.get_dataset("speech-web-questions")
    text = registry.get_dataset("speech-web-questions-s2t")
    assert (
        (text.name, text.split, text.ref_col)
        == (spoken.name, spoken.split, spoken.ref_col)
        == ("TwinkStart/speech-web-questions", "test", "answers")
    )
    assert text.task_name == "loose-aqa"
    assert spoken.task_name == "s2s-aqa"
