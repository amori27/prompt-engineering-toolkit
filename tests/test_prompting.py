import pytest

from src.cot_prompter import ChainOfThoughtPrompter, create_cot_prompt
from src.few_shot_learning import ContrastiveFewShot, FewShotLearner
from src.prompt_templates import (
    create_classification_template,
    create_code_generation_template,
    create_extraction_template,
    create_question_answering_template,
    create_summarization_template,
    create_translation_template,
)
from src.utils import (
    clean_response,
    count_tokens_approximate,
    extract_json_from_response,
    truncate_prompt,
)


def test_reasoning_prompt_includes_context_and_problem():
    prompt = ChainOfThoughtPrompter().create_reasoning_prompt(
        "2 + 2?", context=["Basic math"]
    )
    assert "Context: Basic math" in prompt
    assert "Problem: 2 + 2?" in prompt


def test_prompt_with_examples():
    prompt = ChainOfThoughtPrompter().prompt("Speed?", examples=["50km in 1h = 50km/h"])
    assert "Example 1: 50km in 1h = 50km/h" in prompt
    assert prompt.index("Example 1") < prompt.index("Problem: Speed?")


@pytest.mark.parametrize(
    ("response", "answer"),
    [
        ("Step 1: think\nFinal Answer: 60 km/h", "60 km/h"),
        ("Answer: 4\nThat's it", "4"),
        ("just text\nlast line", "last line"),
    ],
)
def test_extract_answer(response, answer):
    assert ChainOfThoughtPrompter().extract_answer(response) == answer


def test_create_cot_prompt_numbering():
    prompt = create_cot_prompt("Q", steps=["first", "second"])
    assert "1. first\n2. second" in prompt


@pytest.fixture
def learner():
    return FewShotLearner([("Happy", "Positive"), ("Sad", "Negative")])


def test_few_shot_prompt(learner):
    prompt = learner.create_prompt("Excited")
    assert "Input: Happy\nOutput: Positive" in prompt
    assert prompt.endswith("Input: Excited\nOutput:")


def test_few_shot_requires_examples():
    with pytest.raises(ValueError):
        FewShotLearner().create_prompt("x")


def test_k_shot_prompt_limits_examples_without_mutating(learner):
    prompt = learner.get_k_shot_prompt("Excited", k=1)
    assert "Happy" in prompt
    assert "Sad" not in prompt
    assert len(learner.examples) == 2
    assert "Sad" in learner.get_k_shot_prompt("Excited")


def test_classify_sends_prompt_to_model(learner):
    prompts = []

    def fake_llm(prompt: str) -> str:
        prompts.append(prompt)
        return " Positive\nextra explanation"

    assert learner.classify("Excited", generate=fake_llm) == "Positive"
    assert prompts == [learner.create_prompt("Excited")]


def test_contrastive_prompt():
    cf = ContrastiveFewShot()
    cf.add_positive("great")
    cf.add_negative("awful")
    prompt = cf.create_contrastive_prompt("fine")
    assert (
        prompt.index("great")
        < prompt.index("Negative examples")
        < prompt.index("awful")
    )
    assert prompt.endswith("Input: fine\nClassification:")


def test_templates_keep_placeholders():
    assert "Available categories: a, b." in create_classification_template(["a", "b"])
    assert "  - name" in create_extraction_template(["name", "age"])
    assert "no more than 3 sentences" in create_summarization_template(max_length=3)
    assert "French" in create_translation_template("French")
    assert "Include appropriate error handling." in create_code_generation_template(
        "Go"
    )
    qa = create_question_answering_template(answer_format="bullet_points")
    assert "{context}" in qa and "{question}" in qa
    assert "{input}" in create_summarization_template(style="unknown")


@pytest.mark.parametrize(
    "response",
    [
        'Here you go: {"a": 1, "b": {"c": 2}} thanks',
        '```json\n{"a": 1, "b": {"c": 2}}\n```',
        'text\n```\n{"a": 1, "b": {"c": 2}}\n```',
    ],
)
def test_extract_json_handles_nested_objects(response):
    assert extract_json_from_response(response) == {"a": 1, "b": {"c": 2}}


def test_extract_json_returns_none_without_json():
    assert extract_json_from_response("no json {here") is None


def test_clean_and_token_helpers():
    assert clean_response("  a\n\n\n\nb  ") == "a\n\nb"
    assert (
        count_tokens_approximate("one two three four five six seven eight nine ten")
        == 13
    )
    assert truncate_prompt("short") == "short"
    truncated = truncate_prompt("word " * 100, max_tokens=13)
    assert truncated.startswith("word " * 9)
    assert truncated.endswith("[Truncated due to length]")
