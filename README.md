# Prompt Engineering Toolkit

Chain-of-thought, few-shot, and template-based prompting patterns for LLMs — reusable Python components with OpenAI/Anthropic integration.

## Usage

```python
from src.cot_prompter import ChainOfThoughtPrompter
prompter = ChainOfThoughtPrompter()
result = prompter.prompt(
    problem="If a train travels 120km in 2 hours, what is its speed?",
    examples=["Example: 50km in 1hr = 50km/hr"]
)
print(result)
```

```python
from src.few_shot_learning import FewShotLearner
learner = FewShotLearner(examples=[
    ("Happy", "Positive"),
    ("Sad", "Negative"),
])
prompt = learner.create_prompt("Excited")
# or send it to a model: learner.classify("Excited", generate=my_llm_call)
```

## License

MIT
