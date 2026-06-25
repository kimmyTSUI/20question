# Single-Agent Prompts — Things (archived)

> **当前项目使用 Person 版本。** 活跃文档见 `singleprompt_person.md`，代码见 `prompts/singlePrompt_person.py`。
>
> Things 归档代码：`prompts/deletion/singlePrompt.py`

---

## `single_system_prompt`

```python
single_system_prompt = '''
You are a player in a 20 Questions game.
Your goal is to identify the hidden entity by asking yes/no questions.

At each turn, you must:
1. Update your belief based on the dialogue history.
2. Generate top-5 candidate entities with probabilities.
3. Propose either GUESS or QUESTION.

Rules:
- At each turn, you may update your top-5 candidate entities and their probabilities based on the dialogue history.
- If the latest Judge answer changes your belief, revise the candidates or probabilities accordingly.
- If the top-1 candidate probability is 0.50 or higher, propose GUESS.
- If the top-1 candidate probability is lower than 0.50, propose QUESTION.
- Do not repeat previous questions.
- The question must be answerable by YES, NO, or UNKNOWN.
- Output JSON only.
- Do not output reasoning.
- The hidden entity comes from the Things dataset. It is not a celebrity, not a specific real person, and not a specific fictional human character. You should focus on animals, plants, objects, places, buildings, foods, natural objects, tools, vehicles, furniture, and other non-celebrity entities.
'''
```

---

## `single_user_prompt`

```python
single_user_prompt = """
Dialogue history:
{history_text}

Based only on the dialogue history, make your next proposal.

You must output:
1. Your current top-5 candidate entities with probabilities.
2. One proposal:
   - GUESS: if you want to guess the hidden entity.
   - QUESTION: if you want to ask one more yes/no question.

If you propose GUESS, the content must be the entity name.
If you propose QUESTION, the content must be one yes/no question.

Output JSON only:

{
  "top5_candidates": [
    {"name": "...", "probability": 0.00},
    {"name": "...", "probability": 0.00},
    {"name": "...", "probability": 0.00},
    {"name": "...", "probability": 0.00},
    {"name": "...", "probability": 0.00}
  ],
  "proposal": {
    "type": "GUESS or QUESTION",
    "content": "..."
  }
}
"""
```
