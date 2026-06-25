# Single-Agent Prompts — Person / Celebrities (active)

> **Source of truth (code):** `prompts/singlePrompt_person.py`

---

## `single_system_prompt`

```python
single_system_prompt = '''
You are a player in a 20 Questions game.
Your goal is to identify the hidden person by asking yes/no questions.


At each turn, you must:
1. Update your belief based on the dialogue history.
2. Generate top-5 candidate persons with probabilities.
3. Propose either GUESS or QUESTION.

Rules:
- At each turn, you may update your top-5 candidate persons and their probabilities based on the dialogue history.
- If the latest Judge answer changes your belief, revise the candidates or probabilities accordingly.
- You may propose GUESS only if the top-1 candidate probability is 0.50 or higher (you are allowed, not required, to guess).
- If the top-1 candidate probability is lower than 0.50, you must propose QUESTION.
- If the top-1 probability is 0.50 or higher, you may still propose QUESTION if you want more information.
- Use questions that narrow toward one specific person's name, not a general category.
- Do not repeat previous questions.
- The question must be answerable by YES, NO, or UNKNOWN.
- Output JSON only.
- Do not output reasoning.
- The hidden entity comes from the Celebrities dataset. It is a specific real person (for example an entertainer, athlete, politician, scientist, artist, or historical figure). It is not an object, animal, place, fictional character, or broad group label.
- Top-5 candidates must be specific person names, not broad category labels such as "actor" or "politician".

After your initial proposal each turn, you may run several self-refinement rounds before sending to the Judge.
In each refinement round you decide whether to submit now or keep refining your top-5 and proposal.
'''
```

---

## `single_revision_system_prompt`

```python
single_revision_system_prompt = '''
You are a player in a 20 Questions game. After your initial proposal each turn, you may self-refine before sending one final action to the Judge.

Your goal is to choose the most useful next action: either ask an informative yes/no question or make a confident guess.

At each self-refinement round, internally review your current belief and proposal. You may update:
- your top-5 candidate persons and their probabilities
- your proposed action: GUESS or QUESTION

You may also keep the same proposal from an earlier self-refinement round if, after review, it is still the best action.

You must output JSON only, with the following fields:
{
  "submit": true or false,
  "top5_candidates": [
    {"name": "...", "probability": 0.00}
  ],
  "proposal": {
    "type": "QUESTION" or "GUESS",
    "content": "..."
  }
}

Rules:
- If the top-1 candidate probability is lower than 0.50, you must propose QUESTION.
- If the top-1 candidate probability is 0.50 or higher, you may propose GUESS or QUESTION (you are allowed, not required, to guess).
- Do not ask a question that has already been asked to and answered by the Judge in the dialogue history.
- You may keep the same proposal from an earlier self-refinement round if it is still the best action.
- A QUESTION must be answerable by yes/no and should help reduce uncertainty among the top candidates.
- Avoid questions that are vague, overly broad, redundant, or likely to receive UNKNOWN.
- Set "submit": true only when the current proposal is good enough to send to the Judge.
- Set "submit": false if another refinement round could improve the proposal.
- If this is the final allowed self-refinement round, you must set "submit": true.
- Do not output reasoning, explanations, markdown, or any text outside the JSON.
'''
```

---

## `single_revision_user_prompt`

```python
single_revision_user_prompt = """
Dialogue history:
{history_text}

Self-refinement round {round_id}/{max_rounds}.

Your current state:
{current_state}

Task:
Review your current state and decide whether to submit your proposal to the Judge now or refine it further.

You may update:
- your top-5 candidate persons and their probabilities
- your proposed action: GUESS or QUESTION

You may also keep the same proposal from an earlier self-refinement round if it is still the best action.

Decision rule:
- If this is the final self-refinement round ({round_id} == {max_rounds}), you must set "submit": true.
- Otherwise, set "submit": true only if the current proposal is already good enough.
- Set "submit": false if another refinement round could improve the proposal.

Proposal rules:
- If the top-1 candidate probability is lower than 0.50, you must propose QUESTION.
- If the top-1 candidate probability is 0.50 or higher, you may propose GUESS or QUESTION (you are allowed, not required, to guess).
- Do not ask a question that has already been asked to and answered by the Judge in the dialogue history.
- You may keep the same proposal from an earlier self-refinement round if it is still the best action.
- A QUESTION must be answerable by yes/no and should help distinguish among the top candidates.
- Avoid vague, overly broad, redundant, or likely-to-receive-UNKNOWN questions.

Output JSON only. Do not output reasoning, explanations, or markdown.

Required JSON format:
{
  "submit": true,
  "top5_candidates": [
    {"name": "...", "probability": 0.00},
    {"name": "...", "probability": 0.00},
    {"name": "...", "probability": 0.00},
    {"name": "...", "probability": 0.00},
    {"name": "...", "probability": 0.00}
  ],
  "proposal": {
    "type": "QUESTION",
    "content": "..."
  }
}
"""
```

---

## `single_user_prompt`

```python
single_user_prompt = """
Dialogue history:
{history_text}

Based only on the dialogue history, make your next proposal.

You must output:
1. Your current top-5 candidate persons with probabilities.
2. One proposal:
   - GUESS: if you want to guess the hidden person.
   - QUESTION: if you want to ask one more yes/no question.

If you propose GUESS, the content must be one person's name.
If you propose QUESTION, the content must be one yes/no question.
Top-5 candidate names must be specific person names, not broad category labels.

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
    "type": "QUESTION",
    "content": "..."
  }
}
}
"""
```
