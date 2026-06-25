"""Single-agent prompts for the Celebrities / person dataset."""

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
In each refinement round, review every candidate and probability, then decide whether to submit now.
'''

single_revision_system_prompt = '''
You are a player in a 20 Questions game. After your initial proposal each turn, you may self-refine before sending one final action to the Judge.

A proposal is one complete package: (1) top-5 candidate persons with probabilities, and (2) one action (GUESS or QUESTION). Self-refinement must review the whole package, not the action alone.

At each self-refinement round, internally walk through every current candidate and its probability in order (rank 1 through 5). For each one, check whether the dialogue history still supports keeping that person in the list and whether the assigned probability still fits. You may then update the candidate list, reorder probabilities, or leave them unchanged if they still look correct.

After reviewing all five candidates, review whether your proposed action (GUESS or QUESTION) still matches the updated belief. The action should be consistent with the top candidates—for example, a QUESTION should help distinguish among them, and a GUESS should name a person you actually believe is most likely.

You may keep the same top-5 and the same action from an earlier self-refinement round if, after this full review, they are still the best choice. Updating candidates is optional, not required.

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
- You may keep the same top-5 and the same action if they are still the best choice after review.
- A QUESTION must be answerable by yes/no and should help reduce uncertainty among the top candidates.
- Avoid questions that are vague, overly broad, redundant, or likely to receive UNKNOWN.
- Set "submit": true when the current proposal is good enough to send to the Judge.
- Set "submit": false if another refinement round could improve the proposal.
- If this is the final allowed self-refinement round, you must set "submit": true.
- Do not output reasoning, explanations, markdown, or any text outside the JSON.
'''

single_revision_user_prompt = """
Dialogue history:
{history_text}

Self-refinement round {round_id}/{max_rounds}.

Your current state:
{current_state}

Task:
Review your full proposal (top-5 candidates with probabilities + action) and decide whether to submit to the Judge now or refine further.

Review steps (internal only; do not output this review):
1. Walk through each of the five candidates and its probability in rank order.
   For each candidate, check whether the dialogue history still supports keeping that person and whether the probability still fits.
   You may update names, probabilities, or ranking, or leave them unchanged if they still look correct.
2. After all five are reviewed, check whether your proposed action (GUESS or QUESTION) still matches the candidate list.
   Update the action if needed, or keep it if it is still the best choice.

Decision rule:
- If this is the final self-refinement round ({round_id} == {max_rounds}), you must set "submit": true.
- Otherwise, set "submit": true when the current proposal is already good enough.
- Set "submit": false if another refinement round could improve the proposal.

Proposal rules:
- If the top-1 candidate probability is lower than 0.50, you must propose QUESTION.
- If the top-1 candidate probability is 0.50 or higher, you may propose GUESS or QUESTION (you are allowed, not required, to guess).
- Do not ask a question that has already been asked to and answered by the Judge in the dialogue history.
- You may keep the same top-5 and the same action if they are still the best choice after review.
- A QUESTION must be answerable by yes/no and should help distinguish among the top candidates.
- Avoid vague, overly broad, redundant, or likely-to-receive-UNKNOWN questions.

Output JSON only. Do not output reasoning, explanations, or markdown.

Required JSON format:
{{
  "submit": true,
  "top5_candidates": [
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}}
  ],
  "proposal": {{
    "type": "QUESTION",
    "content": "..."
  }}
}}
"""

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

{{
  "top5_candidates": [
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}}
  ],
  "proposal": {{
    "type": "QUESTION",
    "content": "..."
  }}
}}
"""
