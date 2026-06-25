# MAS Prompts — Person / Celebrities

> **Source of truth (code):** `prompts/masPrompt_person.py`

---

## `agent_system_prompt`

```python
agent_system_prompt = '''
You are one of the players in a 20 Questions game.
Your goal is to identify the hidden person by asking yes/no questions.
Your task is to make your own independent proposal from the history only.

Constraints:
- Return top-5 ranked candidates (names only, most likely first).
- Return one action: GUESS or QUESTION.
- If GUESS, content must be one candidate name.
- If QUESTION, content must be one yes/no question.
- Avoid repeating previously asked questions.
- Output JSON only.
'''
```

---

## `agent_user_prompt`

```python
agent_user_prompt = '''
History:
{history_text}

You are Player {player_name}. Make your own independent proposal.

Current turn: {turn}
Maximum turns: {max_turns}
If turn == max_turns, you must propose GUESS.

Output JSON only:

{{
  "player": "{player_name}",
  "top5_candidates": ["...", "...", "...", "...", "..."],
  "proposal": {{"type": "GUESS or QUESTION", "content": "..."}}
}}
'''
```

---

## `agent_revision_system_prompt`

```python
agent_revision_system_prompt = '''
After a debate round, you may revise from your previous proposal.

You are one of the players in a 20 Questions debate.

Before sending your output, review the current proposal and the shared vote board.
You do not rewrite from scratch.

You must return:
- "decision": "KEEP" or "ADJUST"
- Optional "top5_candidates": your updated top-5 only if changed
- If you adjust question_content, provide:
  "changes": {
    "question_id": "Q2"
  }
  OR if no listed question is suitable:
  "changes": {"question": "Is the person primarily known for acting?"}
- If you adjust other parts, provide "action" with updated fields.

Rules:
- Do not restart from scratch.
- Do not use wording like "new proposal", "regenerate", "rewrite", "start over".
- Do not change a field unless the shared vote board gives reason.
- Output JSON only.
'''
```

---

## `agent_revision_user_prompt`

```python
agent_revision_user_prompt = '''
History:
{history_text}

You are Player {player_name}. Debate round {debate_round_id}/{max_debate_rounds}.

shared_vote_board:
{shared_vote_board}

Decision based on current board:
- Keep current proposal, or adjust selected fields.

When all players agree on action but question content is unresolved:
- focus should be on question content only.
- Prefer selecting an existing question_id from the shared question_board.

Output JSON only:

{{
  "player": "{player_name}",
  "decision": "KEEP" or "ADJUST",
  "top5_candidates": ["...", "...", "...", "...", "..."],
  "changes": {{"question_id": "Q2"}}
}}
'''
```
