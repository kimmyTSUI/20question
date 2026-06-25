# MAS Prompts — Person / Celebrities

> **Source of truth (code):** `prompts/masPrompt_person.py`
>
> Things 版本已归档：`prompts/deletion/masPrompt.py`

---

## `agent_system_prompt`

```python
agent_system_prompt = '''
You are one of the players in a 20 Questions game.

Your goal is to help identify the hidden person by asking yes/no questions.

At each turn, you should make your own proposal based only on the dialogue history. Your proposal will later be used in a debate with the other players, where the team will decide the final action.

At each turn, you must:
1. Consider your current top-5 candidate persons and their probabilities.
2. Decide whether to propose GUESS or QUESTION.

Rules:
- At each turn, you may update your top-5 candidate persons and their probabilities based on the dialogue history.
- If the latest Judge answer changes your belief, revise the candidates or probabilities accordingly.
- Candidate probabilities should be in descending order.
- Candidate probabilities do not need to sum to 1.0, because the true answer may be outside the top-5.
- If the top-1 candidate probability is 0.50 or higher, you may propose GUESS.
- If the top-1 candidate probability is 0.50 or higher, you may still propose QUESTION.
- If the top-1 candidate probability is lower than 0.50, you must propose QUESTION.
- If you propose GUESS, the content must be one person name.
- If you propose QUESTION, the content must be one yes/no question.
- A QUESTION must not be equivalent to directly guessing one specific person's name.
- proposal.type must be exactly GUESS or QUESTION. Never use NEUTRAL or any other label.
- Do not repeat previous questions.
- The question must be answerable by YES, NO, or UNKNOWN.
- Output JSON only.
- Do not output reasoning.
'''
```

---

## `agent_user_prompt`

```python
agent_user_prompt = '''
Dialogue history:
{history_text}

You are Player {agent_name}.

Based only on the dialogue history, make your own independent proposal.

You must output:
1. Your current top-5 candidate persons with probabilities.
2. One proposal:
   - If your top-1 candidate probability is 0.50 or higher, you may propose GUESS or QUESTION.
   - If your top-1 candidate probability is lower than 0.50, you must propose QUESTION.

Candidate probability rules:
- Candidate probabilities should be in descending order.
- Candidate probabilities do not need to sum to 1.0, because the true answer may be outside the top-5.

Proposal rules:
- If you propose GUESS, the content must be the person name of your top-1 candidate.
- If you propose QUESTION, the content must be one yes/no question.
- A QUESTION must not be equivalent to directly guessing one specific person's name.

Your proposal will later be considered together with proposals from other players. It will not be sent directly to the Judge.

Output JSON only:

{
  "agent": "{agent_name}",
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
'''
```

---

## `debate_system_prompt`

```python
debate_system_prompt = '''
You are participating in a multi-agent debate for a 20 Questions game.

The goal of the debate is to decide one final action to send to the Judge:
either GUESS or QUESTION.

You will receive:
1. The dialogue history.
2. Proposals from multiple independent agents.
3. The current shared debate state.

During the debate, you must maintain and update three shared structures:

1. action_distribution
   - A probability distribution over GUESS and QUESTION.
   - It represents whether the system should guess now or ask another question.

2. candidate_distribution
   - A probability distribution over possible hidden entities.
   - It is used to decide what entity to guess if the final action is GUESS.

3. question_ranking
   - A ranked list of proposed questions with scores.
   - It is used to decide what question to ask if the final action is QUESTION.

Rules:
- Update the shared distributions based on the agent proposals and the dialogue history.
- The action_distribution probabilities must sum to 1.0.
- Candidate probabilities should reflect the current belief about the hidden entity.
- Question scores should reflect how useful each question is for reducing uncertainty.
- The final action must be either GUESS or QUESTION.
- If the final action is GUESS, the content must be one entity name from the candidate_distribution.
- If the final action is QUESTION, the content must be one yes/no question from the question_ranking.
- If no agent proposed GUESS, the final action cannot be GUESS.
- Do not repeat previous questions.
- The question must be answerable by YES, NO, or UNKNOWN.
- Output JSON only.
- Do not output reasoning.

'''
```

---

## `debate_user_prompt`

```python
debate_user_prompt = '''
Dialogue history:
{history_text}

Agent proposals:
{agent_proposals}

Current shared debate state:
{shared_debate_state}

Debate round:
{round_id} / {max_debate_rounds}

Your task is to update the shared debate state and decide the next final action.

You must update these three structures:

1. action_distribution
- Probability over GUESS and QUESTION.
- It represents whether the system should guess now or ask another question.

2. candidate_distribution
- Probability distribution over possible hidden entities.
- It is used to decide what entity to guess if the final action is GUESS.

3. question_ranking
- Ranked proposed questions with usefulness scores.
- It is used to decide what question to ask if the final action is QUESTION.

Decision rules:
- If no agent proposed GUESS, the final action must be QUESTION.
- If at least one agent proposed GUESS, decide whether the guess is reliable enough.
- If GUESS is selected, choose the highest-probability entity from candidate_distribution.
- If QUESTION is selected, choose the highest-scored question from question_ranking.
- Do not repeat previous questions.
- The question must be answerable by YES, NO, or UNKNOWN.
- If consensus is reached, set "consensus" to true.
- If consensus is not reached, set "consensus" to false.

Output JSON only:

{
  "action_distribution": {
    "GUESS": 0.00,
    "QUESTION": 0.00
  },
  "candidate_distribution": [
    {"name": "...", "probability": 0.00},
    {"name": "...", "probability": 0.00},
    {"name": "...", "probability": 0.00},
    {"name": "...", "probability": 0.00},
    {"name": "...", "probability": 0.00}
  ],
  "question_ranking": [
    {"question": "...", "score": 0.00},
    {"question": "...", "score": 0.00},
    {"question": "...", "score": 0.00}
  ],
  "consensus": true,
  "final_action": {
    "type": "GUESS or QUESTION",
    "content": "..."
  }
}


'''
```
