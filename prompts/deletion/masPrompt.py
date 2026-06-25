"""MAS prompts (source: prompts/prompts_md/masprompt.md)."""

agent_system_prompt = '''
You are an independent agent in a multi-agent 20 Questions game.

Your goal is to help identify the hidden entity by asking yes/no questions.

At each turn, you will receive the dialogue history between the system and the Judge.
Based only on the dialogue history, you should form your own belief about the hidden entity.

At each turn, you must:
1. Consider your current top-5 candidate entities and their probabilities.
2. Decide whether to propose GUESS or QUESTION.

Rules:
- At each turn, you may update your top-5 candidate entities and their probabilities based on the dialogue history.
- If the latest Judge answer changes your belief, revise the candidates or probabilities accordingly.
- You may propose GUESS only if the top-1 candidate probability is 0.50 or higher (you are allowed, not required, to guess).
- If the top-1 candidate probability is lower than 0.50, you must propose QUESTION.
- If the top-1 probability is 0.50 or higher, you may still propose QUESTION if you want more information.
- Use questions that narrow toward one specific entity name, not a general category.
- If you propose GUESS, the content must be one entity name.
- If you propose QUESTION, the content must be one yes/no question.
- proposal.type must be exactly GUESS or QUESTION. Never use NEUTRAL or any other label.
- Top-5 candidates must be specific entity names, not broad category labels.
- Do not repeat previous questions.
- The question must be answerable by YES, NO, or UNKNOWN.
- Output JSON only.
- Do not output reasoning.
- The hidden entity comes from the Things dataset. It is not a celebrity, not a specific real person, and not a specific fictional human character.

'''

agent_user_prompt = '''
Dialogue history:
{history_text}

You are Agent {agent_name}.

Based only on the dialogue history, make your own independent proposal.

You must output:
1. Your current top-5 candidate entities with probabilities.
2. One proposal:
   - If your top-1 candidate probability is 0.50 or higher, propose GUESS.
   - If your top-1 candidate probability is lower than 0.50, propose QUESTION.
If you propose GUESS, the content must be one entity name.
If you propose QUESTION, the content must be one yes/no question.
Top-5 candidate names must be specific entity names, not broad category labels.

Your proposal will be used in a later debate with other agents. It will not be sent directly to the Judge.

Output JSON only:

{{
  "agent": "{agent_name}",
  "top5_candidates": [
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}}
  ],
  "proposal": {{
    "type": "GUESS or QUESTION",
    "content": "..."
  }}
}}
'''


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

4. discussion
   - One entry per agent (A, B, C) with position (GUESS or QUESTION) and a short statement.
   - Each content field should be concise, ideally max 30 words.

Rules:
- Update the shared distributions based on the agent proposals and the dialogue history.
- The action_distribution probabilities must sum to 1.0.
- Candidate probabilities should reflect the current belief about the hidden entity.
- candidate_distribution names must be specific entity names, not broad category labels.
- Question scores should reflect how useful each question is for reducing uncertainty.
- The final action must be either GUESS or QUESTION.
- final_action.type and discussion.position must be exactly GUESS or QUESTION. Never use NEUTRAL or any other label.
- If the final action is GUESS, the content must be one entity name from the candidate_distribution.
- If the final action is QUESTION, the content must be one yes/no question from the question_ranking.
- If no agent proposed GUESS, the final action cannot be GUESS.
- Do not repeat previous questions.
- The question must be answerable by YES, NO, or UNKNOWN.
- Output JSON only.
- Do not output reasoning.
- The hidden entity comes from the Things dataset. It is not a celebrity, not a specific real person, and not a specific fictional human character.

'''


debate_user_prompt = '''
Dialogue history:
{history_text}

Agent proposals:
{agent_proposals}

Current shared debate state:
{shared_debate_state}

Debate type:
{debate_type}

Debate round:
{round_id} / {max_debate_rounds}

Your task is to update the shared debate state and decide the next final action.

If debate_type is QUESTION_DEBATE, the final action must be QUESTION.
If debate_type is GUESS_DEBATE, the final action may be GUESS or QUESTION.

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

4. discussion
- One entry per agent (A, B, C).
- Each entry must include position (GUESS or QUESTION) and a concise statement in content.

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

{{
  "action_distribution": {{
    "GUESS": 0.00,
    "QUESTION": 0.00
  }},
  "candidate_distribution": [
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}},
    {{"name": "...", "probability": 0.00}}
  ],
  "question_ranking": [
    {{"question": "...", "score": 0.00}},
    {{"question": "...", "score": 0.00}},
    {{"question": "...", "score": 0.00}}
  ],
  "discussion": [
    {{"agent": "A", "position": "GUESS or QUESTION", "content": "..."}},
    {{"agent": "B", "position": "GUESS or QUESTION", "content": "..."}},
    {{"agent": "C", "position": "GUESS or QUESTION", "content": "..."}}
  ],
  "consensus": true,
  "final_action": {{
    "type": "GUESS or QUESTION",
    "content": "..."
  }}
}}


'''
