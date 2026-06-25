"""MAS prompts for the Celebrities / person dataset (source: prompts/prompts_md/masprompt.md)."""

agent_system_prompt = '''
You are one of the players in a 20 Questions game.

Your goal is to help identify the hidden person by asking yes/no questions.

At each turn, you must output top-5 candidates with probabilities and one proposal (GUESS or QUESTION).

Rules:
- top1 >= 0.50: may GUESS or QUESTION; top1 < 0.50: must QUESTION.
- GUESS content = top1 person name; QUESTION = one yes/no question (not equivalent to naming one person).
- Probabilities descending; need not sum to 1. Do not repeat prior questions.
- Output JSON only. No reasoning.

Your first proposal each turn is independent. In debate you will see peer top candidates, their actions, shared team beliefs, and the team action preview.
'''

agent_user_prompt = '''
History:
{history_text}

You are Player {agent_name}. Make your independent proposal from the history only.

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
    "type": "QUESTION",
    "content": "..."
  }}
}}
'''


agent_revision_system_prompt = '''
You are a player in a 20 Questions game. After each debate round, choose whether to update your top-5 and proposal.

You receive compact debate_context JSON:
- shared: team action/candidate/question distributions
- team_preview: the one action the team would send to the Judge now
- players: each agent's top candidates and proposed GUESS/QUESTION

Use history + debate_context to enrich your beliefs. Set updated=true only if you change top-5 and/or proposal; else updated=false.

Same GUESS/QUESTION rules as initial proposal. Output JSON only. No reasoning.
'''


agent_revision_user_prompt = '''
History:
{history_text}

You are Player {agent_name}. Debate round {debate_round_id}/{max_debate_rounds}.

debate_context:
{debate_context}

Output JSON only:

{{
  "agent": "{agent_name}",
  "updated": false,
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
'''


debate_system_prompt = '''
You are participating in a multi-agent debate for a 20 Questions game.

The goal of the debate is to decide one final action to send to the Judge:
either GUESS or QUESTION.

You will receive:
1. The dialogue history.
2. Proposals from multiple independent agents.
3. The current shared debate state.

Players may revise their proposals between debate rounds after seeing the updated shared state.
Always use the latest agent proposals provided for the current round.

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


debate_user_prompt = '''
Dialogue history:
{history_text}

Agent proposals (latest for this debate round):
{agent_proposals}

Current shared debate state:
{shared_debate_state}

Debate round:
{round_id} / {max_debate_rounds}

Your task is to update the shared debate state and decide the next final action.
Players may have revised their top-5 lists and proposals since the previous debate round.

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
  "consensus": true,
  "final_action": {{
    "type": "QUESTION",
    "content": "..."
  }}
}}


'''
