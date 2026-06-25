"""External game history: final actions and judge responses only."""

from __future__ import annotations


def _normalize_question(question: str) -> str:
    return " ".join(question.strip().lower().split())


class GameHistory:
    """Tracks external dialogue and asked questions."""

    def __init__(self) -> None:
        self.turns: list[dict] = []
        self._asked_questions: set[str] = set()

    def add_turn(self, action_type: str, content: str, judge_response: dict) -> None:
        action_type = action_type.strip().upper()
        content = content.strip()
        self.turns.append(
            {
                "action_type": action_type,
                "content": content,
                "judge_response": judge_response,
            }
        )
        if action_type == "QUESTION":
            self._asked_questions.add(_normalize_question(content))

    def has_asked(self, question: str) -> bool:
        return _normalize_question(question) in self._asked_questions

    @property
    def asked_questions(self) -> list[str]:
        return [
            turn["content"]
            for turn in self.turns
            if turn["action_type"] == "QUESTION"
        ]

    def format_asked_questions_text(self) -> str:
        """List questions already sent to the Judge (for debate revision context)."""
        questions = self.asked_questions
        if not questions:
            return "None yet."
        return "\n".join(f"- {q}" for q in questions)

    def format_history_text(self) -> str:
        if not self.turns:
            return "No previous turns."

        lines: list[str] = []
        for idx, turn in enumerate(self.turns, start=1):
            action_type = turn["action_type"]
            content = turn["content"]
            judge_response = turn["judge_response"]

            if action_type == "QUESTION":
                answer = judge_response.get("answer", "UNKNOWN")
                lines.append(f"Turn {idx}:")
                lines.append(f"Action: QUESTION - {content}")
                lines.append(f"Judge: {answer}")
            elif action_type == "GUESS":
                correct = judge_response.get("correct", False)
                lines.append(f"Turn {idx}:")
                lines.append(f"Action: GUESS - {content}")
                lines.append(f"Judge: {'CORRECT' if correct else 'INCORRECT'}")
            lines.append("")

        return "\n".join(lines).strip()

    def format_history_compact(self) -> str:
        """One line per turn — shorter for debate revision prompts."""
        if not self.turns:
            return "No previous turns."
        lines: list[str] = []
        for idx, turn in enumerate(self.turns, start=1):
            action_type = turn["action_type"]
            content = turn["content"]
            judge_response = turn["judge_response"]
            if action_type == "QUESTION":
                answer = judge_response.get("answer", "UNKNOWN")
                lines.append(f"T{idx} Q:{content} -> {answer}")
            elif action_type == "GUESS":
                correct = judge_response.get("correct", False)
                lines.append(f"T{idx} G:{content} -> {'OK' if correct else 'NO'}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "turns": list(self.turns),
            "asked_questions": self.asked_questions,
        }
