"""
The agent abstraction.

An "agent" here is intentionally small: a name, a system prompt (its role and
rules), and a shared LLM. It takes a task + optional context and returns text.

That's it. The intelligence of a multi-agent system doesn't come from heavy
agent classes — it comes from how a coordinator (see crew.py) wires simple
agents together and feeds the right context to each one.
"""

from __future__ import annotations

from src.llm import LLM
from src import prompts


class Agent:
    def __init__(self, name: str, system_prompt: str, llm: LLM):
        self.name = name
        self.system_prompt = system_prompt
        self.llm = llm

    def run(self, task: str, context: str = "") -> str:
        user_message = task if not context else f"{context}\n\n---\n\nTASK:\n{task}"
        return self.llm.chat(system=self.system_prompt, user=user_message)


def build_team(llm: LLM) -> dict[str, Agent]:
    """Instantiate the four roles that make up the crew."""
    return {
        "planner": Agent("Planner", prompts.PLANNER_SYSTEM, llm),
        "researcher": Agent("Researcher", prompts.RESEARCHER_SYSTEM, llm),
        "writer": Agent("Writer", prompts.WRITER_SYSTEM, llm),
        "critic": Agent("Critic", prompts.CRITIC_SYSTEM, llm),
    }
