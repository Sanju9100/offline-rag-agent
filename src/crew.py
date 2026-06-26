"""
The orchestrator — this is where "multi-agent" actually happens.

Workflow (a DAG with one feedback edge):

    question
        |
     [Planner]  -> sub-questions
        |
   for each sub-question:
     RAG.retrieve -> [Researcher]  -> finding
        |
     [Writer]   -> draft answer
        |
     [Critic]   -> APPROVED, or fixes  --feedback-->  [Writer] (revise, up to max_revisions)
        |
     final answer + sources

The orchestrator owns the RAG tool and decides who sees what. Agents stay dumb;
the coordination is the smart part.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from config import config
from src.agents import Agent, build_team
from src.llm import LLM
from src.rag import VectorStore, format_context


@dataclass
class CrewResult:
    question: str
    sub_questions: list[str]
    findings: list[str]
    answer: str
    critiques: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)


def _parse_sub_questions(raw: str, fallback: str) -> list[str]:
    """Models sometimes wrap JSON in prose or fences. Recover gracefully."""
    text = raw.strip()
    if "[" in text and "]" in text:
        text = text[text.index("[") : text.rindex("]") + 1]
    try:
        items = json.loads(text)
        cleaned = [str(q).strip() for q in items if str(q).strip()]
        if cleaned:
            return cleaned
    except (json.JSONDecodeError, TypeError):
        pass
    return [fallback]  # if planning fails, just research the original question


class ResearchCrew:
    def __init__(self, store: VectorStore | None = None, llm: LLM | None = None,
                 verbose: bool = True):
        self.llm = llm or LLM()
        self.store = store or VectorStore()
        self.team: dict[str, Agent] = build_team(self.llm)
        self.verbose = verbose

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def run(self, question: str) -> CrewResult:
        # 1. PLAN -----------------------------------------------------------
        self._log("\n[Planner] decomposing the question...")
        plan_raw = self.team["planner"].run(question)
        sub_questions = _parse_sub_questions(plan_raw, fallback=question)
        for sq in sub_questions:
            self._log(f"   - {sq}")

        # 2. RESEARCH (RAG-grounded, per sub-question) ----------------------
        findings: list[str] = []
        used_sources: set[str] = set()
        for sq in sub_questions:
            self._log(f"\n[Researcher] researching: {sq}")
            chunks = self.store.retrieve(sq)
            used_sources.update(c.source for c in chunks)
            context = format_context(chunks)
            finding = self.team["researcher"].run(task=sq, context=context)
            findings.append(f"Sub-question: {sq}\nFinding: {finding}")

        findings_block = "\n\n".join(findings)

        # 3. WRITE ----------------------------------------------------------
        self._log("\n[Writer] drafting the answer...")
        draft = self.team["writer"].run(
            task=f"Original question: {question}",
            context=f"FINDINGS:\n{findings_block}",
        )

        # 4. CRITIQUE -> REVISE loop ----------------------------------------
        critiques: list[str] = []
        for i in range(config.max_revisions):
            self._log("\n[Critic] reviewing the draft...")
            critique = self.team["critic"].run(
                task=f"Original question: {question}",
                context=f"FINDINGS:\n{findings_block}\n\nDRAFT ANSWER:\n{draft}",
            )
            if critique.strip().upper().startswith("APPROVED"):
                self._log("   approved.")
                break
            critiques.append(critique)
            self._log(f"   revision {i + 1} requested:\n{critique}")
            draft = self.team["writer"].run(
                task=f"Original question: {question}",
                context=(
                    f"FINDINGS:\n{findings_block}\n\n"
                    f"PREVIOUS DRAFT:\n{draft}\n\n"
                    f"CRITIC FEEDBACK (address every point):\n{critique}"
                ),
            )

        return CrewResult(
            question=question,
            sub_questions=sub_questions,
            findings=findings,
            answer=draft.strip(),
            critiques=critiques,
            sources=sorted(used_sources),
        )
