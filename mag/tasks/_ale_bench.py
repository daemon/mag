"""Graph-local program search using ALE-Bench as an external judge."""

from collections import Counter
from concurrent.futures import wait
import csv
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, TYPE_CHECKING, override

from ..chat.message import ChatHistory, string_content
from ..evaluate import Evaluator, Metric
from ._ale_docker import ensure_ale_docker_image
from ._base import Task

if TYPE_CHECKING:
    from ..chat import Agent
    from ..graph import AgentGraph


def _field(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


@dataclass(frozen=True)
class ALESubmission:
    """A candidate program and its public judge feedback."""

    agent_uuid: str
    round_index: int
    code: str | None
    code_hash: str | None
    score: int | float | None
    valid: bool
    feedback: str
    execution_time: float = 0.0
    cached: bool = False
    status: str = "NOT_EVALUATED"


class ALEBenchTask(Task):
    """Search with one ALE session and shared budgets; use a fresh task for each run."""

    name = "ale_bench"

    def __init__(
        self,
        problem_id: str,
        *,
        code_language: str = "cpp17",
        judge_version: str = "202301",
        lite_version: bool = False,
        num_workers: int = 1,
        max_public_evaluations: int = 32,
        max_llm_calls: int = 64,
        max_llm_tokens: int | None = None,
        max_seconds: float = 1800.0,
        evaluate_private: bool = True,
        output_dir: str | Path | None = None,
        session_factory: Callable[..., Any] | None = None,
    ) -> None:
        """
        Configure a single graph search with parallel generation and serial judging.

        Args:
            problem_id: ALE problem identifier, such as ``ahc001``.
            code_language: Submitted program language supported by ALE.
            judge_version: ALE toolchain version.
            lite_version: Whether to use the smaller development dataset.
            num_workers: Parallel test-case workers within each judge call.
            max_public_evaluations: Maximum public judge calls across all agents.
            max_llm_calls: Maximum completion calls across all agents, excluding provider retries.
            max_llm_tokens: Shared token budget, or None for unlimited tokens. An in-flight batch may exceed it.
            max_seconds: Round-start time limit excluding Docker setup. Started rounds finish judging all nodes.
            evaluate_private: Whether to privately evaluate the best accepted program once at the end.
            output_dir: Artifact directory, or None to disable saving. Must not contain an existing run.
            session_factory: Optional substitute for ``ale_bench.start``.

        Raises:
            ValueError: An identifier is empty or a budget or worker count is invalid.
        """
        if not problem_id or not code_language or not judge_version:
            raise ValueError("problem_id, code_language, and judge_version must be nonempty")

        for name, value in (
            ("num_workers", num_workers),
            ("max_public_evaluations", max_public_evaluations),
            ("max_llm_calls", max_llm_calls),
            ("max_llm_tokens", max_llm_tokens),
        ):
            if value is None and name == "max_llm_tokens":
                continue
            elif type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        if not math.isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError("max_seconds must be finite and positive")

        super().__init__(
            problem_id=problem_id,
            code_language=code_language,
            judge_version=judge_version,
            lite_version=lite_version,
            num_workers=num_workers,
            max_public_evaluations=max_public_evaluations,
            max_llm_calls=max_llm_calls,
            max_llm_tokens=max_llm_tokens,
            max_seconds=max_seconds,
            evaluate_private=evaluate_private,
        )
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self._session_factory = session_factory
        self._session = None
        self._started_at: float | None = None
        self._finished_at: float | None = None
        self._finalized = False
        self._closed = False
        self._output_ready = False
        self._round_index = 0
        self._problem_content: list[dict[str, Any]] = []
        self._latest: dict[str, ALESubmission] = {}
        self._best_by_agent: dict[str, ALESubmission] = {}
        self._evaluated: dict[str, ALESubmission] = {}
        self.submissions: list[ALESubmission] = []
        self.score_history: list[dict[str, int | float | None]] = []
        self.best_score_history: list[int | float | None] = []
        self.best_submission: ALESubmission | None = None
        self.final_result: dict[str, Any] | None = None
        self.score_type: str | None = None
        self.agent_names: dict[str, str | None] = {}
        self.graph_edges: list[tuple[str, str]] = []
        self.llm_calls = 0
        self.llm_tokens = 0
        self.missing_token_usage = 0
        self.public_evaluations = 0
        self.stop_reason: str | None = None

    @staticmethod
    def parse_response(response: str) -> str:
        """
        Extract one fenced program or a bare program without executing it.

        Args:
            response: Agent response containing the program.

        Returns:
            Program text with a trailing newline.

        Raises:
            ValueError: The response is empty or contains malformed or multiple code fences.
        """
        if not isinstance(response, str) or not response.strip():
            raise ValueError("Return a nonempty complete program")

        text = response.strip()

        if "```" in text:
            blocks = re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.DOTALL)

            if len(blocks) != 1 or text.count("```") != 2:
                raise ValueError("Return exactly one complete fenced program")

            text = blocks[0].strip()

        if not text:
            raise ValueError("The program is empty")

        return text + "\n"

    @staticmethod
    def _code_hash(code: str) -> str:
        return hashlib.sha256(code.encode()).hexdigest()

    def _time_expired(self) -> bool:
        return self._started_at is not None and time.monotonic() - self._started_at >= self.parameters["max_seconds"]

    @property
    @override
    def should_stop(self) -> bool:
        round_size = max(1, len(self.agent_names))

        if self.stop_reason is None:
            if self._time_expired():
                self.stop_reason = "max_seconds"
            elif self.llm_calls + round_size > self.parameters["max_llm_calls"]:
                self.stop_reason = "max_llm_calls"
            elif self.public_evaluations + round_size > self.parameters["max_public_evaluations"]:
                self.stop_reason = "max_public_evaluations"
            elif self.parameters["max_llm_tokens"] is not None and self.llm_tokens >= self.parameters["max_llm_tokens"]:
                self.stop_reason = "max_llm_tokens"

        return self.stop_reason is not None

    @override
    def on_task_start(self, agent_graph: "AgentGraph") -> None:
        if self._started_at is not None or self._closed:
            raise RuntimeError("ALEBenchTask instances cannot be reused")
        elif not agent_graph.agents:
            raise ValueError("ALE-Bench requires at least one agent")

        for budget in ("max_llm_calls", "max_public_evaluations"):
            if self.parameters[budget] < len(agent_graph.agents):
                raise ValueError(f"{budget} must cover every agent in a round ({len(agent_graph.agents)})")

        self._started_at = time.monotonic()
        self.agent_names = {agent.uuid: agent.name for agent in agent_graph.agents}
        self.graph_edges = [(source.uuid, target.uuid) for source, target in agent_graph.edges]

        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)

            artifacts = ("submissions.jsonl", "summary.json", "programs", "node_round_scores.csv")

            if any((self.output_dir / name).exists() for name in artifacts):
                raise ValueError("output_dir already contains an ALE run; choose a new directory")

            (self.output_dir / "programs").mkdir()
            self._output_ready = True

        factory = self._session_factory

        if factory is None:
            try:
                import ale_bench
            except ImportError as error:
                raise ImportError("Install ALE-Bench with: uv pip install -e '.[ale]'") from error

            ensure_ale_docker_image(self.parameters["code_language"], self.parameters["judge_version"])
            self._started_at = time.monotonic()
            factory = ale_bench.start

        self._session = factory(
            problem_id=self.parameters["problem_id"],
            lite_version=self.parameters["lite_version"],
            num_workers=self.parameters["num_workers"],
            maximum_num_call_public_eval=self.parameters["max_public_evaluations"],
            run_visualization_server=False,
        )
        problem = self._session.problem
        self.score_type = str(problem.metadata.score_type)

        if self.score_type not in ("minimize", "maximize"):
            raise ValueError(f"Unsupported ALE score type: {self.score_type}")

        if problem.statement_images:
            from ale_bench.utils import parse_statement

            self._problem_content = parse_statement(problem.statement, problem.statement_images, return_openai=True)
        else:
            self._problem_content = [{"type": "text", "text": problem.statement}]

        constraints = problem.constraints

        if hasattr(constraints, "model_dump"):
            constraints = constraints.model_dump(mode="json")

        self._problem_content = [
            *self._problem_content,
            {
                "type": "text",
                "text": "Constraints: " + json.dumps(constraints, default=str),
            },
        ]

        for agent in agent_graph.agents:
            agent.inbox.clear()

        self._run_round(agent_graph)

    def _describe(self, submission: ALESubmission | None) -> str:
        if submission is None:
            return "No submission yet."

        code = f"\n```\n{submission.code}```" if submission.code else ""

        return submission.feedback + code

    def _agent_state(self, agent: "Agent") -> str:
        latest, best = self._latest.get(agent.uuid), self._best_by_agent.get(agent.uuid)
        text = "Latest submission:\n" + self._describe(latest)

        if best is not None and (latest is None or best.code_hash != latest.code_hash):
            text += "\nBest accepted submission:\n" + self._describe(best)

        return text

    def _prompt(self, agent: "Agent", index: int) -> list[dict[str, Any]]:
        neighbors = (
            "\n\n".join(
                f"Neighbor {sender.name or sender.short_hash}:\n{message}"
                for sender, message in sorted(agent.inbox.messages.items(), key=lambda item: item[0].uuid)
            )
            or "No incoming neighbor submissions."
        )
        instruction = (
            f"Solve this algorithmic optimization problem in {self.parameters['code_language']} "
            f"for judge version {self.parameters['judge_version']}. {self.score_type.capitalize()} the absolute score. "
            "Return one complete program in a single fenced code block, without a claimed score. "
            "Programs are compiled and tested by ALE-Bench; respect the time and memory limits. "
            f"You are search agent {index}; explore your own approach and improve the strongest valid program "
            "available to you. Retain your best program if you cannot improve it; "
            "repair compilation/runtime errors.\n\n"
            f"Your state:\n{self._agent_state(agent)}\n\nIncoming neighbors:\n{neighbors}"
        )

        return [{"role": "user", "content": [*self._problem_content, {"type": "text", "text": instruction}]}]

    def _run_round(self, agent_graph: "AgentGraph") -> None:
        if self.should_stop:
            return

        futures = []

        for index, agent in enumerate(agent_graph.agents):
            self.llm_calls += 1
            futures.append(
                (agent, agent_graph.executor.submit(agent.completion, self._prompt(agent, index)))
            )

        wait([future for _, future in futures])
        error = None
        responses = []

        for agent, future in futures:
            try:
                response = future.result()
                responses.append((agent, response))
                tokens = _field(_field(response, "usage"), "total_tokens")

                if type(tokens) is int and tokens >= 0:
                    self.llm_tokens += tokens
                else:
                    self.missing_token_usage += 1

                    if self.parameters["max_llm_tokens"] is not None:
                        raise RuntimeError("Token budget requires provider total_tokens usage; response omitted it")
            except Exception as exception:
                if error is None:
                    error = exception

        if error is not None:
            raise error

        for agent, response in responses:
            submission = self._assess(agent.uuid, string_content(response))
            self._record(submission)

        self.score_history.append({key: value.score if value.valid else None for key, value in self._latest.items()})
        self.best_score_history.append(self.best_submission.score if self.best_submission else None)

    def _assess(self, agent_uuid: str, response: str) -> ALESubmission:
        empty = ALESubmission(agent_uuid, self._round_index, None, None, None, False, "")

        try:
            code = self.parse_response(response)
        except ValueError as error:
            return replace(empty, status="INVALID_SUBMISSION", feedback=f"Invalid submission: {error}")

        code_hash = self._code_hash(code)

        if code_hash in self._evaluated:
            return replace(
                self._evaluated[code_hash], agent_uuid=agent_uuid, round_index=self._round_index, cached=True
            )

        submission = replace(empty, code=code, code_hash=code_hash)

        if self.public_evaluations >= self.parameters["max_public_evaluations"]:
            raise RuntimeError("Round admission did not reserve enough public evaluations")

        self.public_evaluations += 1
        result = self._session.public_eval(
            code,
            code_language=self.parameters["code_language"],
            judge_version=self.parameters["judge_version"],
        )
        status = str(result.overall_judge_result)

        if status == "INTERNAL_ERROR":
            raise RuntimeError("ALE-Bench reported an internal judge error")

        score = result.overall_absolute_score
        valid = status == "ACCEPTED" and isinstance(score, (int, float)) and math.isfinite(score)
        cases = result.case_results
        runtime = sum(case.execution_time for case in cases)
        statuses = dict(Counter(str(case.judge_result) for case in cases))
        feedback = (
            f"Verified public result: {status}; absolute score={score} ({self.score_type}); "
            f"total execution time={runtime:.3f}s; cases={statuses}."
        )
        errors = [case for case in cases if str(case.judge_result) != "ACCEPTED"]

        for index, case in enumerate(errors[:3]):
            feedback += f"\nFailure {index + 1}: {case.message[:2000]}\n{(case.error_str or '')[:2000]}"

        submission = replace(
            submission, score=score, valid=valid, execution_time=runtime, feedback=feedback, status=status
        )
        self._evaluated[code_hash] = submission

        return submission

    def _better(self, candidate: ALESubmission, previous: ALESubmission | None) -> bool:
        if not candidate.valid:
            return False
        elif previous is None:
            return True

        return candidate.score < previous.score if self.score_type == "minimize" else candidate.score > previous.score

    def _record(self, submission: ALESubmission) -> None:
        self.submissions.append(submission)
        self._latest[submission.agent_uuid] = submission

        if self._better(submission, self._best_by_agent.get(submission.agent_uuid)):
            self._best_by_agent[submission.agent_uuid] = submission

        if self._better(submission, self.best_submission):
            self.best_submission = submission

        if self._output_ready:
            record = asdict(submission)
            record.pop("code")

            if submission.code is not None:
                path = self.output_dir / "programs" / f"{submission.code_hash}.txt"

                if not path.exists():
                    path.write_text(submission.code)

            with (self.output_dir / "submissions.jsonl").open("a") as output:
                output.write(json.dumps(record) + "\n")

    @override
    def on_next_round(self, agent_graph: "AgentGraph") -> None:
        if self.should_stop:
            return

        self._round_index += 1
        states = {agent.uuid: self._agent_state(agent) for agent in agent_graph.agents}

        for agent in agent_graph.agents:
            agent.inbox.clear()

        agent_graph.propagate(lambda agent, neighbors: agent.send_all(states[agent.uuid], neighbors))
        self._run_round(agent_graph)

    @override
    def on_task_end(self, agent_graph: "AgentGraph") -> None:
        if self._finalized:
            return

        if self.best_submission is not None and self.parameters["evaluate_private"]:
            result, rank, performance = self._session.private_eval(
                self.best_submission.code,
                code_language=self.parameters["code_language"],
                judge_version=self.parameters["judge_version"],
            )
            self.final_result = {
                "score": result.overall_absolute_score,
                "status": str(result.overall_judge_result),
                "rank": rank,
                "performance": performance,
                "lite_version": self.parameters["lite_version"],
            }

        self._finalized = True

        if not self.should_stop:
            self.stop_reason = "rounds_complete"

    @property
    def node_round_scores(self) -> list[dict[str, Any]]:
        """
        Report each node's current and best accepted public score after each round.

        Returns:
            Rows identified by round index and node UUID, including names and judge status.
            Round zero is initial generation. Missing or unaccepted submissions have a null score.
        """
        submissions = {(entry.round_index, entry.agent_uuid): entry for entry in self.submissions}
        rounds = sorted(set(range(len(self.score_history))) | {entry.round_index for entry in self.submissions})
        best_by_agent: dict[str, ALESubmission] = {}
        rows = []

        for round_index in rounds:
            for agent_uuid, agent_name in self.agent_names.items():
                submission = submissions.get((round_index, agent_uuid))

                if submission is not None and self._better(submission, best_by_agent.get(agent_uuid)):
                    best_by_agent[agent_uuid] = submission

                best = best_by_agent.get(agent_uuid)
                rows.append(
                    {
                        "round_index": round_index,
                        "agent_uuid": agent_uuid,
                        "agent_name": agent_name,
                        "score": submission.score if submission is not None and submission.valid else None,
                        "best_score": best.score if best is not None else None,
                        "status": submission.status if submission is not None else "NO_SUBMISSION",
                        "cached": submission.cached if submission is not None else False,
                    }
                )

        return rows

    @property
    def report(self) -> dict[str, Any]:
        """Run configuration, budget usage, score histories, and final judge results."""
        elapsed = 0.0 if self._started_at is None else (self._finished_at or time.monotonic()) - self._started_at

        return {
            "parameters": self.parameters,
            "score_type": self.score_type,
            "agents": self.agent_names,
            "edges": self.graph_edges,
            "status": "complete" if self._finalized else "incomplete",
            "stop_reason": self.stop_reason,
            "llm_calls": self.llm_calls,
            "llm_tokens": self.llm_tokens,
            "missing_token_usage": self.missing_token_usage,
            "public_evaluations": self.public_evaluations,
            "elapsed_seconds": elapsed,
            "score_history": self.score_history,
            "node_round_scores": self.node_round_scores,
            "best_score_history": self.best_score_history,
            "best_public_score": self.best_submission.score if self.best_submission else None,
            "best_code_hash": self.best_submission.code_hash if self.best_submission else None,
            "final_private_result": self.final_result,
        }

    @override
    def close(self) -> None:
        """Close the judge session and save collected results; repeated calls are safe."""
        if self._closed:
            return

        self._closed = True
        session, self._session = self._session, None

        try:
            if session is not None:
                session.close()
        finally:
            if self._finished_at is None:
                self._finished_at = time.monotonic()

            if self._output_ready:
                (self.output_dir / "summary.json").write_text(json.dumps(self.report, indent=2) + "\n")

                with (self.output_dir / "node_round_scores.csv").open("w", newline="") as output:
                    writer = csv.DictWriter(
                        output,
                        fieldnames=(
                            "round_index", "agent_uuid", "agent_name", "score", "best_score", "status", "cached"
                        ),
                    )
                    writer.writeheader()
                    writer.writerows(self.node_round_scores)

                if self.best_submission is not None:
                    (self.output_dir / "best_program.txt").write_text(self.best_submission.code)

    @property
    @override
    def default_evaluators(self) -> list[Evaluator[ChatHistory]]:
        """Public score, validity, runtime, and improvement metrics using cached judge results."""
        return [_ALEEvaluator(self, metric) for metric in ("score", "valid", "execution_time", "improvement")]


class _ALEEvaluator:
    def __init__(self, task: ALEBenchTask, metric: str) -> None:
        self.task, self.metric = task, metric
        self.name = "ale_public_" + metric

    def evaluate(self, history: ChatHistory) -> Metric:
        def lookup(message):
            try:
                code = self.task.parse_response(string_content(message))
            except (ValueError, TypeError):
                return None

            return self.task._evaluated.get(self.task._code_hash(code))

        submission = lookup(history[-1]) if history else None
        value = None

        if self.metric == "valid":
            value = bool(submission and submission.valid)
        elif submission is not None:
            if self.metric == "score":
                value = submission.score if submission.valid else None
            elif self.metric == "execution_time":
                value = submission.execution_time
            elif submission.valid:
                for message in history:
                    if _field(message, "role") == "assistant":
                        initial = lookup(message)

                        if initial is not None and initial.valid:
                            sign = -1 if self.task.score_type == "minimize" else 1
                            value = sign * (submission.score - initial.score)
                            break

        return Metric(
            name=self.name, value=value, description=submission.feedback if submission else "No judged program"
        )
