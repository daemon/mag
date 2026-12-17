from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import override, TYPE_CHECKING, Any
import csv
import hashlib
import json
import re
import subprocess
import tempfile
import time

from ..chat.message import ChatHistory, string_content
from ..evaluate import Evaluator, Metric
from ._base import Task


if TYPE_CHECKING:
    from ..chat import Agent
    from ..graph import AgentGraph


# AtCoder's g++ has <bits/stdc++.h>, which most contest code includes. Clang lacks it, so the build folder has this
# one, which compilers search after their own (-idirafter): g++ still uses its own.
BITS_STDCXX = "".join(f"#include <{header}>\n" for header in (
    "algorithm", "any", "array", "atomic", "bit", "bitset", "cassert", "cctype", "cerrno", "cfloat", "charconv",
    "chrono", "cinttypes", "climits", "clocale", "cmath", "compare", "complex", "concepts", "condition_variable",
    "csetjmp", "csignal", "cstdarg", "cstddef", "cstdint", "cstdio", "cstdlib", "cstring", "ctime", "cwchar", "cwctype",
    "deque", "exception", "forward_list", "fstream", "functional", "future", "initializer_list", "iomanip", "ios",
    "iosfwd", "iostream", "istream", "iterator", "limits", "list", "locale", "map", "memory", "mutex", "new",
    "numbers", "numeric", "optional", "ostream", "queue", "random", "ranges", "ratio", "regex", "set", "span",
    "sstream", "stack", "stdexcept", "streambuf", "string", "string_view", "system_error", "thread", "tuple",
    "type_traits", "typeindex", "typeinfo", "unordered_map", "unordered_set", "utility", "valarray", "variant",
    "vector",
))


class ALEBenchTask(Task):
    """
    Heuristic optimization on one ALE-Bench problem (an AtCoder Heuristic Contest) with neighbor-only sharing.

    Agents write a C++20 program for the problem. It runs on the first num_cases private test cases, which the
    contest's generator makes from ALE-Bench's seeds, and is scored by the contest's relative score: on each case, the
    best contestant's absolute score (or the program's, if better) over the program's, the other way round for
    maximization, with 0 for wrong answers, runtime errors and time-outs. problem_dir is an extracted ALE-Bench problem
    whose tools are built (cargo build --release in its tools folder).

    Use one task instance per run. score_history records each agent UUID's score after initialization and each round
    (None for responses without a code block), and usage_history the tokens of each call. initial_responses, one per
    agent, replace the round-0 completions, so that runs on different graphs can start from the same programs.
    """

    name = "ale_bench"
    improve_instruction = (
        "Improve the strongest valid program available to you. You may combine ideas from different programs. "
        "Return one complete program in a single ```cpp code block; keep a previous valid program if you cannot "
        "improve it. Repair any program that failed to compile, failed or timed out."
    )

    def __init__(
        self,
        *,
        problem_dir: str,
        num_cases: int = 50,
        num_workers: int = 4,
        initial_responses: list[str] | None = None,
    ) -> None:
        self.tools = Path(problem_dir, "tools", "target", "release").resolve()
        if not Path(problem_dir, "data.json").is_file():
            raise ValueError(f"No ALE-Bench problem in {problem_dir}")
        elif not (self.tools / "gen").is_file() or not (self.tools / "vis").is_file():
            raise ValueError(f"Build the tools first: cargo build --release in {Path(problem_dir, 'tools')}")

        data = json.loads(Path(problem_dir, "data.json").read_text())
        if data["metadata"].get("problem_type") != "batch":
            raise ValueError("Only batch problems are supported; reactive ones need the contest's interactive judge")
        elif data["metadata"].get("relative_score_type") not in ("min", "max"):
            raise ValueError("Only problems with min or max relative scores are supported")

        self.minimize = data["metadata"]["relative_score_type"] == "min"
        self.time_limit = data["constraints"]["time_limit"]
        self.statement = Path(problem_dir, "statement_en.md").read_text()
        self.num_workers = num_workers
        seeds = data["seeds"]["private"][:num_cases]
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "seeds.txt").write_text("".join(f"{seed}\n" for seed in seeds))
            Path(folder, "in").mkdir()
            subprocess.run([self.tools / "gen", "seeds.txt"], cwd=folder, check=True, capture_output=True)
            self.inputs = [Path(folder, "in", f"{index:04d}.txt").read_text() for index in range(len(seeds))]

        # One row per contestant and one column per private case; failed cases are negative.
        with open(Path(problem_dir, "relative_results.csv")) as f:
            rows = [[int(score) for score in row[:num_cases]] for row in list(csv.reader(f))[1:]]

        pick = min if self.minimize else max
        self.best = [pick(score for score in case if score > 0) for case in zip(*rows)]
        self.initial_responses = initial_responses
        self.score_history: list[dict[str, float | None]] = []
        self.usage_history: list[dict[str, tuple[int, int] | None]] = []
        self.best_score: float | None = None
        self.best_code: str | None = None
        self._best_by_agent: dict[str, tuple[str, float]] = {}
        self._evaluations: dict[str, tuple[float, str]] = {}
        super().__init__(problem_dir=problem_dir, num_cases=num_cases, num_workers=num_workers)

    def _run_case(self, folder: str, index: int) -> tuple[int | None, str]:
        input_file, output_file = Path(folder, f"{index:04d}.in"), Path(folder, f"{index:04d}.out")
        input_file.write_text(self.inputs[index])
        start = time.perf_counter()
        try:
            with input_file.open() as stdin, output_file.open("w") as stdout:
                run = subprocess.run(
                    ["./a.out"], cwd=folder, stdin=stdin, stdout=stdout, stderr=subprocess.DEVNULL,
                    timeout=self.time_limit + 1,
                )
        except subprocess.TimeoutExpired:
            return None, "time limit exceeded"

        seconds = time.perf_counter() - start
        if seconds > self.time_limit:
            return None, f"time limit exceeded ({seconds:.2f} s)"
        elif run.returncode != 0:
            return None, f"runtime error (exit code {run.returncode})"

        judged = subprocess.run([self.tools / "vis", input_file, output_file], cwd=folder, capture_output=True, text=True)
        scores = re.findall(r"Score = (\d+)", judged.stdout + judged.stderr)
        if not scores or int(scores[-1]) == 0:
            return None, "wrong answer"

        return int(scores[-1]), f"{seconds:.2f} s"

    def _relative(self, index: int, score: int) -> float:
        best = self.best[index]

        return min(best, score) / score if self.minimize else score / max(best, score)

    def _run(self, code: str) -> tuple[float, str]:
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "Main.cpp").write_text(code)
            Path(folder, "bits").mkdir()
            Path(folder, "bits", "stdc++.h").write_text(BITS_STDCXX)
            compiled = subprocess.run(
                ["c++", "-std=c++20", "-O2", "-idirafter", ".", "-o", "a.out", "Main.cpp"],
                cwd=folder,
                capture_output=True,
                text=True,
            )
            if compiled.returncode != 0:
                return 0.0, f"Compile error:\n{compiled.stderr[-2000:]}\nAvg Score 0.0000"

            with ThreadPoolExecutor(self.num_workers) as executor:
                results = list(executor.map(partial(self._run_case, folder), range(len(self.inputs))))

        relative = [0.0 if score is None else self._relative(index, score) for index, (score, _) in enumerate(results)]
        lines = [
            f"case {index} -> {status}" if score is None
            else f"case {index} -> absolute score {score}, relative score {relative[index]:.3f}, {status}"
            for index, (score, status) in enumerate(results)
        ]
        score = sum(relative) / len(relative)

        return score, (
            "Test results (a relative score of 1 matches the best contestant):\n" + "\n".join(lines)
            + f"\nAvg Score {score:.4f}"
        )

    def _evaluate(self, code: str) -> tuple[float, str]:
        key = hashlib.sha256(code.encode()).hexdigest()
        if key not in self._evaluations:
            self._evaluations[key] = self._run(code)

        return self._evaluations[key]

    def parse_response(self, response: str) -> str:
        """Return the first ```cpp code block."""
        if not isinstance(response, str):
            raise ValueError("Response must contain text")

        blocks = re.findall(r"```cpp\s*(.*?)\s*```", response, re.DOTALL)
        if not blocks:
            raise ValueError("Return one complete program in a ```cpp code block")

        return blocks[0]

    def _assess(self, response: str) -> tuple[str | None, float | None, str]:
        try:
            code = self.parse_response(response)
        except ValueError as error:
            return None, None, f"Invalid submission: {error}. Response: {str(response)[:200]!r}"

        score, feedback = self._evaluate(code)

        return code, score, f"Submitted program:\n```cpp\n{code}\n```\n{feedback}"

    def _record_scores(self, agent_graph: "AgentGraph", results: dict["Agent", Any]) -> None:
        scores = {}
        usage = {}
        for agent in agent_graph.agents:
            code, score, _ = self._assess(agent.last_message_content())
            scores[agent.uuid] = score
            tokens = getattr(results.get(agent), "usage", None)
            usage[agent.uuid] = None if tokens is None else (tokens.prompt_tokens, tokens.completion_tokens)
            if score is None:
                continue

            previous = self._best_by_agent.get(agent.uuid)
            if previous is None or score > previous[1]:
                self._best_by_agent[agent.uuid] = (code, score)
            if self.best_score is None or score > self.best_score:
                self.best_code, self.best_score = code, score

        self.score_history.append(scores)
        self.usage_history.append(usage)

    def _feedback(self, agent: "Agent") -> str:
        code, _, feedback = self._assess(agent.last_message_content())
        best = self._best_by_agent.get(agent.uuid)
        if best is not None and best[0] != code:
            feedback += f"\nBest submission by this agent (score {best[1]:.4f}):\n```cpp\n{best[0]}\n```"

        return feedback

    def _problem(self) -> str:
        return (
            "You are an expert in heuristic optimization contests. Solve the following AtCoder Heuristic Contest "
            f"problem:\n\n{self.statement}\n\n"
            "Write a C++20 program that reads one test case from standard input and writes its answer to standard "
            "output. It is compiled with `c++ -std=c++20 -O2` against the standard library only: "
            "<bits/stdc++.h> works, but the AtCoder Library and Boost are not available. Each test case has a "
            f"{self.time_limit:g}-second time limit; aim for the best possible score within it. Enclose all your code "
            "within a code block: ```cpp ... ```.\n"
        )

    @override
    def on_task_start(self, agent_graph: "AgentGraph") -> None:
        self.score_history.clear()
        self.usage_history.clear()
        self._best_by_agent.clear()
        self.best_score = self.best_code = None
        problem = self._problem()
        for agent in agent_graph.agents:
            agent.inbox.clear()

        if self.initial_responses is None:
            results = agent_graph.map(lambda agent: agent.completion([dict(role="user", content=problem)]))
        else:
            results = {}
            for agent, response in zip(agent_graph.agents, self.initial_responses, strict=True):
                agent.messages.extend([dict(role="user", content=problem), dict(role="assistant", content=response)])

        self._record_scores(agent_graph, results)

    @override
    def on_next_round(self, agent_graph: "AgentGraph") -> None:
        feedback = {agent.uuid: self._feedback(agent) for agent in agent_graph.agents}
        for agent in agent_graph.agents:
            agent.inbox.clear()

        # Finish all sends before starting completions, so every agent sees the
        # same completed round. Keep the directed communication topology intact.
        agent_graph.propagate(lambda agent, neighbors: agent.send_all(feedback[agent.uuid], neighbors))
        problem = self._problem()

        def improve(agent: "Agent"):
            neighbors = "\n\n".join(
                f"Neighbor {sender.short_hash}:\n{message}"
                for sender, message in sorted(agent.inbox.messages.items(), key=lambda item: item[0].uuid)
            ) or "No incoming neighbor proposals."
            prompt = (
                problem + f"\nYour feedback:\n{feedback[agent.uuid]}\n\nIncoming neighbor proposals:\n{neighbors}\n\n"
                + self.improve_instruction
            )

            return agent.completion([dict(role="user", content=prompt)])

        results = agent_graph.map(improve)
        self._record_scores(agent_graph, results)

    @property
    @override
    def default_evaluators(self) -> list[Evaluator[ChatHistory]]:
        return [_ALEBenchEvaluator(self)]


class _ALEBenchEvaluator:
    name = "ale_bench_score"

    def __init__(self, task: ALEBenchTask) -> None:
        self.task = task

    def evaluate(self, history: ChatHistory) -> Metric[float | None]:
        if not history:
            return Metric(name=self.name, value=None, description="No submission")

        _, score, feedback = self.task._assess(string_content(history[-1]))

        return Metric(name=self.name, value=score, description=feedback)
