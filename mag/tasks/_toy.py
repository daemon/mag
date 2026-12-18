from typing import override, Self, TYPE_CHECKING, Iterable
import json
import random

from ..chat.message import ChatHistory, string_content
from ..evaluate import Evaluator, Metric
from ._base import Task


if TYPE_CHECKING:
    from ..chat import Agent
    from ..graph import AgentGraph


TOPICS = [
    "a cat",
    "a house",
    "a plane",
    "a man and a dog",
    "a computer",
    "a shrub",
]


class ShortStoryTask(Task):
    name = "short_story"

    @override
    def on_task_start(self, agent_graph: "AgentGraph") -> None:
        agent_graph.broadcast([
            dict(role="user", content=f"Write a {self.parameters['num_words']}-word story about {self.parameters['topic']}.")
        ])
    
    @override
    def on_next_round(self, agent_graph: "AgentGraph") -> None:
        for agent in agent_graph.agents:
            agent.inbox.clear()

        instruction = (
            "Pick the most interesting story that you have seen so far (including your own) and make it "
            f"even more interesting. Keep it at 100 words or less about {self.parameters['topic']}. Respond with the story only."
        )

        agent_graph.propagate(lambda agent, neighbors: agent.send_all(agent.last_message_content(), neighbors))
        agent_graph.map(lambda agent: agent.completion([
            dict(role="user", content=agent.inbox.format(instruction=instruction))
        ]))
    
    @override
    @classmethod
    def generate(cls, num_words: int = 50) -> Self:
        return cls(topic=random.choice(TOPICS), num_words=num_words)


class MaxCutTask(Task):
    """
    Iterative weighted Max-Cut with exact feedback and neighbor-only sharing.

    The optimization graph is separate from the agents' communication graph.
    Agents assign each vertex to side 0 or 1, maximizing the weight of edges
    crossing the partition. Defaults use 40 vertices for a sizable discrete
    search space with interacting cycles. No optimizer or known optimum is
    supplied to agents.

    Use one task instance per run. score_history records each agent UUID's
    submitted score after initialization and each round (None for invalid
    responses). best_score/best_partition retain the best valid submission.
    These global statistics are for the caller; agents only see their own and
    their incoming neighbors' candidates. Scores are weights, not optimality
    percentages: total_weight is only a loose upper bound.
    """

    name = "max_cut"

    def __init__(
        self,
        *,
        num_vertices: int,
        edges: Iterable[tuple[int, int, int]],
        seed: int | None = None,
    ) -> None:
        if type(num_vertices) is not int or num_vertices < 2:
            raise ValueError("num_vertices must be an integer of at least 2")

        weights = {}
        for u, v, weight in edges:
            if any(type(vertex) is not int or not 0 <= vertex < num_vertices for vertex in (u, v)) or u == v:
                raise ValueError("Edges must join distinct integer vertices in [0, num_vertices)")
            elif type(weight) is not int or weight <= 0:
                raise ValueError("Edge weights must be positive integers")

            key = (min(u, v), max(u, v))
            if key in weights:
                raise ValueError(f"Duplicate undirected edge: {key}")

            weights[key] = weight

        if not weights:
            raise ValueError("At least one edge is required")

        self.num_vertices = num_vertices
        self.edges = tuple((u, v, weight) for (u, v), weight in sorted(weights.items()))
        self.total_weight = sum(weights.values())
        self.score_history: list[dict[str, int | None]] = []
        self.best_score: int | None = None
        self.best_partition: str | None = None
        self._best_by_agent: dict[str, tuple[str, int]] = {}
        super().__init__(num_vertices=num_vertices, edges=self.edges, seed=seed)

    def score(self, partition: str) -> int:
        """Return the exact cut weight; malformed partitions raise ValueError."""
        if not isinstance(partition, str) or len(partition) != self.num_vertices or set(partition) - {"0", "1"}:
            raise ValueError(f"partition must be a string of exactly {self.num_vertices} binary digits")

        return sum(weight for u, v, weight in self.edges if partition[u] != partition[v])

    def parse_response(self, response: str) -> str:
        """Accept a JSON partition object or bare bitstring, optionally fenced."""
        if not isinstance(response, str):
            raise ValueError("Response must contain text")

        text = response.strip()
        lines = text.splitlines()
        if len(lines) >= 3 and lines[0] in ("```", "```json") and lines[-1] == "```":
            text = "\n".join(lines[1:-1]).strip()

        if text and not set(text) - {"0", "1"}:
            partition = text
        else:
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as error:
                raise ValueError('Return only {"partition": "..."} with one binary digit per vertex') from error

            partition = payload.get("partition") if isinstance(payload, dict) else payload

        self.score(partition)

        return partition

    def _assess(self, response: str) -> tuple[str | None, int | None, str]:
        try:
            partition = self.parse_response(response)
        except ValueError as error:
            return None, None, f"Invalid submission: {error}. Response: {str(response)[:200]!r}"

        score = self.score(partition)

        return partition, score, f"Verified cut weight: {score}. Partition: {partition}"

    def _record_scores(self, agent_graph: "AgentGraph") -> None:
        scores = {}
        for agent in agent_graph.agents:
            partition, score, _ = self._assess(agent.last_message_content())
            scores[agent.uuid] = score
            if score is None:
                continue

            previous = self._best_by_agent.get(agent.uuid)
            if previous is None or score > previous[1]:
                self._best_by_agent[agent.uuid] = (partition, score)
            if self.best_score is None or score > self.best_score:
                self.best_partition, self.best_score = partition, score

        self.score_history.append(scores)

    def _feedback(self, agent: "Agent") -> str:
        feedback = self._assess(agent.last_message_content())[2]
        best = self._best_by_agent.get(agent.uuid)
        if best is not None:
            feedback += f"\nBest submission by this agent: partition={best[0]}, verified cut weight={best[1]}."

        return feedback

    def _problem(self) -> str:
        return (
            f"Solve weighted Max-Cut on vertices 0 through {self.num_vertices - 1}. "
            "Assign every vertex to side 0 or 1. Maximize the sum of weights of undirected edges whose "
            "endpoints have different sides. Each edge counts once. There is no balance constraint. "
            "Flipping every bit gives an equivalent cut.\n"
            f"Edges [u,v,weight]: {json.dumps(self.edges, separators=(',', ':'))}\n"
            f"Total edge weight is {self.total_weight}; this is only an upper bound, not a known optimum.\n"
            f'Return only {{"partition": "<exactly {self.num_vertices} binary digits>"}}. '
            "Character i assigns vertex i. Do not output a claimed score or commentary.\n"
        )

    @override
    def on_task_start(self, agent_graph: "AgentGraph") -> None:
        self.score_history.clear()
        self._best_by_agent.clear()
        self.best_score = self.best_partition = None
        prompts = {}
        problem = self._problem()
        for index, agent in enumerate(agent_graph.agents):
            agent.inbox.clear()
            # Reproducible, distinct search seeds without touching global RNG or
            # performing optimization on behalf of the agents.
            rng = random.Random(repr((self.edges, index)))
            initial = "0" + "".join(rng.choice("01") for _ in range(self.num_vertices - 1))
            prompts[agent.uuid] = (
                problem + f"Your random starting partition is {initial}, with verified cut weight {self.score(initial)}. "
                "Find a better partition by considering which vertex moves increase the cut weight. "
                "You may replace the starting partition entirely."
            )

        agent_graph.map(lambda agent: agent.completion([dict(role="user", content=prompts[agent.uuid])]))
        self._record_scores(agent_graph)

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
                "Improve the strongest valid partition available to you. Consider multi-vertex moves or combining "
                "good parts of different partitions to escape single-vertex local optima. Return your best complete "
                "partition; keep a previous valid candidate if you cannot improve it. Repair any invalid submission."
            )

            return agent.completion([dict(role="user", content=prompt)])

        agent_graph.map(improve)
        self._record_scores(agent_graph)

    @property
    @override
    def default_evaluators(self) -> list[Evaluator[ChatHistory]]:
        return [_MaxCutEvaluator(self)]

    @override
    @classmethod
    def generate(
        cls,
        num_vertices: int = 40,
        edge_probability: float = 0.25,
        max_weight: int = 20,
        seed: int | None = None,
    ) -> Self:
        """Generate a connected weighted graph: random tree plus extra edges.

        edge_probability is the probability of adding each non-tree edge.
        Increase vertex count/density to make the search harder. A fixed seed
        reproduces the problem independently of agent UUIDs and global RNG.
        """
        if type(num_vertices) is not int or num_vertices < 2:
            raise ValueError("num_vertices must be an integer of at least 2")
        elif not 0 <= edge_probability <= 1:
            raise ValueError("edge_probability must be between 0 and 1")
        elif type(max_weight) is not int or max_weight < 1:
            raise ValueError("max_weight must be a positive integer")

        rng = random.Random(seed)
        weights = {(rng.randrange(v), v): rng.randint(1, max_weight) for v in range(1, num_vertices)}
        for u in range(num_vertices):
            for v in range(u + 1, num_vertices):
                if (u, v) not in weights and rng.random() < edge_probability:
                    weights[u, v] = rng.randint(1, max_weight)

        return cls(num_vertices=num_vertices, edges=[(*edge, weight) for edge, weight in weights.items()], seed=seed)


class _MaxCutEvaluator:
    name = "max_cut_weight"

    def __init__(self, task: MaxCutTask) -> None:
        self.task = task

    def evaluate(self, history: ChatHistory) -> Metric[int | None]:
        if not history:
            return Metric(name=self.name, value=None, description="No submission")

        _, score, feedback = self.task._assess(string_content(history[-1]))

        return Metric(name=self.name, value=score, description=feedback)
