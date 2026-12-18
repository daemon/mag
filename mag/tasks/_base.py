import os
import sys
from contextlib import ExitStack
from typing import Self, TYPE_CHECKING, Any, override

from ..chat.message import ChatHistory
from ..evaluate import Evaluator


if TYPE_CHECKING:
    from ..graph import AgentGraph


class Task:
    def __init__(self, **parameters: Any) -> None:
        self.parameters = parameters or {}

    @property
    def name(self) -> str:
        raise NotImplementedError

    @property
    def default_evaluators(self) -> list[Evaluator[ChatHistory]]:
        return []

    def on_task_start(self, agent_graph: "AgentGraph") -> None:
        pass

    def on_next_round(self, agent_graph: "AgentGraph") -> None:
        pass

    def on_task_end(self, agent_graph: "AgentGraph") -> None:
        pass

    @property
    def should_stop(self) -> bool:
        """Whether the runner should finish before starting another round."""
        return False

    def close(self) -> None:
        """Release task resources, including after a failed start or round."""
        pass

    @classmethod
    def generate(cls, **parameters: Any) -> Self:
        """Creates a new task with random parameters. Subclasses should override this method."""
        return cls(**parameters)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, parameters={self.parameters})"


class ChainedTask(Task):
    def __init__(self, tasks: list[Task]) -> None:
        self.tasks = tasks

    @override
    def on_task_start(self, agent_graph: "AgentGraph") -> None:
        for task in self.tasks:
            task.on_task_start(agent_graph)

    @override
    def on_next_round(self, agent_graph: "AgentGraph") -> None:
        for task in self.tasks:
            task.on_next_round(agent_graph)

    @override
    def on_task_end(self, agent_graph: "AgentGraph") -> None:
        for task in self.tasks:
            task.on_task_end(agent_graph)

    @property
    @override
    def should_stop(self) -> bool:
        return any(task.should_stop for task in self.tasks)

    @property
    @override
    def default_evaluators(self) -> list[Evaluator[ChatHistory]]:
        return [evaluator for task in self.tasks for evaluator in task.default_evaluators]

    @override
    def close(self) -> None:
        with ExitStack() as stack:
            for task in self.tasks:
                stack.callback(task.close)

    @override
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(tasks={self.tasks})"


def chain_tasks(*tasks: Task) -> ChainedTask:
    return ChainedTask(tasks)


class MessagePrinter(Task):
    _COLORS = (96, 92, 95, 93, 94, 91, 36, 32, 35, 33, 34, 31)

    def __init__(self, *, color: bool | None = None, **parameters: Any) -> None:
        super().__init__(**parameters)
        self.color = color
        self._agent_colors: dict[str, int] = {}

    def _print_messages(self, agent_graph: "AgentGraph") -> None:
        use_color = self.color

        if use_color is None:
            use_color = sys.stdout.isatty() and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"

        for agent in agent_graph.agents:
            color = self._agent_colors.setdefault(agent.uuid, self._COLORS[len(self._agent_colors) % len(self._COLORS)])
            name = agent.name or agent.short_hash
            message = agent.last_message_content() if agent.messages else "(no response)"

            if use_color:
                text = f"\033[1;{color}m{name}:\033[0m \033[{color}m{message}\033[0m"
            else:
                text = f"{name}: {message}"

            print(text, end="\n\n", flush=True)

    def on_task_start(self, agent_graph: "AgentGraph") -> None:
        self._print_messages(agent_graph)

    def on_next_round(self, agent_graph: "AgentGraph") -> None:
        self._print_messages(agent_graph)

    def on_task_end(self, agent_graph: "AgentGraph") -> None:
        self._print_messages(agent_graph)
