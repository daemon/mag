import argparse
import itertools
import json
import os

from ..chat import (
    Agent,
    ClaudeCodeCompletionInitializer,
    azure_initializer,
    completion,
    rate_limit,
    retry,
)
from ..graph import AgentGraph, AgentGraphRunner
from ..tasks import ALEBenchTask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-agents", "-n", type=int, default=9)
    parser.add_argument(
        "--topology",
        "-t",
        type=str,
        default="complete",
        choices=["complete", "star", "ring", "mesh", "random", "single", "tree", "wheel", "circulant", "ramanujan"]
    )
    parser.add_argument("--degree", "-d", type=int, default=4)
    parser.add_argument("--num-rounds", "-r", type=int, default=5)
    parser.add_argument("--problem-dir", type=str, required=True)
    parser.add_argument("--num-cases", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--model", "-m", type=str, default="claude-sonnet-5-5")
    parser.add_argument("--effort", type=str, default="medium")
    parser.add_argument("--initial-from", type=str, default=None)
    parser.add_argument("--output", "-o", type=str, required=True)
    args = parser.parse_args()
    range_iter = iter(itertools.count())
    initial_responses = None
    if args.initial_from is not None:
        with open(args.initial_from) as f:
            initial_responses = json.load(f)["responses"][0]

    # azure/<deployment> goes through Azure, as in respond_agent_graph; other models through the Claude Code CLI.
    if args.model.startswith("azure/"):
        initializer, initializer_kwargs = azure_initializer, dict(
            credential_type="cli",
            model=args.model,
            api_base=os.environ["AZURE_API_BASE"],
            reasoning_effort=args.effort,
            api_version="2025-04-01-preview",
            max_tokens=16000,
            temperature=1.0,
        )
    else:
        initializer, initializer_kwargs = ClaudeCodeCompletionInitializer, dict(model=args.model, effort=args.effort)

    graph = AgentGraph.construct(
        topology=args.topology,
        degree=args.degree,
        num_threads=args.num_agents,
        num_nodes=args.num_agents,
        node_factory=lambda: Agent(
            name=f"agent_{next(range_iter)}",
            completion=rate_limit(
                retry(completion(
                    initializer=initializer(**initializer_kwargs)
                )),
                max_requests=850,
                max_tokens=850000,
            ),
        )
    )
    task = ALEBenchTask(
        problem_dir=args.problem_dir,
        num_cases=args.num_cases,
        num_workers=args.num_workers,
        initial_responses=initial_responses,
    )
    runner = AgentGraphRunner()
    graphs = runner.run_task(graph, task, num_rounds=args.num_rounds).result()
    names = {agent.uuid: agent.name for agent in graph.agents}

    for i, scores in enumerate(task.score_history):
        print(f"Round {i}: " + "  ".join(f"{names[uuid]}={score}" for uuid, score in scores.items()))

    with open(args.output, "w") as f:
        json.dump(
            dict(
                config=vars(args),
                agents=[agent.name for agent in graph.agents],
                # Sender to receiver, the direction in which propagate sends messages.
                edges=[[sender.name, receiver.name] for sender in graph.agents for receiver in graph.neighbors(sender)],
                score_history=[{names[uuid]: score for uuid, score in scores.items()} for scores in task.score_history],
                usage_history=[{names[uuid]: tokens for uuid, tokens in usage.items()} for usage in task.usage_history],
                responses=[[agent.last_message_content() for agent in round_graph.agents] for round_graph in graphs],
            ),
            f,
            indent=1,
        )


if __name__ == "__main__":
    main()
