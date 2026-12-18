import argparse
import itertools
import json
import os
from pathlib import Path
import uuid

from ..chat import (
    Agent,
    azure_initializer,
    completion,
    rate_limit,
    retry,
)
from ..graph import AgentGraph, AgentGraphRunner
from ..tasks import ALEBenchTask, chain_tasks, MessagePrinter, MaxCutTask


def _print_ale_scores(task: ALEBenchTask) -> None:
    """Print public scores for every node and round, including skipped submissions."""
    rows = [("Round", "Node", "Score", "Best so far", "Status")]

    for entry in task.node_round_scores:
        name = entry["agent_name"] or "node"
        status = entry["status"] + (" (cached)" if entry["cached"] else "")
        rows.append(
            (
                str(entry["round_index"]),
                f"{name} ({entry['agent_uuid'][:8]})",
                str(entry["score"]) if entry["score"] is not None else "-",
                str(entry["best_score"]) if entry["best_score"] is not None else "-",
                status,
            )
        )

    print("\nPublic scores by node and round (0 = initial generation):")
    widths = [max(map(len, column)) for column in zip(*rows)]

    for row in rows:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-agents", "-n", type=int, default=5)
    parser.add_argument(
        "--topology",
        "-t",
        type=str,
        default="complete",
        choices=["complete", "star", "ring", "mesh", "random", "single", "tree", "wheel", "circulant", "ramanujan"],
    )
    parser.add_argument("--degree", "-d", type=int, default=3)
    parser.add_argument("--num-rounds", "-r", type=int, default=3)
    parser.add_argument("--task", choices=["max_cut", "ale_bench"], default="max_cut")
    parser.add_argument("--problem-id", default="ahc001")
    parser.add_argument("--code-language", default="cpp17")
    parser.add_argument("--judge-version", choices=["201907", "202301", "202510"], default="202301")
    parser.add_argument("--lite", action="store_true", help="Use ALE's smaller dataset for development")
    parser.add_argument("--judge-workers", type=int, default=1)
    parser.add_argument("--max-public-evaluations", type=int, default=32)
    parser.add_argument("--max-llm-calls", type=int, default=64)
    parser.add_argument(
        "--max-llm-tokens", type=int, default=128000, help="Shared ALE search token budget; may exceed by one batch"
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=1800,
        help="Time limit for starting ALE rounds; each started round finishes evaluating all agents",
    )
    parser.add_argument("--no-private-eval", action="store_true", help="Skip final private judging")
    parser.add_argument("--output-dir", type=Path, help="New ALE artifact directory; defaults to ale-runs/<run-id>")
    parser.add_argument("--model", default="azure/gpt-6.1-sol")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument(
        "--max-tokens", type=int, help="Response token limit; defaults to 8192 for ALE, 1000 for Max-Cut"
    )
    parser.add_argument("--quiet", action="store_true", help="Do not print each agent's program")
    args = parser.parse_args()

    if args.num_agents <= 0 or args.num_rounds < 0 or (args.max_tokens is not None and args.max_tokens <= 0):
        parser.error("num-agents/max-tokens must be positive and num-rounds must be nonnegative")

    if args.task == "ale_bench":
        output_dir = args.output_dir or Path("ale-runs") / str(uuid.uuid4())
        task = ALEBenchTask(
            args.problem_id,
            code_language=args.code_language,
            judge_version=args.judge_version,
            lite_version=args.lite,
            num_workers=args.judge_workers,
            max_public_evaluations=args.max_public_evaluations,
            max_llm_calls=args.max_llm_calls,
            max_llm_tokens=args.max_llm_tokens,
            max_seconds=args.max_seconds,
            evaluate_private=not args.no_private_eval,
            output_dir=output_dir,
        )
    else:
        task = MaxCutTask.generate(num_vertices=40)

    range_iter = iter(itertools.count())
    gpt_kwargs = dict(
        credential_type="cli",
        model=args.model,
        api_base=os.environ["AZURE_API_BASE"],
        reasoning_effort=args.reasoning_effort,
        api_version="2025-04-01-preview",
        max_tokens=args.max_tokens or (8192 if args.task == "ale_bench" else 1000),
        timeout=180,
        temperature=1.0,
    )

    graph = AgentGraph.construct(
        topology=args.topology,
        degree=args.degree,
        num_threads=args.num_agents,
        num_nodes=args.num_agents,
        node_factory=lambda: Agent(
            name=f"agent_{next(range_iter)}",
            completion=rate_limit(
                retry(completion(initializer=azure_initializer(**gpt_kwargs))),
                max_requests=850,
                max_tokens=850000,
            ),
        ),
    )

    with graph, AgentGraphRunner() as runner:
        future = runner.run_task(
            graph,
            task if args.quiet else chain_tasks(task, MessagePrinter()),
            num_rounds=args.num_rounds,
        )
        future.result()

    if isinstance(task, ALEBenchTask):
        (task.output_dir / "run_config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
        print(json.dumps(task.report, indent=2))
        _print_ale_scores(task)
        print(f"Artifacts: {task.output_dir.resolve()}")


if __name__ == "__main__":
    main()
