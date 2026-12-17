from functools import partial
from typing import Any, Callable, Coroutine
import asyncio
import json
import os
import subprocess
import tempfile

from litellm import ModelResponse
from litellm.chat_completions.dispatch import ChatResult

from ._completion import CompletionInitializer


def _claude_code_completion(messages: list[dict[str, Any]], *, model: str, effort: str) -> ChatResult:
    if len(messages) != 1:
        raise ValueError("Claude Code completions take a single user message")

    # With an API key in the environment, claude -p bills it instead of the subscription.
    env = {key: value for key, value in os.environ.items() if not key.startswith("ANTHROPIC_")}
    with tempfile.TemporaryDirectory() as folder:
        system_file = os.path.join(folder, "system.txt")
        with open(system_file, "w") as f:
            f.write("You are a helpful assistant.")

        os.mkdir(os.path.join(folder, "work"))
        result = subprocess.run(
            [
                "claude", "-p", "--output-format", "json", "--model", model, "--effort", effort,
                "--system-prompt-file", system_file, "--tools", "", "--safe-mode", "--no-session-persistence",
            ],
            input=messages[0]["content"],
            capture_output=True,
            text=True,
            env=env,
            cwd=os.path.join(folder, "work"),
            timeout=1800,
        )

    output = json.loads(result.stdout)
    if output.get("is_error") or result.returncode != 0:
        raise RuntimeError(output.get("result") or result.stderr)

    usage = output["usage"]
    prompt_tokens = sum(
        usage.get(key) or 0 for key in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    )

    return ModelResponse(
        model=model,
        choices=[dict(message=dict(role="assistant", content=output["result"]))],
        usage=dict(
            prompt_tokens=prompt_tokens,
            completion_tokens=usage["output_tokens"],
            total_tokens=prompt_tokens + usage["output_tokens"],
        ),
    )


class ClaudeCodeCompletionInitializer(CompletionInitializer):
    """Completions from the Claude Code command line, billed to the Claude subscription it is signed in with."""

    def __init__(self, *, model: str, effort: str = "medium") -> None:
        super().__init__(model=model, effort=effort)

    def create_completion(self) -> Callable[..., ChatResult]:
        return partial(_claude_code_completion, **self.kwargs)

    async def create_async_completion(self) -> Callable[..., Coroutine[object, object, ChatResult]]:
        return partial(asyncio.to_thread, _claude_code_completion, **self.kwargs)

    def __setstate__(self, state: dict[str, Any]) -> None:
        # The base class calls object.__setstate__, which does not exist, and the runner deep-copies agent graphs.
        self.__dict__.update(state)
