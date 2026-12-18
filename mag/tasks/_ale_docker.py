"""Prepare the local Docker toolchain used by ALE-Bench."""

from io import BytesIO
import os
import sys
from threading import Lock


_SETUP_LOCK = Lock()


def ensure_ale_docker_image(code_language: str, judge_version: str) -> str:
    """
    Reuse the judge image or build it from ALE's published compiler image.

    Args:
        code_language: Submitted program language supported by ALE.
        judge_version: ALE toolchain version.

    Returns:
        The local image name expected by ALE's code runner.

    Raises:
        ImportError: The optional ALE dependencies are missing.
        ValueError: ALE does not support the language/version combination.
        RuntimeError: Docker is unavailable or image preparation fails.
    """
    try:
        import docker
        from docker.errors import DockerException, ImageNotFound
        from requests.exceptions import RequestException
        from ale_bench.code_language import CodeLanguage, JudgeVersion, get_docker_image_name
    except ImportError as error:
        raise ImportError("Install ALE-Bench with: uv pip install -e '.[ale]'") from error

    language, version = CodeLanguage(code_language), JudgeVersion(judge_version)
    image_name = get_docker_image_name(language, version)
    base_image = f"yimjk/ale-bench:{language.value}-{version.value}"

    with _SETUP_LOCK:
        try:
            client = docker.from_env(timeout=600)
        except (DockerException, RequestException, OSError) as error:
            raise RuntimeError(
                "ALE-Bench cannot connect to Docker. Start the Docker daemon and ensure this user can access "
                f"it (including DOCKER_HOST if configured). No model calls were made. Docker reported: {error}"
            ) from error

        try:
            try:
                client.images.get(image_name)
            except ImageNotFound:
                print(
                    f"ALE-Bench: preparing {image_name} from {base_image}; "
                    "the first download may take several minutes.",
                    file=sys.stderr,
                    flush=True,
                )
                dockerfile = (
                    f"FROM {base_image}\n"
                    "ARG UID=0\n"
                    "ARG GID=0\n"
                    "RUN chown -R $UID:$GID /workdir\n"
                )

                with BytesIO(dockerfile.encode()) as context:
                    client.images.build(
                        fileobj=context,
                        tag=image_name,
                        buildargs={"UID": str(os.getuid()), "GID": str(os.getgid())},
                        rm=True,
                    )

                client.images.get(image_name)
                print(f"ALE-Bench: {image_name} is ready.", file=sys.stderr, flush=True)

        except (DockerException, RequestException, OSError) as error:
            raise RuntimeError(
                f"ALE-Bench could not prepare judge image {image_name} from {base_image}. "
                "Check Docker access, Docker Hub connectivity, and Docker disk space, then rerun. "
                f"No model calls were made. Docker reported: {error}"
            ) from error
        finally:
            client.close()

    return image_name
