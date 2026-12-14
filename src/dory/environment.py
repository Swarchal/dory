"""Keep a cluster-side virtual environment in sync with the local uv project."""

from pathlib import Path

from dory.errors import DoryError
from dory.ssh import CommandRunner

# Look for uv on PATH, then as an environment module (`ml uv` on Nemo), then at
# the installer's default location, which non-interactive SSH shells often lack
# on PATH. Each branch prints an absolute path; nothing printed means not found.
FIND_UV_SCRIPT = (
    "command -v uv"
    " || { module load uv >/dev/null 2>&1 && command -v uv; }"
    ' || { test -x "$HOME/.local/bin/uv" && echo "$HOME/.local/bin/uv"; }'
    " || true"
)

# Building a large environment (e.g. with torch) from scratch can take a while.
SYNC_TIMEOUT_SECONDS = 60 * 60


class RemoteEnvironment:
    """A uv-managed venv inside the project directory, built on the cluster.

    It is kept separate from the local `.venv` because the cluster may run a
    different OS / glibc to the workstation.
    """

    def __init__(
        self,
        runner: CommandRunner,
        project_directory: Path,
        venv_name: str = ".venv-nemo",
        uv_command: str | None = None,
    ) -> None:
        self.runner = runner
        self.project_directory = project_directory
        self.venv_directory = project_directory / venv_name
        self.uv_command = uv_command

    def find_uv(self) -> str:
        """Return the absolute path of uv on the cluster."""
        output = self.runner.run(["sh", "-c", FIND_UV_SCRIPT]).strip()
        if not output:
            raise DoryError(
                "uv not found on the cluster (tried PATH, `module load uv` and "
                "$HOME/.local/bin/uv). Install it or pass uv_command."
            )
        # The last line, in case the login shell printed anything first.
        return output.splitlines()[-1].strip()

    @property
    def python_path(self) -> Path:
        return self.venv_directory / "bin" / "python"

    def sync(self) -> None:
        """Run `uv sync --locked` on the cluster.

        --locked fails if uv.lock is out of date, so the cluster environment
        always matches what was locked locally. Run `uv lock` locally first.

        --no-cache makes uv use a temporary cache that is deleted afterwards,
        so syncing doesn't fill the (small) home directory quota.
        """
        if self.uv_command is None:
            self.uv_command = self.find_uv()
        self.runner.run(
            [
                "env",
                f"UV_PROJECT_ENVIRONMENT={self.venv_directory}",
                self.uv_command,
                "sync",
                "--locked",
                "--no-cache",
                "--project",
                str(self.project_directory),
            ],
            timeout_seconds=SYNC_TIMEOUT_SECONDS,
        )
