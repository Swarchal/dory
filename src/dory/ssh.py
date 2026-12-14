"""Run shell commands on the cluster login node, or locally."""

import shlex
import subprocess
from typing import Protocol

from dory.errors import RemoteCommandError

# Long enough for a busy login node, short enough that a dead connection
# doesn't hang the session. `uv sync` passes its own, longer timeout.
DEFAULT_TIMEOUT_SECONDS = 120.0


class CommandRunner(Protocol):
    def run(self, command: list[str], timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS) -> str:
        """Run a command and return its stdout. Raise RemoteCommandError on failure."""
        ...


def last_output_line(output: str) -> str:
    """The last non-blank line of a command's output.

    Remote login shells sometimes print a banner before the command's own output.
    """
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def run_subprocess(
    full_command: list[str], display_command: list[str], timeout_seconds: float
) -> str:
    try:
        completed = subprocess.run(
            full_command,
            check=False,
            capture_output=True,
            text=True,
            # ssh would otherwise read (and swallow) the caller's stdin.
            stdin=subprocess.DEVNULL,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        raise RemoteCommandError(
            display_command, -1, f"timed out after {timeout_seconds}s"
        ) from None
    if completed.returncode != 0:
        raise RemoteCommandError(display_command, completed.returncode, completed.stderr)
    return completed.stdout


class SSHRunner:
    """Runs commands on a remote host using the system `ssh` client.

    Relies on ~/.ssh/config for the user, key and any jump hosts. A ControlMaster
    socket is used so repeated commands reuse a single SSH connection.
    """

    def __init__(self, host: str, connect_timeout_seconds: int = 30) -> None:
        self.host = host
        self.connect_timeout_seconds = connect_timeout_seconds

    def build_ssh_command(self, command: list[str]) -> list[str]:
        return [
            "ssh",
            "-n",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={self.connect_timeout_seconds}",
            # Notice a dropped connection within about a minute.
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=4",
            "-o",
            "ControlMaster=auto",
            "-o",
            "ControlPath=~/.ssh/dory-%C",
            "-o",
            "ControlPersist=10m",
            self.host,
            shlex.join(command),
        ]

    def run(self, command: list[str], timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS) -> str:
        return run_subprocess(self.build_ssh_command(command), command, timeout_seconds)


class LocalRunner:
    """Runs commands on this machine, e.g. when already on the login node."""

    def run(self, command: list[str], timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS) -> str:
        return run_subprocess(command, command, timeout_seconds)
