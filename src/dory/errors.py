class DoryError(Exception):
    """Base class for all dory errors."""


class RemoteCommandError(DoryError):
    """A command run on the cluster (or locally) exited with a non-zero status."""

    def __init__(self, command: list[str], return_code: int, stderr: str) -> None:
        self.command = command
        self.return_code = return_code
        self.stderr = stderr
        message = f"Command {command!r} failed with exit code {return_code}: {stderr.strip()}"
        super().__init__(message)


class JobFailedError(DoryError):
    """A SLURM task finished without producing a result."""

    def __init__(self, job_id: str, state: str, log_tail: str) -> None:
        self.job_id = job_id
        self.state = state
        self.log_tail = log_tail
        message = f"SLURM job {job_id} ended in state {state} without a result."
        if log_tail:
            message += f"\n--- end of job log ---\n{log_tail}"
        super().__init__(message)


class RemoteTaskError(DoryError):
    """Stands in for a remote exception or result that could not be pickled."""
