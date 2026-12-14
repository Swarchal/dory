import time
from concurrent.futures import CancelledError
from pathlib import Path
from typing import Any

import cloudpickle

from dory import jobfiles, slurm
from dory.errors import JobFailedError
from dory.ssh import CommandRunner
from dory.watcher import JobStateWatcher


class SlurmFuture:
    """The pending result of one task in a SLURM array job.

    Loosely follows concurrent.futures.Future: result(), exception(), done(),
    cancel() and cancelled().
    """

    def __init__(
        self,
        job_directory: Path,
        array_job_id: str,
        task_index: int,
        watcher: JobStateWatcher,
        runner: CommandRunner,
        cleaner: jobfiles.JobDirectoryCleaner,
        missing_result_grace_seconds: float = 60.0,
    ) -> None:
        self.job_directory = job_directory
        self.array_job_id = array_job_id
        self.task_index = task_index
        self._watcher = watcher
        self._runner = runner
        self._cleaner = cleaner
        # Shared filesystems can lag behind sacct, so allow a COMPLETED task
        # some time for its result file to appear.
        self._missing_result_grace_seconds = missing_result_grace_seconds
        self._without_result_since: float | None = None

        self._finished = False
        self._cancelled = False
        self._value: Any = None
        self._exception: BaseException | None = None

    @property
    def job_id(self) -> str:
        return f"{self.array_job_id}_{self.task_index}"

    @property
    def log_path(self) -> Path:
        return jobfiles.log_file(self.job_directory, self.task_index)

    def __repr__(self) -> str:
        return f"<SlurmFuture job_id={self.job_id} done={self._finished}>"

    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> bool:
        if self.done():
            return False
        slurm.cancel_jobs(self._runner, [self.job_id])
        self.mark_cancelled()
        return True

    def mark_cancelled(self) -> None:
        """Record that the task was cancelled (scancel has already been run)."""
        self._cancelled = True
        self._finish()

    def done(self) -> bool:
        """Check (without blocking) whether the task has finished."""
        if self._finished:
            return True
        if self._load_result_if_present():
            return True

        state = self._watcher.get_task_state(self.array_job_id, self.task_index)
        if state in slurm.FAILURE_STATES:
            # The worker may have written a result just before exiting.
            if not self._load_result_if_present():
                self._fail(state)
            return True

        # COMPLETED: the result file may still be on its way over the shared FS.
        # MISSING: the job may be too new for sacct/squeue, or was cancelled while
        # pending. Either way, wait a grace period before giving up.
        if state in (slurm.COMPLETED_STATE, slurm.MISSING_STATE):
            now = time.monotonic()
            if self._without_result_since is None:
                self._without_result_since = now
            elif now - self._without_result_since > self._missing_result_grace_seconds:
                self._fail(f"{state} (no result file)")
                return True
        else:
            self._without_result_since = None

        return False

    def wait(self, timeout: float | None = None) -> None:
        """Block until the task has finished. Raise TimeoutError after `timeout` seconds."""
        start_time = time.monotonic()
        while not self.done():
            if timeout is not None and time.monotonic() - start_time > timeout:
                raise TimeoutError(f"SLURM job {self.job_id} did not finish within {timeout}s")
            time.sleep(self._watcher.poll_interval_seconds)

    def result(self, timeout: float | None = None) -> Any:
        self.wait(timeout)
        if self._cancelled:
            raise CancelledError(self.job_id)
        if self._exception is not None:
            raise self._exception
        return self._value

    def exception(self, timeout: float | None = None) -> BaseException | None:
        self.wait(timeout)
        if self._cancelled:
            raise CancelledError(self.job_id)
        return self._exception

    def _load_result_if_present(self) -> bool:
        path = jobfiles.result_file(self.job_directory, self.task_index)
        if not path.exists():
            return False
        with open(path, "rb") as result_handle:
            outcome = cloudpickle.load(result_handle)
        if outcome["succeeded"]:
            self._value = outcome["value"]
        else:
            exception = outcome["exception"]
            exception.add_note(
                f"Remote traceback from SLURM job {self.job_id}:\n{outcome['traceback']}"
            )
            self._exception = exception
        self._finish()
        return True

    def _fail(self, state: str) -> None:
        log_tail = jobfiles.read_log_tail(self.log_path)
        self._exception = JobFailedError(self.job_id, state, log_tail)
        self._finish()

    def _finish(self) -> None:
        self._finished = True
        self._cleaner.task_finished(self.task_index)
