import logging
import time
from concurrent.futures import CancelledError
from pathlib import Path
from typing import Any

import cloudpickle

from dory import jobfiles, slurm
from dory.errors import JobFailedError, RemoteCommandError, RemoteTaskError
from dory.ssh import CommandRunner
from dory.watcher import JobStateWatcher

logger = logging.getLogger(__name__)

# How long a FAILED task's result file may take to show up over the shared
# filesystem (the worker exits non-zero after writing the remote exception).
FAILED_RESULT_GRACE_SECONDS = 5.0
# How many SLURM queries in a row may fail (e.g. a network blip) while waiting.
MAX_CONSECUTIVE_QUERY_ERRORS = 5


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
        # Shared filesystems can lag behind sacct, so allow a finished task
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

    @property
    def finished(self) -> bool:
        """True once the outcome is known. Unlike done(), never queries SLURM."""
        return self._finished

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
        if self._finished:
            return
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
            # The worker writes the remote exception, then exits non-zero.
            grace_seconds = min(FAILED_RESULT_GRACE_SECONDS, self._missing_result_grace_seconds)
            description = state
        elif state in slurm.REQUEUEABLE_STATES:
            # SLURM may put the task back in the queue; give it time to show up.
            grace_seconds = self._missing_result_grace_seconds
            description = state
        elif state in (slurm.COMPLETED_STATE, slurm.MISSING_STATE):
            # COMPLETED: the result file may still be on its way over the shared
            # FS. MISSING: the job may be too new for sacct/squeue, or was
            # cancelled while pending.
            grace_seconds = self._missing_result_grace_seconds
            description = f"{state} (no result file)"
        else:
            self._without_result_since = None
            return False

        now = time.monotonic()
        if self._without_result_since is None:
            self._without_result_since = now
        if now - self._without_result_since < grace_seconds:
            return False
        if state in slurm.REQUEUEABLE_STATES:
            self._cancel_quietly()  # make sure a late requeue can't run without its files
        self._fail(description)
        return True

    def wait(self, timeout: float | None = None) -> None:
        """Block until the task has finished. Raise TimeoutError after `timeout` seconds.

        A few failed SLURM queries in a row (e.g. a dropped connection) are retried.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        consecutive_query_errors = 0
        while True:
            try:
                if self.done():
                    return
                consecutive_query_errors = 0
            except RemoteCommandError as error:
                consecutive_query_errors += 1
                if consecutive_query_errors > MAX_CONSECUTIVE_QUERY_ERRORS:
                    raise
                logger.warning("Checking SLURM job %s failed, retrying: %s", self.job_id, error)

            sleep_seconds = self._watcher.poll_interval_seconds
            if deadline is not None:
                remaining_seconds = deadline - time.monotonic()
                if remaining_seconds <= 0:
                    raise TimeoutError(f"SLURM job {self.job_id} did not finish within {timeout}s")
                sleep_seconds = min(sleep_seconds, remaining_seconds)
            time.sleep(sleep_seconds)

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
        try:
            with open(path, "rb") as result_handle:
                outcome = cloudpickle.load(result_handle)
        except Exception as load_error:  # noqa: BLE001 - reported through the future
            self._exception = RemoteTaskError(
                f"The result of SLURM job {self.job_id} could not be loaded: {load_error!r}"
            )
            self._finish()
            return True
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

    def _cancel_quietly(self) -> None:
        try:
            slurm.cancel_jobs(self._runner, [self.job_id])
        except RemoteCommandError as error:
            logger.warning("Could not cancel SLURM job %s: %s", self.job_id, error)

    def _finish(self) -> None:
        self._finished = True
        self._watcher.task_finished(self.array_job_id, self.task_index)
        self._cleaner.task_finished(self.task_index)
