"""Batches sacct/squeue queries so many futures share one SSH round trip."""

import time

from dory import slurm
from dory.ssh import CommandRunner


class JobStateWatcher:
    """Tracks the SLURM state of every task that hasn't been collected yet.

    Arrays are dropped once all of their tasks are finished, so long sessions
    don't keep querying old jobs.
    """

    def __init__(self, runner: CommandRunner, poll_interval_seconds: float) -> None:
        self.runner = runner
        self.poll_interval_seconds = poll_interval_seconds
        self._unfinished_tasks: dict[str, set[int]] = {}
        self._states: dict[str, str] = {}
        self._last_refresh_time: float | None = None

    def watch(self, array_job_id: str, number_of_tasks: int) -> None:
        self._unfinished_tasks[array_job_id] = set(range(number_of_tasks))

    def task_finished(self, array_job_id: str, task_index: int) -> None:
        unfinished_tasks = self._unfinished_tasks.get(array_job_id)
        if unfinished_tasks is None:
            return
        unfinished_tasks.discard(task_index)
        if not unfinished_tasks:
            del self._unfinished_tasks[array_job_id]

    def refresh(self) -> None:
        array_job_ids = list(self._unfinished_tasks)
        states = slurm.query_job_states(self.runner, array_job_ids)

        # Tasks cancelled while pending never reach sacct, and new jobs can lag
        # behind it, so ask squeue about any array with unaccounted tasks.
        arrays_with_missing_tasks = []
        for array_job_id, unfinished_tasks in self._unfinished_tasks.items():
            for task_index in unfinished_tasks:
                if f"{array_job_id}_{task_index}" not in states:
                    arrays_with_missing_tasks.append(array_job_id)
                    break
        if arrays_with_missing_tasks:
            queue_states = slurm.query_queue_states(self.runner, arrays_with_missing_tasks)
            for job_id, state in queue_states.items():
                states.setdefault(job_id, state)

        self._states = states
        self._last_refresh_time = time.monotonic()

    def get_task_state(self, array_job_id: str, task_index: int) -> str:
        is_stale = (
            self._last_refresh_time is None
            or time.monotonic() - self._last_refresh_time >= self.poll_interval_seconds
        )
        if is_stale:
            self.refresh()
        return self._states.get(f"{array_job_id}_{task_index}", slurm.MISSING_STATE)
