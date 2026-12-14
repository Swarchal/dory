from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, Self

import cloudpickle

from dory import jobfiles, slurm
from dory.environment import RemoteEnvironment
from dory.future import SlurmFuture
from dory.slurm import SlurmResources
from dory.ssh import CommandRunner, LocalRunner, SSHRunner
from dory.watcher import JobStateWatcher


class SlurmExecutor:
    """Run Python functions as SLURM jobs and collect their results locally.

    Assumes the project directory (and job_root) are on a filesystem shared
    with the cluster, at the same path on both sides.

    Example:
        resources = SlurmResources(partition="ncpu", cpus_per_task=4, time_limit="01:00:00")
        with SlurmExecutor("nemo", resources=resources) as executor:
            future = executor.submit(my_function, 1, y=2)
            results = list(executor.map(my_function, range(100)))
    """

    def __init__(
        self,
        ssh_host: str | None = "nemo",
        *,
        resources: SlurmResources | None = None,
        project_directory: Path | None = None,
        job_root: Path | None = None,
        python_path: Path | None = None,
        sync_environment: bool = True,
        venv_name: str = ".venv-nemo",
        uv_command: str | None = None,
        poll_interval_seconds: float = 5.0,
        missing_result_grace_seconds: float = 60.0,
        keep_job_files: bool = False,
        runner: CommandRunner | None = None,
    ) -> None:
        """
        Args:
            ssh_host: Host alias from ~/.ssh/config. None runs commands locally
                (for use on the login node itself).
            resources: SLURM resources requested for every task.
            project_directory: uv project to sync on the cluster. Defaults to cwd.
            job_root: Where job directories are created. Defaults to
                <project_directory>/.dory (removed when empty).
            python_path: Use this interpreter on the cluster instead of a
                uv-synced venv. Disables environment syncing.
            sync_environment: Run `uv sync` on the cluster before the first submit.
            venv_name: Name of the cluster venv inside the project directory.
            uv_command: Absolute path to uv on the cluster. By default it is
                found on PATH, via `module load uv`, or at $HOME/.local/bin/uv.
            poll_interval_seconds: Minimum time between sacct queries.
            missing_result_grace_seconds: How long a task may be COMPLETED (or
                unknown to SLURM) without a result file before it is failed.
            keep_job_files: Keep pickles and logs after results are collected
                (for debugging). By default each job directory is deleted once
                all of its tasks have finished.
            runner: Override how commands are run (mainly for testing).
        """
        if runner is None:
            runner = LocalRunner() if ssh_host is None else SSHRunner(ssh_host)
        if project_directory is None:
            project_directory = Path.cwd()
        project_directory = project_directory.resolve()

        self.runner = runner
        self.resources = resources if resources is not None else SlurmResources()
        self.project_directory = project_directory
        self.job_root = job_root if job_root is not None else project_directory / ".dory"
        self.environment = RemoteEnvironment(runner, project_directory, venv_name, uv_command)
        self.watcher = JobStateWatcher(runner, poll_interval_seconds)

        self._python_path = python_path
        self._sync_environment = sync_environment and python_path is None
        self._missing_result_grace_seconds = missing_result_grace_seconds
        self._keep_job_files = keep_job_files
        self._futures: list[SlurmFuture] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exception_type, exception_value, exception_traceback) -> None:
        # Mirror concurrent.futures: wait on a clean exit, but don't leave
        # jobs running on the cluster if the block raised.
        self.shutdown(wait=exception_type is None, cancel_pending=exception_type is not None)

    def submit(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> SlurmFuture:
        """Run `function(*args, **kwargs)` as a single SLURM job."""
        return self._submit_tasks(function, [(args, kwargs)])[0]

    def submit_array(
        self, function: Callable[..., Any], *iterables: Iterable[Any]
    ) -> list[SlurmFuture]:
        """Submit `function(*items)` for each item of zip(*iterables) as one job array."""
        argument_sets = [(tuple(items), {}) for items in zip(*iterables)]
        return self._submit_tasks(function, argument_sets)

    def map(
        self,
        function: Callable[..., Any],
        *iterables: Iterable[Any],
        timeout: float | None = None,
    ) -> Iterator[Any]:
        """Like the built-in map, but each call runs as a task in a SLURM job array.

        All tasks are submitted immediately; results are yielded in order.
        """
        futures = self.submit_array(function, *iterables)
        return (future.result(timeout) for future in futures)

    def shutdown(self, wait: bool = True, cancel_pending: bool = False) -> None:
        if cancel_pending:
            pending_futures = [future for future in self._futures if not future.done()]
            slurm.cancel_jobs(self.runner, [future.job_id for future in pending_futures])
            for future in pending_futures:
                future.mark_cancelled()
        if wait:
            for future in self._futures:
                future.wait()

    def _get_python_path(self) -> Path:
        if self._python_path is None:
            if self._sync_environment:
                self.environment.sync()
            self._python_path = self.environment.python_path
        return self._python_path

    def _submit_tasks(
        self,
        function: Callable[..., Any],
        argument_sets: list[tuple[tuple[Any, ...], dict[str, Any]]],
    ) -> list[SlurmFuture]:
        if not argument_sets:
            return []
        python_path = self._get_python_path()

        job_directory = jobfiles.create_job_directory(self.job_root)
        jobfiles.function_file(job_directory).write_bytes(cloudpickle.dumps(function))
        for task_index, (args, kwargs) in enumerate(argument_sets):
            arguments_path = jobfiles.arguments_file(job_directory, task_index)
            arguments_path.write_bytes(cloudpickle.dumps((args, kwargs)))

        script = slurm.build_sbatch_script(
            job_directory=job_directory,
            project_directory=self.project_directory,
            python_path=python_path,
            resources=self.resources,
            number_of_tasks=len(argument_sets),
        )
        script_path = jobfiles.script_file(job_directory)
        script_path.write_text(script)

        array_job_id = slurm.submit_array_job(self.runner, script_path)
        self.watcher.watch(array_job_id, len(argument_sets))
        cleaner = jobfiles.JobDirectoryCleaner(
            job_directory, len(argument_sets), self._keep_job_files
        )

        futures = [
            SlurmFuture(
                job_directory,
                array_job_id,
                task_index,
                self.watcher,
                self.runner,
                cleaner,
                self._missing_result_grace_seconds,
            )
            for task_index in range(len(argument_sets))
        ]
        self._futures.extend(futures)
        return futures
