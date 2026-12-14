import logging
import os
import shutil
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, Self

import cloudpickle

from dory import jobfiles, slurm
from dory.environment import RemoteEnvironment
from dory.errors import RemoteCommandError
from dory.future import SlurmFuture
from dory.slurm import SlurmResources
from dory.ssh import CommandRunner, LocalRunner, SSHRunner
from dory.watcher import JobStateWatcher

logger = logging.getLogger(__name__)

ArgumentSet = tuple[tuple[Any, ...], dict[str, Any]]


def current_directory() -> Path:
    """The working directory as the shell shows it, i.e. without resolving symlinks.

    Symlinks matter here: the shared filesystem may be reachable at the
    cluster's path only through a symlink on the workstation.
    """
    shell_directory = os.environ.get("PWD")
    is_same_directory = (
        shell_directory is not None
        and os.path.isdir(shell_directory)
        and os.path.samefile(shell_directory, os.curdir)
    )
    if shell_directory is not None and is_same_directory:
        return Path(shell_directory)
    return Path.cwd()


def make_absolute(path: Path) -> Path:
    """Like Path.absolute(), but relative to current_directory()."""
    if path.is_absolute():
        return path
    return current_directory() / path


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
        max_array_size: int = 1000,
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
            max_array_size: Largest job array to submit; bigger maps are split
                into several arrays. Must not exceed the cluster's MaxArraySize
                (Slurm's default is 1001; Nemo's is 10000).
            runner: Override how commands are run (mainly for testing).
        """
        if runner is None:
            runner = LocalRunner() if ssh_host is None else SSHRunner(ssh_host)
        if project_directory is None:
            project_directory = current_directory()
        # Not resolve(): keep symlinks, which may be what makes the path the
        # same on the workstation and the cluster.
        project_directory = make_absolute(project_directory)
        if job_root is None:
            job_root = project_directory / ".dory"

        self.runner = runner
        self.resources = resources if resources is not None else SlurmResources()
        self.project_directory = project_directory
        self.job_root = make_absolute(job_root)
        self.environment = RemoteEnvironment(runner, project_directory, venv_name, uv_command)
        self.watcher = JobStateWatcher(runner, poll_interval_seconds)

        self._python_path = python_path
        self._sync_environment = sync_environment and python_path is None
        self._missing_result_grace_seconds = missing_result_grace_seconds
        self._keep_job_files = keep_job_files
        self._max_array_size = max_array_size
        # Only futures that haven't finished, so old results can be freed.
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
        self._forget_finished_futures()
        if cancel_pending:
            self._cancel_futures(self._futures)
        if wait:
            for future in self._futures:
                future.wait()
        self._forget_finished_futures()

    def _forget_finished_futures(self) -> None:
        self._futures = [future for future in self._futures if not future.finished]

    def _cancel_futures(self, futures: list[SlurmFuture]) -> None:
        """scancel the given futures, a whole array per argument, and mark them cancelled.

        Errors from scancel are logged rather than raised, as this usually runs
        while another exception is being handled.
        """
        task_indices_by_array: dict[str, list[int]] = {}
        for future in futures:
            task_indices_by_array.setdefault(future.array_job_id, []).append(future.task_index)
        job_ids = [
            slurm.format_task_ids(array_job_id, task_indices)
            for array_job_id, task_indices in task_indices_by_array.items()
        ]
        try:
            slurm.cancel_jobs(self.runner, job_ids)
        except RemoteCommandError as error:
            logger.warning("scancel failed; some tasks may still run: %s", error)
        for future in futures:
            future.mark_cancelled()

    def _get_python_path(self) -> Path:
        if self._python_path is None:
            if self._sync_environment:
                self.environment.sync()
            self._python_path = self.environment.python_path
        return self._python_path

    def _submit_tasks(
        self, function: Callable[..., Any], argument_sets: list[ArgumentSet]
    ) -> list[SlurmFuture]:
        """Submit the tasks as one or more job arrays of at most max_array_size."""
        if not argument_sets:
            return []
        self._forget_finished_futures()
        futures = []
        for start_index in range(0, len(argument_sets), self._max_array_size):
            chunk = argument_sets[start_index : start_index + self._max_array_size]
            futures.extend(self._submit_array(function, chunk))
        return futures

    def _submit_array(
        self, function: Callable[..., Any], argument_sets: list[ArgumentSet]
    ) -> list[SlurmFuture]:
        python_path = self._get_python_path()
        job_directory = jobfiles.create_job_directory(self.job_root)
        try:
            array_job_id = self._write_and_submit(
                job_directory, python_path, function, argument_sets
            )
        except BaseException:
            # Nothing will run, so don't leave the pickled arguments behind.
            shutil.rmtree(job_directory, ignore_errors=True)
            jobfiles.remove_if_empty(self.job_root)
            raise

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

    def _write_and_submit(
        self,
        job_directory: Path,
        python_path: Path,
        function: Callable[..., Any],
        argument_sets: list[ArgumentSet],
    ) -> str:
        """Write the job files and sbatch them. Return the array job id."""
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
        return slurm.submit_array_job(self.runner, script_path)
