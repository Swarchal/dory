import os
import sys
import time
from concurrent.futures import CancelledError
from pathlib import Path

import cloudpickle
import pytest
from conftest import FakeSlurmRunner

from dory import JobFailedError, RemoteCommandError, RemoteTaskError, SlurmExecutor
from dory.cli import remove_job_directories
from dory.worker import write_outcome

# Test functions live in a module the worker subprocess can't import, so
# pickle them by value (as cloudpickle does automatically for __main__).
cloudpickle.register_pickle_by_value(sys.modules[__name__])


def add(x: int, y: int = 0) -> int:
    return x + y


def divide(x: int, y: int) -> float:
    return x / y


def return_unpicklable():
    return (line for line in [1])  # generators can't be pickled


class PathError(Exception):
    """Pickles fine, but can't be rebuilt: __init__ needs two arguments."""

    def __init__(self, path: str, reason: str) -> None:
        super().__init__(f"{path}: {reason}")


def raise_path_error() -> None:
    raise PathError("/data", "missing")


def return_path_error() -> PathError:
    return PathError("/data", "missing")


def call_sys_exit() -> None:
    sys.exit(0)


def exit_hard() -> None:
    import os

    print("about to die", flush=True)
    os._exit(3)


def test_submit_returns_result(executor: SlurmExecutor) -> None:
    future = executor.submit(add, 2, y=3)
    assert future.result(timeout=10) == 5
    assert future.done()


def test_map_returns_results_in_order(
    executor: SlurmExecutor, fake_runner: FakeSlurmRunner
) -> None:
    results = list(executor.map(add, [1, 2, 3], [10, 20, 30]))
    assert results == [11, 22, 33]
    sbatch_calls = [command for command in fake_runner.commands if command[0] == "sbatch"]
    assert len(sbatch_calls) == 1  # one job array, not three jobs


def test_map_with_no_items_submits_nothing(
    executor: SlurmExecutor, fake_runner: FakeSlurmRunner
) -> None:
    assert list(executor.map(add, [])) == []
    assert fake_runner.commands == []


def test_remote_exception_is_reraised_with_traceback(executor: SlurmExecutor) -> None:
    future = executor.submit(divide, 1, 0)
    with pytest.raises(ZeroDivisionError) as error_info:
        future.result(timeout=10)
    notes = "\n".join(error_info.value.__notes__)
    assert "Remote traceback" in notes
    assert "divide" in notes


def test_unpicklable_result_becomes_remote_task_error(executor: SlurmExecutor) -> None:
    with pytest.raises(RemoteTaskError):
        executor.submit(return_unpicklable).result(timeout=10)


def test_job_dying_without_result_raises_job_failed(executor: SlurmExecutor) -> None:
    future = executor.submit(exit_hard)
    with pytest.raises(JobFailedError) as error_info:
        future.result(timeout=10)
    assert error_info.value.state == "FAILED"
    assert "about to die" in error_info.value.log_tail


def test_pending_job_times_out_and_can_be_cancelled(tmp_path: Path) -> None:
    runner = FakeSlurmRunner(run_jobs=False)
    executor = SlurmExecutor(
        runner=runner,
        project_directory=tmp_path,
        python_path=Path(sys.executable),
        poll_interval_seconds=0.01,
    )
    future = executor.submit(add, 1)
    with pytest.raises(TimeoutError):
        future.result(timeout=0.05)

    assert future.cancel()
    assert ["scancel", future.job_id] in runner.commands
    with pytest.raises(CancelledError):
        future.result()


def test_task_cancelled_externally_while_pending_fails_instead_of_hanging(
    tmp_path: Path,
) -> None:
    # On Nemo, a task scancel'd while pending has no sacct record and drops out
    # of squeue, so dory only sees it as missing.
    runner = FakeSlurmRunner(run_jobs=False)
    executor = SlurmExecutor(
        runner=runner,
        project_directory=tmp_path,
        python_path=Path(sys.executable),
        poll_interval_seconds=0.01,
        missing_result_grace_seconds=0.05,
    )
    future = executor.submit(add, 1)
    assert not future.done()

    runner.run(["scancel", future.job_id])
    with pytest.raises(JobFailedError) as error_info:
        future.result(timeout=5)
    assert error_info.value.state.startswith("MISSING")


def test_environment_is_synced_once(tmp_path: Path, fake_runner: FakeSlurmRunner) -> None:
    executor = SlurmExecutor(
        runner=fake_runner, project_directory=tmp_path, poll_interval_seconds=0.01
    )
    fake_runner.run_jobs = False  # the synced venv doesn't exist in tests
    executor.submit(add, 1)
    executor.submit(add, 2)
    sync_calls = [command for command in fake_runner.commands if command[0] == "env"]
    assert len(sync_calls) == 1
    assert f"UV_PROJECT_ENVIRONMENT={tmp_path / '.venv-nemo'}" in sync_calls[0]
    assert "/home/user/.local/bin/uv" in sync_calls[0]
    assert "--no-cache" in sync_calls[0]


def test_job_files_are_removed_once_all_results_are_collected(executor: SlurmExecutor) -> None:
    futures = executor.submit_array(add, [1, 2, 3])
    job_directory = futures[0].job_directory

    futures[0].result(timeout=10)
    assert job_directory.exists()  # other tasks not collected yet
    assert not (job_directory / "arguments_0.pkl").exists()
    assert not (job_directory / "result_0.pkl").exists()
    assert (job_directory / "result_1.pkl").exists()

    for future in futures[1:]:
        future.result(timeout=10)
    assert not job_directory.exists()
    assert not executor.job_root.exists()


def test_job_files_are_removed_after_failures(executor: SlurmExecutor) -> None:
    future = executor.submit(exit_hard)
    with pytest.raises(JobFailedError) as error_info:
        future.result(timeout=10)
    assert "about to die" in error_info.value.log_tail  # read before deletion
    assert not future.job_directory.exists()


def test_keep_job_files(tmp_path: Path, fake_runner: FakeSlurmRunner) -> None:
    executor = SlurmExecutor(
        runner=fake_runner,
        project_directory=tmp_path,
        python_path=Path(sys.executable),
        poll_interval_seconds=0.01,
        keep_job_files=True,
    )
    future = executor.submit(add, 1)
    future.result(timeout=10)
    assert (future.job_directory / "result_0.pkl").exists()


def test_job_files_are_removed_when_with_block_raises(tmp_path: Path) -> None:
    runner = FakeSlurmRunner(run_jobs=False)
    executor = SlurmExecutor(
        runner=runner,
        project_directory=tmp_path,
        python_path=Path(sys.executable),
        poll_interval_seconds=0.01,
    )
    with pytest.raises(RuntimeError), executor:
        futures = executor.submit_array(add, [1, 2])
        raise RuntimeError("user code failed")

    assert all(future.cancelled() for future in futures)
    assert ["scancel", f"{futures[0].array_job_id}_[0-1]"] in runner.commands
    assert not futures[0].job_directory.exists()


def test_failed_scancel_does_not_hide_the_original_error(tmp_path: Path) -> None:
    runner = FakeSlurmRunner(run_jobs=False)
    executor = SlurmExecutor(
        runner=runner,
        project_directory=tmp_path,
        python_path=Path(sys.executable),
        poll_interval_seconds=0.01,
    )
    with pytest.raises(RuntimeError), executor:
        futures = executor.submit_array(add, [1, 2])
        runner.failures_to_simulate["scancel"] = 1
        raise RuntimeError("user code failed")
    assert all(future.cancelled() for future in futures)


def test_exception_that_cannot_be_rebuilt_becomes_remote_task_error(
    executor: SlurmExecutor,
) -> None:
    with pytest.raises(RemoteTaskError, match="PathError"):
        executor.submit(raise_path_error).result(timeout=10)


def test_result_that_cannot_be_loaded_becomes_remote_task_error(
    executor: SlurmExecutor,
) -> None:
    future = executor.submit(return_path_error)
    with pytest.raises(RemoteTaskError, match="could not be loaded"):
        future.result(timeout=10)
    assert future.done()
    assert not future.job_directory.exists()


def test_sys_exit_in_function_is_reported_without_exiting(executor: SlurmExecutor) -> None:
    with pytest.raises(RemoteTaskError, match="SystemExit"):
        executor.submit(call_sys_exit).result(timeout=10)


def test_failed_task_waits_briefly_for_its_result_file(tmp_path: Path) -> None:
    # The shared filesystem can show the result file after sacct says FAILED.
    runner = FakeSlurmRunner(run_jobs=False)
    executor = SlurmExecutor(
        runner=runner,
        project_directory=tmp_path,
        python_path=Path(sys.executable),
        poll_interval_seconds=0.01,
    )
    future = executor.submit(add, 1)
    runner.queued_tasks.clear()
    runner.task_states[future.job_id] = "FAILED"
    assert not future.done()

    outcome = {"succeeded": False, "exception": ValueError("late"), "traceback": ""}
    write_outcome(future.job_directory / "result_0.pkl", outcome)
    with pytest.raises(ValueError, match="late"):
        future.result(timeout=10)


def test_node_failure_waits_for_requeue(tmp_path: Path) -> None:
    runner = FakeSlurmRunner(run_jobs=False)
    executor = SlurmExecutor(
        runner=runner,
        project_directory=tmp_path,
        python_path=Path(sys.executable),
        poll_interval_seconds=0.01,
        missing_result_grace_seconds=0.2,
    )
    future = executor.submit(add, 1)
    runner.queued_tasks.clear()
    runner.task_states[future.job_id] = "NODE_FAIL"
    assert not future.done()
    runner.task_states[future.job_id] = "PENDING"  # requeued
    time.sleep(0.3)
    assert not future.done()

    # If it stays failed, the task is cancelled so a late requeue can't run.
    runner.task_states[future.job_id] = "NODE_FAIL"
    with pytest.raises(JobFailedError, match="NODE_FAIL"):
        future.result(timeout=5)
    assert ["scancel", future.job_id] in runner.commands


def test_transient_query_errors_are_retried(
    executor: SlurmExecutor, fake_runner: FakeSlurmRunner
) -> None:
    fake_runner.run_jobs = False
    future = executor.submit(add, 1)
    fake_runner.failures_to_simulate["sacct"] = 2
    with pytest.raises(TimeoutError):
        future.result(timeout=0.2)
    assert fake_runner.failures_to_simulate["sacct"] == 0


def test_persistent_query_errors_are_raised(
    executor: SlurmExecutor, fake_runner: FakeSlurmRunner
) -> None:
    fake_runner.run_jobs = False
    future = executor.submit(add, 1)
    fake_runner.failures_to_simulate["sacct"] = 100
    with pytest.raises(RemoteCommandError):
        future.result(timeout=5)


def test_timeout_is_not_overshot_by_poll_interval(tmp_path: Path) -> None:
    executor = SlurmExecutor(
        runner=FakeSlurmRunner(run_jobs=False),
        project_directory=tmp_path,
        python_path=Path(sys.executable),
        poll_interval_seconds=5.0,
    )
    future = executor.submit(add, 1)
    start_time = time.monotonic()
    with pytest.raises(TimeoutError):
        future.result(timeout=0.1)
    assert time.monotonic() - start_time < 1.0


def test_finished_arrays_are_no_longer_queried(
    executor: SlurmExecutor, fake_runner: FakeSlurmRunner
) -> None:
    executor.submit(add, 1).result(timeout=10)
    fake_runner.run_jobs = False
    second_future = executor.submit(add, 2)
    assert not second_future.done()

    last_sacct = [command for command in fake_runner.commands if command[0] == "sacct"][-1]
    assert last_sacct[2] == second_future.array_job_id
    assert executor._futures == [second_future]  # finished results are not kept alive


def test_large_maps_are_split_into_several_arrays(
    tmp_path: Path, fake_runner: FakeSlurmRunner
) -> None:
    executor = SlurmExecutor(
        runner=fake_runner,
        project_directory=tmp_path,
        python_path=Path(sys.executable),
        poll_interval_seconds=0.01,
        max_array_size=2,
    )
    assert list(executor.map(add, range(5))) == [0, 1, 2, 3, 4]
    sbatch_calls = [command for command in fake_runner.commands if command[0] == "sbatch"]
    assert len(sbatch_calls) == 3


def test_failed_submission_removes_its_job_directory(
    executor: SlurmExecutor, fake_runner: FakeSlurmRunner
) -> None:
    fake_runner.failures_to_simulate["sbatch"] = 1
    with pytest.raises(RemoteCommandError):
        executor.submit(add, 1)
    assert not executor.job_root.exists()


def test_paths_are_made_absolute_without_resolving_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_directory = tmp_path / "real"
    real_directory.mkdir()
    linked_directory = tmp_path / "link"
    linked_directory.symlink_to(real_directory)
    monkeypatch.chdir(linked_directory)
    monkeypatch.setenv("PWD", str(linked_directory))

    executor = SlurmExecutor(runner=FakeSlurmRunner(), job_root=Path("jobs"))
    assert executor.project_directory == linked_directory
    assert executor.job_root == linked_directory / "jobs"


def test_clean_only_removes_old_dory_job_directories(tmp_path: Path) -> None:
    old_time = time.time() - 30 * 24 * 60 * 60
    old_job = tmp_path / "20250101-120000-0123abcd"
    old_job.mkdir()
    (old_job / "job.sbatch").write_text("")
    os.utime(old_job / "job.sbatch", (old_time, old_time))
    os.utime(old_job, (old_time, old_time))
    recent_job = tmp_path / "20250101-120000-89abcdef"
    recent_job.mkdir()
    (recent_job / "job.sbatch").write_text("")
    os.utime(recent_job, (old_time, old_time))  # only a file inside is recent
    other_directory = tmp_path / "src"
    other_directory.mkdir()
    os.utime(other_directory, (old_time, old_time))

    assert remove_job_directories(tmp_path, older_than_days=7) == 1
    assert not old_job.exists()
    assert recent_job.exists()
    assert other_directory.exists()
