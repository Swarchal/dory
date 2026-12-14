import sys
from concurrent.futures import CancelledError
from pathlib import Path

import cloudpickle
import pytest
from conftest import FakeSlurmRunner

from dory import JobFailedError, RemoteTaskError, SlurmExecutor

# Test functions live in a module the worker subprocess can't import, so
# pickle them by value (as cloudpickle does automatically for __main__).
cloudpickle.register_pickle_by_value(sys.modules[__name__])


def add(x: int, y: int = 0) -> int:
    return x + y


def divide(x: int, y: int) -> float:
    return x / y


def return_unpicklable():
    return (line for line in [1])  # generators can't be pickled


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
    assert not futures[0].job_directory.exists()
