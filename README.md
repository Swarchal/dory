# Dory

Parallelise local python functions over the Nemo SLURM HPC cluster, returning the
results as python objects into the local session.

## Installation

Add dory to the uv project you want to run on the cluster:

```bash
uv add git+https://github.com/Swarchal/dory
```

The project's `uv.lock` pins dory to a commit, so the workstation and the cluster
run the same version.

## Usage

```python
from dory import SlurmExecutor, SlurmResources


def simulate(seed: int, steps: int = 1000) -> float: ...


resources = SlurmResources(partition="ncpu", cpus_per_task=4, memory="16G", time_limit="01:00:00")

with SlurmExecutor("nemo", resources=resources) as executor:
    future = executor.submit(simulate, 1, steps=10_000)  # a single job
    print(future.result())

    results = list(executor.map(simulate, range(100)))  # one job array of 100 tasks
```

Remote exceptions are re-raised locally, with the remote traceback attached as a
note. Tasks that die without a result (out of memory, timeout, cancelled) raise
`JobFailedError`, which includes the end of the SLURM log.

## Requirements

- **Shared filesystem**: the project directory must be visible at the *same path*
  on the workstation and the cluster. Pickled functions, arguments and results
  are exchanged through `<project>/.dory/`. On Nemo, home directories are
  *not* shared; use e.g. `/nemo/stp/hts/working/...` (CIFS on the workstation,
  GPFS on the cluster).
- **SSH**: a host alias in `~/.ssh/config` with passwordless key auth. Connections
  are reused through a ControlMaster socket (`~/.ssh/dory-*`).
- **uv on the cluster**: before the first submit dory runs
  `uv sync --locked` on the login node, building `<project>/.venv-nemo`. This is kept
  separate from your local `.venv` because the OS may differ. Run `uv lock` locally
  after changing dependencies. dory looks for `uv` on the remote `PATH`, then via
  `module load uv` (as on Nemo), then at `$HOME/.local/bin/uv`.
- **The project depends on `dory`** so that the worker (`python -m dory.worker`) is
  available in the cluster venv.
- **Same Python version** on both sides (pin it in `.python-version`), so pickles are
  compatible.

Add `.dory/` and `.venv-nemo/` to your project's `.gitignore`.

## Disk usage

- Each task's pickled arguments, result and log are deleted as soon as its
  outcome is read, and the job directory (and `.dory/`) once all tasks are done.
  Pass `keep_job_files=True` to keep them for debugging.
- Jobs whose results are never collected (e.g. the Python session died) leave
  their directories behind; remove them with `dory clean --older-than-days 7`.
  It only deletes directories dory created, and only once nothing in them has
  changed for that long.
- `uv sync` runs with `--no-cache`, so it doesn't fill the home directory quota.
  Only `.venv-nemo` (and any Python uv downloads, in `~/.local/share/uv`) remain.

## How it works

1. The function and each set of arguments are pickled with `cloudpickle` into a new
   job directory.
2. An sbatch script running `python -m dory.worker <job_dir> $SLURM_ARRAY_TASK_ID`
   is submitted over SSH as a job array. Maps larger than `max_array_size`
   (default 1000; Nemo allows up to 10000) are split into several arrays.
3. The worker writes `result_<task>.pkl` (the value or the exception).
4. Futures poll for result files, with batched `sacct` calls over SSH to catch
   tasks that died without writing one.

## Development

```bash
uv sync
uv run pytest
```

The tests use a fake `sbatch`/`sacct` that runs the worker locally, so no cluster
is needed.
