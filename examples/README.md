# Examples

| Script | Shows |
|---|---|
| `01_basic.py` | Submit one function and wait for its result |
| `02_parameter_sweep.py` | A parameter grid as a single job array with `map` |
| `03_process_files.py` | One task per file on the shared filesystem (pass paths, not data) |
| `04_error_handling.py` | Remote exceptions, `future.exception()`, and `JobFailedError` (out of memory) |
| `05_results_as_they_finish.py` | Handle results in completion order with `done()` |
| `06_gpu.py` | Request a GPU partition |
| `07_configuration.py` | `extra_options`, `keep_job_files`, timeouts, cancelling, explicit paths |
| `08_image_screen.py` | A synthetic imaging screen: segment cells per well on the cluster, then normalise and call hits locally |

## Running them

dory syncs the *project* you run from onto the cluster, so the examples need to
be run from a uv project on the shared filesystem (e.g. under
`/nemo/stp/hts/working`):

```bash
cd /nemo/stp/hts/working/<you>/my-project
uv init --bare
uv add git+https://github.com/Swarchal/dory numpy   # numpy for 03_process_files.py
uv add pandas scikit-image tifffile                  # also needed for 08_image_screen.py
cp /path/to/dory/examples/01_basic.py .
uv run python 01_basic.py
```

The examples assume an SSH host alias `nemo` and the `ncpu` / `ga100`
partitions; change these to suit your cluster.
