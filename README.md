# Pressure robustness of physics-informed neural networks

This project accompanies the manuscript *Pressure robustness of physics-informed
neural networks for unsteady incompressible flow*. It tests whether a PINN keeps
the same velocity prediction when an added conservative force should change only
the pressure. The cases are a periodic Taylor–Green vortex, a manufactured flow
in a no-slip box, and a transient lid-driven cavity with a CFD reference.

## Code layout

| Path | Contents |
|---|---|
| `seed study/` | Conventional PINN for the periodic vortex. |
| `pressure comparison/` | Periodic pressure-Poisson and force-projection comparisons. |
| `wall study/` | No-slip box, projection checks, and training-budget analysis. |
| `cavity study/` | Cavity CFD solver, PINN training, evaluation, and plotting. |
| `grid figures/` and `paper figures/` | Plotting scripts from the study. |

## Set up the environment

Use Python 3.12. These Windows PowerShell commands create an environment and
install the recorded CPU PyTorch, NumPy, SciPy, and Matplotlib versions.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$python = ".\.venv\Scripts\python.exe"
```

On Linux or macOS, use `python3.12 -m venv .venv` and
`.venv/bin/python` in place of the Windows Python executable. If the
archived CPU PyTorch build is unavailable for your platform, use a compatible
CPU build and record its version. The budget-analysis script checks the
versions recorded by the original runs.

## Run a small CFD check

The following example generates a small lid-driven-cavity solution. The
reported CFD comparison used finer grids. Run commands from the repository root.
Keep the double quotes around script paths because the names contain spaces.

```powershell
& $python "cavity study/cfd cavity.py" --n 24 --steps 4000 --alpha 10 --out runs/cavity_check
```

## Recreate the benchmark runs

The three matched seeds are 11, 23, and 37. The commands below write into
new run directories. Full PINN training is much longer than the CFD check.

### Periodic vortex

```powershell
& $python "seed study/run seed study.py" --out runs/periodic_standard
& $python "pressure comparison/run comparison.py" --method poisson_penalty --out runs/periodic_penalty
& $python "pressure comparison/run comparison.py" --method poisson_augmented --out runs/periodic_adaptive
& $python "pressure comparison/run projection.py" --baseline-root runs/periodic_standard --out runs/periodic_projected
```

### No-slip box

```powershell
& $python "wall study/run wall study.py" --out runs/no_slip_box --adam 1000 --lbfgs 180
& $python "wall study/check projection.py" --out runs/box_projection_check.csv
```

For the training-budget comparison, use only amplitudes 0 and 10
(`--alpha 0 10`) and repeat with 3,000 Adam updates and up to 360 L-BFGS
iterations, then 5,000 and up to 540, in separate output folders.

### Lid-driven cavity

```powershell
foreach ($grid in 64,128,256) {
    foreach ($load in 0,10) {
        & $python "cavity study/cfd cavity.py" --n $grid --steps 4000 --alpha $load --out runs/cavity_cfd
    }
}
foreach ($load in 0,10) {
    & $python "cavity study/cfd cavity.py" --n 256 --steps 8000 --alpha $load --out runs/cavity_cfd
}
& $python "cavity study/cfd checks.py" --runs runs/cavity_cfd --out runs/cavity_analysis
& $python "cavity study/train cavity.py" --out runs/cavity_fits --adam 3000 --lbfgs 360 --jobs 1
& $python "cavity study/evaluate cavity.py" --fits runs/cavity_fits --analysis runs/cavity_analysis --out runs/cavity_analysis
& $python "cavity study/plot cavity.py" --analysis runs/cavity_analysis --metrics runs/cavity_analysis --out runs/cavity_analysis
```

## Replay the saved results

The complete study archive contains the saved PINN checkpoints and CFD
fields. Extract that archive to a separate folder and keep its data folders
in their original locations. Run the renamed replay script from this
repository with the path to the extracted archive.

```powershell
$archive = "C:/path/to/Pressure_Robustness_PINN_Complete_Study"
& $python "replay results.py" --archive-root $archive
```

The replay writes to `replayed_results/`. Use `--out` to choose a different
output folder. To regenerate the historical periodic figures or validate
the saved three-seed runs separately, use these commands.

```powershell
& $python "paper figures/build figures.py" --archive-root $archive
& $python "seed study/validate and plot.py" --results "$archive/seed_study/linux_runs" --out "runs/seed_figures"
```
