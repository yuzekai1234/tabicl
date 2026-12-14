# Repository Guidelines

## Project structure

This TabICLv2 fork focuses on pretraining. Under `src/tabicl/`, `prior/` generates synthetic datasets, `_gnn/` encodes their graphs, and `train/` runs distributed training. The transformer lives in `_model/` and its scikit-learn estimators in `_sklearn/`. Keep reusable recipes in `scripts/` and one-off helpers in the ignored `_tmp_scripts/`. Documentation assets live in `docs/`, examples in `tutorials/`, and test fixtures in `tests/data/`.

## Local development and server execution

- Edit only in `D:\Projects\tabicl` (PowerShell or Git Bash). The server code at `/data/yzk/tabicl` is a deployment copy. Priors, graph encodings, checkpoints, and benchmarks live under `/data/yzk/tableicl/{prior,graph_enc,checkpoints,benchmark}`.
- Upload only changed files with `scp`, preserving relative paths. If the user uploads via **PyCharm → Tools → Deployment → Upload**, list the exact files. Never sync the whole tree or upload `logs/` or `results/`. Pull evaluation CSVs, logs, and plots back with `scp` for analysis. Download GitHub dependencies locally and upload them because the server cannot reach GitHub.
- Run prior generation, graph extraction and dataset generation, GNN and TabICL training, evaluation, and inference on `A800-80G-8`, even for CPU smoke tests. Keep `.sh` files LF-terminated and execute them only there.
- Initialize Conda explicitly in noninteractive SSH sessions. For example, inspect training options with the following command.

```sh
ssh A800-80G-8 'source /home/yzk/miniconda3/etc/profile.d/conda.sh && conda activate tabicl && cd /data/yzk/tabicl && python -m tabicl.train --help'
```

Install the server package with `pip install -e ".[pretrain,test]" swanlab pandas`. **Ask the user before starting training or deleting or overwriting checkpoints.** Run long jobs under `tmux` or `nohup`.

## Pretraining and evaluation

- **Prior generation.** Run `ulimit -n 65536` in the generating shell before multiworker generation. Only `graph_scm` supports `--save_graphs True`, which writes `batch_XXXXXX_graphs.pkl` beside each batch. Check records with `python scripts/check_graph_records.py validate --dir "$PRIOR_DIR"`. A seed alone cannot reproduce the current prior generator’s output.
- **Batch sizing.** Match training’s `--batch_size_per_gp` to the saved prior. Each group shares `seq_len` and `train_size`. Divide the global batch evenly across GPUs, then choose a microbatch size that divides both the group size and the per-GPU batch. Stage 1 uses `prior/clf_stage1_10k_gp16_graphs` with groups of 16 and sibling `clf_stage1_{val,test}_gp16_graphs` splits. With batch 64 on eight GPUs, a microbatch of eight fits.
- **Checkpoints.** Use a fresh `CKPT_DIR` for each new experiment. Otherwise the trainer resumes the latest `step-*.ckpt` and reuses `wand_id.txt`. An explicit `--checkpoint_path` takes precedence. For stages 2 and 3, pass `--only_load_model True` to load the previous stage’s weights.
- **Logging and evaluation.** Keep the `--wandb_*` flags for SwanLab. The first run to create a chart sets its x-axis, so use a new metric key (e.g., `log_step/*`) for a new axis. `scripts/eval_clf.py` uses dataset names to determine splits and appends per-split CSV rows under `results/eval/`. Compare runs with `python scripts/eval_clf.py summary --suite val`.

## Build and test

- `pip install -e ".[all]"` installs an editable development copy. `hatch build` builds the wheel and source distribution.
- `python -m pytest tests/test_datetime_encoder.py` runs a local CPU unit test module. `hatch test` runs the full pytest suite in CI.
- Name tests `tests/test_*.py` and functions `test_*`. After changing preprocessing or model forward passes, check `tests/test_prediction_consistency.py` on the server against the v2.0.0 fixtures in `tests/data/prediction_consistency/` using the matching checkpoint. Coverage tracks branches under `src/` with no configured minimum.

## Coding conventions

Use Python 3.10+, four-space indentation, double quotes, and roughly 120-character lines. Split long signatures one parameter per line. Use NumPy-style docstrings for classes and public methods. Prefix private modules with `_` and export public APIs through `__init__.py`. No formatter or linter is configured. Add training flags to `train/_train_config.py` with help text, `str2bool` for booleans, and defaults that preserve upstream behavior.

Put each new flag in its matching config section and enable it explicitly in the recipe. Document the recipe source at the top and explain deviations beside the changed setting. Group paths and scale parameters at the top, validate combinations before launch, and put one `torchrun` argument per line. For Python research scripts, document usage in the module docstring, use `# ----` section headings, type private helpers, and keep server paths in module constants. Deploy one-off scripts under `/data/yzk/tabicl/_tmp_scripts/`.

## Commits and pull requests

Recent commits use short Chinese subjects naming the change and often its flag, such as `--link_residual`. In a PR, explain the behavior or recipe change, link any related issue, and report the test command and result.
