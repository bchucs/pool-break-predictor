# post-break-predictor

Predicting stripes vs solids from 8-ball break layouts.

## Where things are

| Folder | What's in it |
|---|---|
| `core/` | Shared code everything else imports: `simulate_breaks.py` (break physics), `layout_score.py` (hand-made layout score), `bot.py` + `fastplan.py` (the playout bot) |
| `labeling/` | Bot playouts that turn boards into labels: `label_breaks.py`, `calibrate_bot.py`, `setup_labeling.sh`. See [labeling/README.md](labeling/README.md) for running on other machines |
| `experiments/` | Tests and model training: `signal_test.py`, `clean_test_set.py`, `label_budget_test.py`, `train_gbm.py`. `pick_group.py` gives a pick and confidence level for one board, using the averaged set network (`set_net.py`, packed by `pick_net.py`) |
| `viz/` | HTML pages for looking at boards: `render_layouts.py`, `replay_games.py` |
| `vision/` | Photo → ball positions (its own uv env). See [vision/README.md](vision/README.md) |
| `docs/` | [DECISIONS.md](docs/DECISIONS.md), the decision log |
| `splits/` | Fixed seed lists (clean test set, 32-game training boards), tracked in git |
| `data/`, `models/`, `reports/` | Outputs, not in git |

Run everything from the repo root: `uv sync` once (it installs `core` so the
scripts can import it), then `uv run python <folder>/<script>.py ...`.

## Step 1: simulated breaks

```bash
uv sync
uv run python core/simulate_breaks.py --n 10000 --out data/breaks          # 2D physics (default)
uv run python core/simulate_breaks.py --n 1000 --engine 3d --out data/b3d  # 3D physics (balls can jump)
```

Each break is played at one of three skill levels (`SKILLS` in the script):
pro, semipro or amateur. They differ in speed, aim precision and spin mix.
`--skill mix` (the default) picks one per break, equally often. `--skill pro`
and the others run a single level.

Writes Parquet shards (`--format csv` also works) plus `_meta.json` (table size,
pocket centres, parameter ranges, column legend). Load with
`pd.read_parquet("data/breaks")`. One row per break; every row has a `seed` that
reproduces it exactly via `simulate_break(seed, engine)`.

Columns: randomized inputs (`skill, spin_type, cue_x, cue_y, V0, a, b, theta, aim_offset,
spacing_factor, phi, apex_ball`), outcome summary (`pocketed, n_solids_pocketed,
n_stripes_pocketed, eight_pocketed, scratch, off_table, n_obj_rails,
legal_break, ...`) and per ball `b{id}_x0/_y0` (start), `b{id}_x/_y` (end, NaN if
gone), `b{id}_status` (0 on table, 1 pocketed, 2 off table), `b{id}_pocket`.
