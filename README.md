# post-break-predictor

Predicting stripes vs solids from 8-ball break layouts.

## Step 1: simulated breaks

```bash
uv sync
uv run python simulate_breaks.py --n 10000 --out data/breaks          # 2D physics (default)
uv run python simulate_breaks.py --n 1000 --engine 3d --out data/b3d  # 3D physics (balls can jump)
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
