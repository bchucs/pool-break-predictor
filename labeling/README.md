# Labeling breaks with the bot on other machines

Each break is labeled by `label_breaks.py`: the player at the table plays
`--games` full APA games as solids and as stripes against an equal opponent
(semipro by default, see `core/bot.py`). Label = (wins as solids - wins as stripes) / games.

Speed (fast planner, `bot.FAST = True`): about 0.93 breaks/s on a 10-core M-series
Mac with 9 workers, so roughly 1 break per 10 core-seconds at 4 games per group.
All ~97.7k breaks: about 270k core-seconds, i.e. ~75 core-hours.

## What to copy to each machine
- this repo (code: `core/` and `labeling/`, plus `pyproject.toml`)
- `data/breaks_100k/` (68 MB of Parquet)

## Set up
    bash labeling/setup_labeling.sh   # makes .venv-label (macOS or Linux; Python 3.12/3.13)

On a Mac with uv you can use `uv run python ...` instead. Run every command from the repo root.

## Run (split over N machines)
Every machine uses the same command with its own part; chunks (1000 breaks
each) are dealt out round-robin, and finished chunks are skipped, so a stopped
run resumes where it left off:

    nohup .venv-label/bin/python labeling/label_breaks.py --breaks data/breaks_100k \
        --out data/labels_semipro_fast --games 4 --part 1/3 > label_part1.log 2>&1 &

`--workers` defaults to cores - 1.

## Merge
Copy every machine's `data/labels_semipro_fast/labels_*.parquet` into one folder;
`pd.read_parquet("data/labels_semipro_fast")` reads them all. Chunk numbers
don't overlap between parts.

Note: `data/labels_semipro` (first 2,000 breaks) was made with the older,
slower all-physics planner; keep it separate from the fast-planner labels.
