# Decision log

A running record of decisions, tradeoffs and direction for the 8-ball solids/stripes model.
Add new entries at the top of the log (newest first). Each entry: decision, alternatives, why, tradeoff.
When a decision is reversed, add a new entry that points back to the old one rather than editing it.

## Current direction (as of 2026-12-15)

- **Goal:** given a post-break board, predict which group (solids or stripes) to choose. Later: top-down photo → vision model → ball positions → this model.
- **Data:** all labels come from simulation (pooltool, 2D physics). Breaks at three mixed skill levels; boards labeled by semi-pro bot playouts of full APA games, 4 games per group per board.
- **Now:** labeling is the bottleneck (~75 h on the Mac). Stopped after ~2,000 boards; boris is finding more machines and will split the work with `--part`. Next speedup is a geometry-based planner (~4x).
- **Models:** gradient boosting baseline first, then a set or graph network. Hand-weighted layout score is the baseline to beat (~55% agreement with bot labels).
- **Vision:** YOLO with table-corner warping, pre-trained on synthetic renders, fine-tuned on real photos. boris trains the models himself.

---

## 2026-12-15

### Predict the choice for a specific board, not which group is better overall
- **Decision:** the target is "which group should I pick for this board", conditioned on the ball layout.
- **Alternatives:** predict whether solids or stripes is better in general.
- **Why:** the general question has no useful answer (the groups are symmetric); the value is in reading a specific layout. It also fits the future photo → positions → model pipeline.
- **Tradeoff:** needs per-board labels, which are expensive to produce.

### Labels come from simulation (pooltool, 2D physics)
- **Decision:** generate breaks and labels with pooltool, using 2D physics.
- **Alternatives:** real game data (none available); pooltool's 3D physics.
- **Why:** no real data exists. 3D physics sent balls off the table.
- **Tradeoff:** labels reflect the simulator and the bot, not real players. 2D loses jump/airborne effects.

### Break settings: three skill levels mixed equally
- **Decision:** pro 25–30 mph / aim SD 0.3 mm; semi-pro 20–25 mph / 2.9 mm; amateur 15–20 mph / 5.7 mm. Aim is a Gaussian centered on the head ball. Spin is stun, top or slight draw (~3 mm below center), no side spin. Cue ball starts in the middle 25% of the table's width. Levels mixed at random in equal parts.
- **Alternatives:** a single skill level; tighter aim spread.
- **Why:** speeds come from Dr. Dave's measurements. Tightening aim further was rejected as unrealistic. Mixing levels covers the range of boards a real player will see.
- **Tradeoff:** scratch rates of 9–18% were accepted because the sim is very sensitive to small misses; those breaks are lost data.

### Rack: 8 in the middle, one solid and one stripe in the back corners, rest random
- **Decision:** replace pooltool's default rack.
- **Alternatives:** pooltool's default rack.
- **Why:** the default fixed which slots held solids and stripes, which biased results toward solids.
- **Tradeoff:** the first 100k-break run was deleted and rerun (time cost).

### Rules: APA 8-ball; skip racks where the 8 drops on the break
- **Decision:** use APA rules. Breaks that pocket the 8 are skipped.
- **Alternatives:** BCA/WPA rules.
- **Why:** APA is what boris plays. An 8 on the break ends the game, so there is no group choice to learn.
- **Tradeoff:** the model is tuned to APA conventions (open table after break, group set by first called ball).

### Hand-weighted layout score is a baseline and features only
- **Decision:** the layout score (open shots, blockers, clusters, problem balls, etc.) is used as a baseline (~55% agreement with bot labels) and as raw input features. Its weights do not drive labels.
- **Alternatives:** use the score as the label, or blend it with bot labels.
- **Why:** boris wants the model to learn the weighting itself.
- **Tradeoff:** labels depend fully on bot playouts, which are costly and noisy.

### Labels: semi-pro full-game win rate, 4 games per group, many boards
- **Decision:** label each board by full-game win rate from bot playouts at semi-pro level, 4 games as solids and 4 as stripes.
- **Alternatives:** many games per board on fewer boards; multiple skill levels; cheaper turn-only labels.
- **Why:** many boards with few games beats few boards with many games; the model averages the noise across boards.
- **Tradeoff:** per-board labels are very noisy; individual labels can't be trusted on their own.

### Labeling compute: split across machines, geometry planner, more cores
- **Decision:** labeling on the Mac takes ~75 h. Stopped after ~2,000 boards; boris will find more machines and split the work with `--part`. Chosen speedups: a geometry-based planner (~4x) and more cores.
- **Alternatives:** GPU physics engine; cheaper turn-only labels.
- **Why:** labeling is CPU-bound and splits cleanly. A GPU engine is a big rewrite; turn-only labels measure the wrong thing.
- **Tradeoff:** the planner approximates the physics search, so it may change bot behavior slightly.

### No GPU for the main model
- **Decision:** train the solids/stripes model on CPU.
- **Alternatives:** cloud vGPU.
- **Why:** the dataset is small tabular/set data, and the bottleneck is CPU-bound labeling, not training.
- **Tradeoff:** may revisit if a large graph network is used.

### Vision: YOLO with corner warping, color/pattern identity, synthetic pre-training
- **Decision:** YOLO detection, warp the table using its corners, identify balls by color and stripe pattern (not numbers). Pre-train on synthetic pooltool renders, fine-tune on real photos. boris trains the models himself.
- **Alternatives:** reading ball numbers; training on real photos only.
- **Why:** numbers are often hidden. Synthetic renders are free and unlimited labeled data.
- **Tradeoff:** sim-to-real gap; real photos are still needed for fine-tuning.

### Model candidates: gradient boosting first, then a set or graph network
- **Decision:** start with a gradient boosting baseline, then try a set or graph network over ball positions.
- **Alternatives:** going straight to a neural net.
- **Why:** boosting is fast, works on small data and gives a clear bar. Set/graph models handle a variable number of balls and are order-independent.
- **Tradeoff:** boosting needs hand-built features; the network needs more data.
