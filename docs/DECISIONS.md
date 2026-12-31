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

## 2026-12-29

### Vision: pix2pockets validation holds out whole events (boris: "Yes" to holding out whole matches)
- **Problem:** the pix2pockets `data.yaml` files used the training photos as validation, so a score there would mean nothing. A random split would leak: at least 144 of the 247 photos have a near twin.
- **Decision:** `vision/pix2pockets_data.py build` writes separate train (208) and val (37) photos. Val is every photo from the US Open 2023, Kozoom, two APA events and a set of overhead APA frames (`VAL_EVENTS`). Train is the Predator World 8-Ball Championship and one APA ballroom event.
- **Why events and not just matches:** Predator matches share one table, camera and room, so frames from different matches still look almost the same (thumbnail correlation up to 0.998). Between the train and val photos the highest is 0.71.
- **Alternatives:** a random split (leaks); by match only (keeps twins on both sides).
- **Tradeoff:** training loses its most varied photos, and 37 val photos give a rough score. Photos were sorted by eye. After settings are chosen, a final model could train on all 245, but then has no real-photo validation score.

### Pick command uses the averaged set network (boris: "Yes for both", to the switch and to the open-table merge)
- **Decision:** `experiments/pick_group.py` now uses `models/setnet_avg5_20261229.pt`, the five set network runs averaged, packed by `experiments/pick_net.py`. PyTorch joins the main environment. `--model` still takes the old GBM file.
- **Why:** on the 999 clean boards its correlation is 0.394 against 0.338 for the old model, difference +0.056 [+0.026, +0.085], and it is right more often on its surest half (73% against 69%). Over all boards it is right 63.1% against 62.0%, a difference that could be luck (+1.1 points [-1.6, +3.7]). Details in the 2026-12-28 entry on the averaged network.
- **Cutoffs:** checked again and unchanged at 6.5 and 3 points. The network's predicted sizes are close to right (label-on-prediction slope 1.07 on the 9,616 dev boards, 0.98 on clean), and the same cutoffs give the same shares as before. Dev shares: strong 21%, lean 33%, toss-up 46%.
- **Levels on the 999 clean boards:** strong pick 217 boards, 81% right [75, 86], +10.0 points; lean 330, 65% [60, 70], +4.6; toss-up 452, 53% [48, 58], +1.0. The old model had 209, 324 and 466 boards with 76%, 63% and 55% right.
- **Checked:** rebuilt from ball positions alone, all 999 clean boards give the training run's predictions to within 0.000003, with the same picks.
- **Open-table rule:** `open_table.py` uses the pick command's model by default, so it now uses the network too. One pick took 76 ms there against 131 ms with the GBM (24 boards). The rule stays off by default and no labels were made with it.
- **Alternatives:** the F12 GBM (no PyTorch, smaller step up); keeping the saved GBM.
- **Tradeoff:** a large install, and the model file lives only in `models/` on the Mac, like the others; if it is missing, the pick command says how to copy or rebuild it. Machines set up without uv need torch installed to use the open-table rule. Still not tested on a real photo end to end.

## 2026-12-28

### Set network averaged over five runs: best correlation so far (boris: "yes" to the second run; adoption not decided)
- **Run:** the full variant five times (seeds 1-5, 12 epochs instead of 40, other settings unchanged), plus `feature_test.py --save F12`, on a Spot c2d-highcpu-56 in about 25 minutes. The F12 retrain gave its old scores (0.368, 61.4%) and is now kept in `models/`. Network outputs are in `data/setnet2` (not committed). Scored with `experiments/set_net_compare.py --average --f12`; brackets are bootstrap 95% over boards.
- **Dev boards (9,616):** average of five 0.171 [0.151, 0.189], F12 0.158 [0.139, 0.177], paired difference +0.012 [+0.005, +0.019]. Share right: -0.3 points [-1.1, +0.5].
- **Clean boards (999):** average of five 0.394 [0.339, 0.448], 63.1% right [59.9, 66.3]. Against F12: corr +0.027 [+0.004, +0.048], right +1.8 points [-0.7, +4.2]. Against the saved GBM (0.338, 62.0%): corr +0.056 [+0.026, +0.085], right +1.1 points [-1.6, +3.7].
- **Surest half of its picks (clean):** 73% right, against 71% for F12 and 69% for the saved GBM; difference from the saved GBM +0.4 to +7.0 points. Surest fifth: 82%, 82% and 78%, differences not established.
- **Run-to-run luck is small:** the five runs score 0.167 to 0.172 on dev and 0.384 to 0.397 on clean, so averaging adds little over one run. They were best at epochs 1 to 4.
- **Reading:** a real but small gain in how well the size of the difference is predicted; no shown gain in how often the pick is right over all boards.
- **Alternatives:** adopt F12, which needs no torch; stay with the saved GBM.
- **Tradeoff:** the network needs torch in the main environment (now only in `vision/`), and the confidence cutoffs and `pick_group.py` would have to be redone for it. The clean boards have now scored many models, so small differences on them deserve some caution.

### Open table after a first shot that makes nothing (boris: "Table should stay open", "Sounds good")
- **Decision:** `play_game(pick_group=...)` in `core/bot.py` keeps the table open until a solid or stripe is legally made. While it is open, the next player asks the trained model which group is better on the balls as they lie, then shoots for that group or plays safe. Off by default, so existing labels stay reproducible. The model part is `model_picker` in `experiments/open_table.py`.
- **Open-table details:** hitting either group first is legal, the 8 first is a foul. Making only the other group's ball gives the shooter that group. Making one of each keeps the table open and the same player shoots (APA). A safety tries to hide both groups from the opponent.
- **Why:** it is the real rule and not an edge case. The first shot makes nothing in 30% of first turns as an assigned group (10,000 boards), and in 20% [17, 23] when the shooter takes the group with the better shot (300 boards).
- **Alternatives:** pick by the best shot available (boris: the player should still go for the better group, even on the second shot); pick by the hand-made score (weaker than the model at predicting who wins).
- **Checked:** with the setting off, 240 of 240 games on 60 boards replay exactly as before. On against off, 300 boards, one game per group with the same seeds: the next player had to pick in 29% of games, the first player ended up with the other group in 16%, the winner changed in 13%, and the first player's win rate moved -0.3 points [-3.3, +2.5].
- **Tradeoff:** games with the setting on depend on the model file (`gbm_20261216_210618.pkl`, right on about 62% of boards), so record it with any labels made that way. In 16% of games the player tested as solids ends up with stripes or the reverse, so win labels would mean "which group to shoot at first" and the gap between groups may shrink. No boards were relabeled. A pick takes about 0.1 to 0.2 s.

### Set network result: beats the saved GBM on correlation, not on share of right picks (which model to adopt not decided)
- **Run:** boris asked for a VM instead of Colab ("Can you just do this in a vm"). The three variants trained on CPU on a Spot c2d-highcpu-56 (GPU quota is 0) in about an hour, 40 epochs, one seed each, settings unchanged. Outputs in `data/setnet` (not committed). Scored with `experiments/set_net_compare.py`; brackets are bootstrap 95% over boards.
- **Variants on the 9,616 dev boards (corr):** full (ball tokens + board features) 0.170 [0.150, 0.189], noglob (ball tokens with per-ball shot features) 0.153 [0.133, 0.172], raw (x, y and type only) 0.134 [0.114, 0.153]. Full minus noglob +0.017 [+0.008, +0.027], full minus raw +0.037 [+0.021, +0.052], so full was chosen.
- **Full on the 999 clean boards:** corr 0.383 [0.328, 0.434], 62.1% right [59.0, 65.3]. Saved GBM on the same boards: 0.338 [0.280, 0.393], 62.0%. Paired difference: corr +0.044 [+0.015, +0.074], right +0.1 points [-2.4, +2.6]. The two agree on 85% of picks.
- **Against the F12 GBM (dev 0.158, clean 0.368, 61.4%):** slightly higher on both sets, but that model's predictions were never saved, so there is no paired range and the gap is not established.
- **What it suggests:** hand-made features still help, since raw positions alone score lowest. Full was best at epoch 5 of 40 on the validation boards and got no better after.
- **Tradeoff:** one training run per variant, so the ranges leave out run-to-run luck. All three clean scores were printed at the end of training, but the choice used dev only. The three confidence levels were set for the saved GBM and would need resetting.

### Set network goes to Colab, with file checks in the notebook (boris: "Ok lets try that")
- **Decision:** train the set network prepared on 2026-12-16 as designed (three variants: full, noglob, raw) and compare it with the GBM. The model, settings and `data/set_data.npz` are unchanged; boris runs the training on Colab.
- **Notebook change:** `experiments/colab/train_set_net.ipynb` now stops with a clear message if there is no GPU, a file is missing, cut off or damaged, or the board counts are wrong, and if a run fails. The last cell packs all results into `setnet_results.zip`.
- **How it will be judged:** variants are compared on the 9,616 dev boards, and the clean boards are only used to score the chosen one, with a bootstrap range. Bars: F12 GBM dev 0.158, clean 0.368 (61.4% right, model not saved); saved GBM clean 0.338 (62.0% right).
- **Alternatives:** choosing by clean score (999 boards, too few: about ±0.06).
- **Tradeoff:** the board counts are fixed in the notebook, so it needs an edit if the data is regenerated with different boards.

### First-turn labels on 10,000 boards: weaker than the 300-board test said (boris: "Continue, but use the vm")
- **Run:** `labeling/label_first_turn.py`, semi-pro, 4 first turns per group, on 10,000 random boards that have win labels (`splits/first_turn_train_seeds.txt`, none from the clean test set). Output in `data/labels_first_turn_semipro`: 80,000 turns, no errors. About 17 minutes on a Spot c2d-highcpu-56; VM, disk and firewall rule deleted after. A 12-board rerun on the Mac gave identical turns.
- **Corrects the entry below:** the 300 clean boards were a lucky sample. Correlation with win labels from separate games is only +0.053 [+0.035, +0.071] here (4-game labels), and +0.050 [-0.086, +0.180] on the 225 boards that also have 32-game labels, against +0.32 on the 300.
- **Corrected estimates (`experiments/first_turn_label_check.py`):** a 4-game first-turn label correlates 0.27 [0.18, 0.37] with the true win difference (was 0.62), against 0.20 for a 4-game win label. Without noise it would reach 0.34 [0.22, 0.46] (was 0.79). It is still cheaper per bit of signal, but it mostly answers a different question from who wins.
- **Balls left:** balls still left after the first turn does better, 0.50 [0.41, 0.60], but most of that is balls already down after the break (0.42 [0.33, 0.52]), which the model already gets as an input. Balls made still adds something on top of it (standardized weights 0.027 [0.020, 0.034] and 0.036 [0.029, 0.043]).
- **Decision (boris: "drop the idea"):** don't train with these labels and don't label more boards by first turn. The alternative was adding them as an extra training signal next to the win labels, with a small gain expected at best. The labels and scripts stay in place unused.
- **Tradeoff:** these ranges treat the noise estimates (from the 32-game sets) as exact, so the real uncertainty is somewhat wider.

### Pick command for one board (boris: "Ok sure")
- **Decision:** `experiments/pick_group.py` takes a simulated break (`--seed`) or a JSON file of ball positions (`--board`, including what `vision/pipeline.py` prints) and prints the group, the predicted win-rate gain and the level. It uses the saved 0.34 model, no training. It warns if given a model the cutoffs weren't set for.
- **Checked:** on all 999 clean boards, rebuilding the inputs from ball positions gives the same predictions as the confidence test. Levels: strong pick 209 boards, 76% right; lean 324, 63%; toss-up 466, 55%.
- **Alternatives:** wait for the next model first; a page instead of a command.
- **Tradeoff:** the averaged 0.37 kind of model isn't supported yet. Not tested on a real photo end to end, and a ball the photo misses counts as pocketed.

### Confidence shown as three levels (boris: "I agree, three levels")
- **Decision:** the predictor always names a group and the predicted win-rate gain, with one of three levels: strong pick (6.5+ points), lean (3 to 6.5), toss-up (under 3). Numbers behind the cutoffs are in the confidence test entry below.
- **Alternatives:** no pick below a single cutoff (silent on about 4 boards in 5 at 6.5 points); always pick and show only the predicted gain.
- **Why:** the surest fifth of picks is right about 76% of the time against 62% overall, and "toss-up" is itself useful to know (55% right, either group is fine).
- **Tradeoff:** the cutoffs fit the saved 0.34 model and must be reset for the next one. Nothing displays them yet: the repo has no script that takes one board and gives a pick.

### Confidence test: the model's surest picks are clearly better (cutoff and display not decided)
- **Test:** `experiments/confidence_test.py` ranks the 999 clean boards (32 games per group) by the size of the predicted win-rate difference, using the saved GBM (`gbm_20261216_210618`, clean corr +0.338, not the +0.368 F12 model, which was never saved). Nothing was trained.
- **Result:** share of picks matching the 32-game winner (ties left out), and win-rate gain over the other group, with bootstrap 95% ranges: all boards 62% [59, 65], +3.8 points; surest half 69% [64, 73], +6.2; surest 30% 72% [66, 77], +7.8; surest 20% 77% [70, 84], +9.5; surest 10% 82% [72, 89], +11.2.
- **Sizes are close to right:** in the top fifth the model predicts +9.7 points and the games show +9.5. Label-on-prediction slope over all boards is 0.87, so it overstates slightly.
- **Proposed, waiting for boris:** three levels by predicted difference. Strong pick at 6.5+ points (21% of boards, 76% right, +9.1), lean at 3 to 6.5 (32%, 63%, +3.8), toss-up under 3 (47%, 55%, +1.4).
- **Alternatives:** no pick below a single cutoff; always pick and only show the predicted difference.
- **Tradeoff:** a higher cutoff is right more often but stays silent on more boards. Cutoffs were chosen on the same 999 boards that score them, and they need resetting if the model or labels change. The gains are for the semi-pro bot, not real players.

### Pro-level playouts instead of semi-pro: no clear gain, so labels stay semi-pro for now (boris: "start 4 different threads", then "Yes" to a cloud VM)
- **Test:** `experiments/pro_label_test.py`, 300 of the clean test boards (`splits/first_turn_seeds.txt`), 32 full pro games per group, against the 32 semi-pro games per group those boards already had. The pro games use different random seeds, so the two labels share no luck. Label = win rate as solids minus as stripes. Ranges are bootstrap 95% over boards.
- **Result:** real variance between boards (coin-flip noise taken out) is **0.0066 [0.0030, 0.0105] at pro vs 0.0052 [0.0020, 0.0085] at semi-pro**, difference +0.0013 [-0.0032, +0.0061]. Noise per game is the same (0.495 vs 0.497). Best correlation any model could reach against 4-game labels: 0.22 [0.15, 0.28] vs 0.20 [0.13, 0.25]. The hand-made score's slope against the label is no steeper at pro (difference -0.03 [-0.17, +0.12]).
- **Same preferences:** with noise taken out, pro and semi-pro labels correlate about 1.0 (range 0.64 up to the maximum), so there is no sign that the better group changes with skill.
- **Why it barely helps:** pro games are only a little shorter (14.2 vs 15.8 shots) and still average 4.7 turns; the first player runs out on the first turn in 4.9% of them. Both skills use the same planner and differ only in execution error, so this tests steadier aim, not smarter play.
- **Conclusion:** a pro relabel is not worth it on this evidence. The best guess is that 4 semi-pro games equal about 3 pro games, and no gain at all is well within the range.
- **Alternatives:** more boards to pin down a small gain (would not change the choice much); 8 games per group as first planned (too noisy to show anything but a very large gain, so 32 were run).
- **Tradeoff:** 300 boards can't rule out a modest gain. Run on a Spot c2d-highcpu-56 VM in 17 minutes, 19,200 games, no errors. Games are saved one by one in `data/pro_label_test` (not committed).

### First-turn label test: agrees with who wins, much less noisy per game (result; relabeling not decided)
- **Test:** `experiments/first_turn_test.py`, semi-pro, 300 random clean boards (`splits/first_turn_seeds.txt`), 8 games per group. Label = balls the player makes in the first turn as solids minus as stripes. Yardstick = the 32-game win difference; game seeds don't overlap with it. Brackets are bootstrap 95%.
- **Result:** correlation with the 32-game win difference +0.345 [+0.250, +0.441]; same better group on 60% [54, 67] of boards. By number of first turns per group: 0.21 (1), 0.26 (2), 0.31 (4), 0.35 (8). Estimated correlation of a 4-game label with the true win difference: 0.62 [0.45, 0.89] for first turns, 0.20 [0.13, 0.25] for full games.
- **Cost:** a first turn takes 0.15 s against 0.66 s for a full game (4.4x cheaper, not the 6x guessed).
- **Limit of the label:** estimated correlation between the noise-free first-turn label and the true win difference is 0.79 [0.59, 1.14], so it is not the same question as who wins. Predicting it perfectly would score about 0.40 on these boards, close to the current GBM's 0.38, so replacing the win label may gain little by itself.
- **It adds to the GBM:** the two correlate only +0.23, and both count when predicting wins together (standardized weights: GBM +0.046 [+0.030, +0.061], first turn +0.039 [+0.025, +0.053]).
- **Opponent's next turn:** subtracting the balls the opponent makes in the turn after did not help (+0.311 [+0.214, +0.410]) and doubles the cost, so it is no fix for the missing value of opponent problem balls.
- **Balls already down:** counting balls still left after the first turn instead of balls made gave +0.386 [+0.291, +0.470]. Found after looking at the data, so it needs a check on other boards.
- **Tradeoff:** one skill level, 300 boards, and boards from the clean test set were used to judge the label. About 12% of these boards start with a break scratch, played under the old ball-in-hand-anywhere rule.

### Vision: real photos from pix2pockets as an extra training set (boris: "Yes")
- **Decision:** `vision/pix2pockets_data.py` turns the pix2pockets dataset (Schiøtt, Petersen and Papadopoulos, SCIA 2025, CC BY 4.0; `8-Ball-Pool-3.zip`, 247 labelled frames, mostly tournament broadcasts of 7 and 9 ft tables) into our three YOLO sets: pockets (6 keypoints), dots and flattened balls. They label balls and rail sights but not pockets, so the six pocket points come from a camera fitted to their sight labels, then checked by eye on contact sheets. 245 of 247 fitted (median sight miss 0.5 px per 1600 px); the 2 with too few sights are dropped. Output goes to `vision/out/pix2pockets/data` (not committed) with a CREDITS.md.
- **Alternatives:** mark pockets by hand (slower, and our hand marks on boris's photos were ~5 px off); use only their ball boxes on the unflattened photo (doesn't match how our ball model sees tables).
- **Fit details:** the first fits put the camera under the cloth in 109 photos (a mirror solution that fits the sights equally well but moves pockets the wrong way, because sights sit 3.5 cm above the cloth), and straight-down views could slide toward a very wide lens close to the cloth. Fixes: only cameras above the cloth are accepted, the sight spacing is held near a quarter width / eighth length, and a weak prior on camera height settles the straight-down case.
- **Tradeoff:** pockets are only as good as the sight labels and the assumed sight layout; the near pockets of angled views are hidden behind the cushion and can't be checked by eye. 9 ft tables come out with smaller balls on the flattened table (median radius 11.5 px vs 14.3 for 7 ft), and ball boxes are sized from their own labels. The set is mostly one tournament's tables, so it adds real camera and lighting variety rather than table variety. If they're published or used commercially, the CC BY credit has to go along.

### Next directions for label noise: four separate threads (boris: "start 4 different threads one for each of these")
- **Problem:** a full game's result barely depends on the opening layout. Games run about 15 shots with many turn changes, and the position after 4 or 8 shots does not predict the winner (entry below). The model sits at 0.37 on the clean boards against a likely ceiling of about 0.46.
- **Directions, each in its own thread:**
  1. Label the first turn (balls made before missing, as solids vs stripes) instead of the whole game. Cheaper (about 1/6 of a game) and tied directly to the layout, but a different question, so check it agrees with who wins.
  2. Label at pro skill: less luck, so board differences may show through more clearly. Compare against semi-pro on a few hundred boards.
  3. Show confidence: give a pick only when the model is sure, instead of chasing accuracy.
  4. Widen the bot's shot search (banks, combos) so it plays safe less. Most work, unclear payoff.
- **Tradeoff:** 1, 2 and 4 all touch `core/bot.py` and labeling, so their code changes need to go one at a time. CPU tests share the Mac (keep core counts low) or need a VM.

### Small test: does the position after a few shots predict who wins? (boris: "do 100 games")
- **Test:** 100 full default-bot games (50 boards outside the test sets, each played as solids and as stripes, head string rule off). The layout after 0, 4 and 8 shots, compared with who won. Ranges are bootstrap 95%.
- **Result:** almost no signal. Correlation with "player A won" (games still going): hand-made score difference +0.04 [-0.15, +0.28] at the start, +0.03 [-0.17, +0.22] after 4 shots, +0.08 [-0.14, +0.27] after 8. Balls-left difference after 8 shots +0.15 [-0.06, +0.34]. Who is at the table after 4 shots +0.08. A 5-fold logistic fit on these was no better than chance (too few games to fit). After 8 shots 10 games were already over; a short playout that counts those exactly and the rest as unknown correlates +0.21 [+0.03, +0.36] with the result, all of it from the finished games.
- **Conclusion:** a short playout scored with the hand-made score would mostly replace a game's result with noise. Not building it for now.
- **Tradeoff:** 100 games is small (ranges about ±0.2); a weak real link could still be there.

### Safety cutoff matches dropped (boris: "1")
- **Decision:** `Planner(safety_cutoff=...)` and `bot_match.py --safety-cutoff` exist, but the planned matches (0.25 and 0.15 vs 0.35) were not run.
- **Why:** in 300 logged default-bot games, 591 of 1,051 safeties had no makeable pot at all, and only 103 came from a pot valued 0.15 to 0.35, the only range a lower cutoff changes. The bot plays safe mostly because its shot search (direct pots only, no banks or combos) finds nothing.
- **Tradeoff:** the bot may still play safe more than a real semi-pro; widening its shot search is the lever if that matters later.

## 2026-12-19

### Bot planning two shots ahead, and ball-in-hand spots picked by the next shot: not adopted (boris: "Yes" to building and testing)
- **Decision:** `core/bot.py` has a `Planner` option: `depth=2` judges position by the next two shots instead of one, `bih_position=True` picks ball-in-hand cue spots by the next shot as well as make chance. Neither reached the 53% cutoff set before the match, so the default stays the one-shot planner that made the labels. `play_game(head_string=True)` adds the APA rule that a break scratch gives ball in hand behind the head string at a ball outside it. It is off by default, so `label_breaks.py` still uses ball in hand anywhere.
- **Test:** `experiments/bot_match.py`, semi-pro error for both sides, head string rule on. Each board is played 4 times (each bot first, as solids and as stripes). No boards from the clean test or 32-game training sets. Ranges are a bootstrap over boards. The default bot was checked to play the same games as before the change (90 boards).
- **Result:** two shots ahead wins **51.3% [49.8%, 52.8%]** (1,000 random boards, 4,000 games) at 83 vs 75 ms planning per shot. Ball-in-hand spots win **49.6% [48.3%, 50.9%]** (999 scratch boards, 3,996 games; 1 board dropped on a pooltool assertion error). The two were not combined, since neither helped clearly.
- **Also seen:** in 300 logged games of the default bot, 48% of turns ended on a safety, 43% on a pot attempt and 9% on a fallback shot. Pots rated above 95% went in 93% of the time, pots rated 70-85% only 68%. First-turn runouts were about 2% of games in the matches.
- **Alternatives:** adopt two shots ahead anyway (small possible gain, but every label would need redoing); plan 3+ shots ahead or allow for position error (not tried).
- **Also checked:** solids and stripes playouts already share random seeds, but per-game results are uncorrelated (+0.01 [-0.05, +0.07] on the clean boards, -0.03 [-0.08, +0.01] on the 32-game training boards), so pairing does not cut label noise.
- **Tradeoff:** the options stay in the code unused. Labels for the ~15% of boards with a break scratch were made under the wrong ball-in-hand rule until those are redone.

## 2026-12-16

### Set network over ball tokens, prepared for Colab (idea 5; boris: "yes")
- **Decision:** `experiments/set_data.py` writes `data/set_data.npz` (60 MB, ~2.5 min): one token per ball on the table (up to 16) with centred x, y, ball type, and the per-ball shot features from `layout_score.ball_features` (best make chance, makeable area, shot now, q, open pockets, clustered, rail, hanger, gaps and distances), plus the 149 F12 board features with the column swap map. Splits match `feature_test.py` exactly (train 87,038 / dev 9,616 / clean 999). `experiments/set_net.py` (numpy + torch only): token MLP → 3 pre-norm transformer layers (d 128, 4 heads) → pooled means over solids, stripes, all, plus the 8 and cue tokens, plus an MLP of the board features → MLP head g. Prediction = (g(board) − g(swapped board)) / 2, so swapping groups flips the sign exactly (checked: error 0) and ball order doesn't matter (checked: 1e-7). Random table mirrors per board in training, averaged over the 4 mirrors at evaluation. MSE on the 4-game label, AdamW lr 5e-4, wd 0.05, cosine with 5% warmup, batch 512, 40 epochs, best epoch by corr on 10% of train; dev and clean scored once at the end. `experiments/colab/train_set_net.ipynb` runs three variants: full (tokens + board features), noglob (tokens only), raw (x, y and type only). Only smoke-tested locally (2 epochs on 4k boards); boris trains.
- **Alternatives:** DeepSets (mean pooling, no attention between balls: can't see blocking); a graph net with explicit pair edges (idea 6: more work, try if attention looks promising); a CNN on a rasterized table (needs fine resolution for 2 mm gaps); swap augmentation instead of the built-in antisymmetry (the model would only learn it approximately).
- **Why:** the GBM looks saturated at ~0.37 clean; attention over balls can model which balls block which shots without hand-made features. The three variants show whether the net adds anything beyond the hand features, and whether it can learn geometry from positions alone.
- **Tradeoff:** needs a GPU (Colab T4); with 87k noisy labels the net may just match the GBM. Clean corr has a ±0.06 range, so compare runs on dev (9.6k boards).

### Extra targets from the label files (idea 7; boris: "go ahead")
- **Decision:** `experiments/aux_target_test.py` tests the other numbers the labels hold, on the F12 features, same GBM, splits and seeds as `feature_test.py`. The labels only record wins, draws and `shots` per group, and `shots` is the game's total length (both players), not the shooter's own shots. Arms: diff (today's model); per-group (one model predicts a group's own win rate from its own, the opponent's and neutral features; prediction = solids view − stripes view); diff+stack (diff model plus out-of-fold predictions of game length and the player's overall win rate); blend (average of diff and per-group).
- **Alternatives:** a blended target label + λ·shots difference (checked first on the clean boards: shots difference barely tracks the 32-game label, corr +0.04, and any λ > 0.02 makes the target worse); a neural net with several output heads (not needed to answer whether these targets carry signal).
- **Result:** clean corr: diff +0.368, per-group +0.369, diff+stack +0.365, blend +0.373. Paired vs diff, clean: per-group +0.001 [−0.017, +0.018], stack −0.003 [−0.011, +0.005], blend +0.005 [−0.004, +0.014]; dev: blend +0.004 [+0.001, +0.007]. Game length is easy to predict (out-of-fold corr 0.70) but unrelated to the label (corr −0.001); the overall win rate is barely predictable (0.07). **The recorded extra targets add nothing useful.** Report: `reports/aux_target_20261216_211953.csv`.
- **Why:** to see whether less noisy side targets help the label model. The ones the labeler stores don't. Useful side targets (balls each side pocketed, whether the shooter ran out, the shooter's own shot count) would need the labeler to log more and a relabel.
- **Tradeoff:** ~8 min per run; no change to the model.

### Order-free and relational features for the GBM (boris: "Do 1 and 2")
- **Decision:** `core/board_features.py` builds 123 features per board (`data/board_features_100k.parquet`, ~5 min on 10 cores). Idea 1, order-free summaries per group: per-ball q / makeable area / best make chance sorted hardest first, counts (easy, medium, shots available now), folded centroid, spread, pocket and rail distances, greedy cue→balls→8 path length. Idea 2, relationships: clusters (touching chains, mixed with opp balls or the 8), near neighbours, the same shot measures with only opp balls + 8 in the way (the table once your own balls are gone), pocket paths blocked by opp vs own balls, the 8 once your group is cleared, cue distance to the best and nearest own ball. All features are prefixed `sol_`/`str_` (group swap = column swap) or group-neutral, and use only distances or folded coordinates, so they don't change under the 4 table symmetries or renumbering inside a group (checked on 40 boards: max change 0). `experiments/feature_test.py` compares arms with the same GBM, 3 seeds averaged, trained on 87k boards, scored on a 9.6k-board 4-game dev split and on the clean set.
- **Alternatives:** keep raw slots and only add features (that's arm F12+raw); 8-version mirror augmentation instead of invariant features (train_gbm.py showed no gain); a set or graph network (ideas 5 and 6, not yet).
- **Result:** clean corr: base (raw + score parts) +0.347, F1 +0.355, F12 +0.368, F12+raw +0.367. Paired vs base: F12 clean +0.021 [−0.010, +0.054], dev +0.004 [−0.007, +0.014]. F12 − F1 clean +0.013 [−0.003, +0.028]. **Small, not significant gains.** Dropping the raw positions loses nothing (F12 ≈ F12+raw), so the model can now be fully mirror-invariant with no augmentation. Top features on dev (grouped permutation): balls near a rail (n_near_rail, by far), the hand score diff, the easiest ball's makeable area, spread, best shot now, opponent hangers, the 8 once your group is gone. Report: `reports/feature_test_20261216_204908.csv`, importances in `reports/feature_importance_20261216_204908.csv`.
- **Why:** test whether the GBM was held back by how the board is described. It mostly isn't: on the dev set (4-game ceiling ~0.18) every arm sits at ~0.155–0.159.
- **Tradeoff:** 28 ms per board per core to compute (vs ~18 ms for the layout score alone); more code to keep in sync with `layout_score.py`.

### Repo layout: scripts sorted into core/, labeling/, experiments/, viz/ (boris: "core works, go ahead")
- **Decision:** the 14 loose root scripts moved with `git mv` (history kept). `core/` holds the shared code (`simulate_breaks`, `layout_score`, `bot`, `fastplan`) as an installable package: pyproject has a hatchling `[build-system]`, so `uv sync` installs it and scripts import `from core.bot import ...`. `labeling/` holds `label_breaks`, `calibrate_bot`, `setup_labeling.sh` and LABELING.md (now `labeling/README.md`). `experiments/` holds `signal_test`, `clean_test_set`, `label_budget_test`, `train_gbm`. `viz/` holds `render_layouts`, `replay_games`. Scripts run by path from the repo root (`uv run python experiments/train_gbm.py`), so default paths like `data/breaks_100k` are unchanged. `vision/`, `docs/`, `splits/`, `data/`, `models/`, `reports/` stay where they were. Older entries below use the old bare file names; they now live in the folders above.
- **Alternatives:** plain folders run with `python -m labeling.label_breaks` (no packaging, longer commands); also sorting the inside of `vision/` (left for later, since the vision work is ongoing); leaving everything flat.
- **Why:** with everything in the root it was hard to tell shared code from one-off experiments.
- **Tradeoff:** non-uv machines need one extra install step (`pip install --no-deps -e .`, which `labeling/setup_labeling.sh` now does). Commands and old notes with bare script names need the folder prefix. The saved GBM pickle holds only sklearn objects, so it still loads.

### Label budget test: 2,000 boards × 32 games vs 16,000 boards × 4 games
- **Decision:** test whether clean training labels beat many noisy ones at equal playout compute. `clean_test_set.py --exclude` drew 2,000 training boards (seed 777, none from the clean test set) into `splits/train32_seeds.txt`. They get relabeled at 32 games (`label_breaks.py --seeds splits/train32_seeds.txt --games 32`, ~80 CPU-hours, ~1.5 h and ~$2 on a Spot c2d-highcpu-56). `label_budget_test.py` compares: A, 2k boards with 32-game labels; B, the same 2k with 4-game labels; C, 16k random 4-game boards (same compute as A, 3 draws); D, a 4-game learning curve 2k–96k; E, all 4-game boards with those 2k upgraded. All arms use the same GBM, without mirror augmentation or tuning, scored on the 1,000 clean boards. The headline is the paired difference A − C with a bootstrap interval, which cancels most of the test-set noise.
- **Alternatives:** bigger test (more boards, or 16 games as a middle point); upgrade a random slice of the full set only (arm E alone); skip the test and trust the variance arithmetic below.
- **Why:** it's the main open question on how to spend labeling compute next. A smoke test with stand-in labels showed the size of the gap to beat: 2k boards at 4 games gives corr ~0.15, and 16k gives ~0.29.
- **Prediction (rough):** with label variance ≈ 0.0044 signal + 0.124 noise at 4 games (noise falls 8x at 32 games), a 32-game board carries ≈ 6.5x the information of a 4-game board but costs 8x, so equal-compute 4-game data should win slightly. Correlated execution errors across games could change this, which is what the test measures.
- **Tradeoff:** ~$2 and ~1.5 h of VM time; 2,000 boards of 32-game labels are useful later anyway (training or a bigger test set).
- **Result (2026-12-16, relabel on Spot c2d-highcpu-56 finished 23:12 UTC, ~1h40m; VM and SSH firewall rule deleted after copy-back):** 1,998 of 2,000 boards labeled (2 came back without a label and are dropped). Clean set: A 32-game 2k **+0.316**; C 4-game 16k **+0.308** (sd 0.021 over 3 draws); B 4-game same 2k +0.187. Paired A − C: +0.030 [−0.005, +0.067], −0.013 [−0.054, +0.029], +0.006 [−0.037, +0.048], so **a tie at equal playout compute**. A − B = +0.129 [+0.075, +0.184]: 32-game labels are much better per board. E − all = +0.002 [−0.009, +0.012]: upgrading 2k of the 96k set does nothing. The 4-game curve keeps rising but flattens (16k 0.299, 32k 0.324, 64k 0.337, 96k 0.345). This matches the rough prediction (no sign of correlated errors making extra games worth more than the variance arithmetic says). Report: `reports/label_budget_20261216_200735.csv`.

### GBM baseline: 8-version symmetry augmentation, board-level tuning, one clean-set score
- **Decision:** `train_gbm.py` trains the gradient-boosted baseline on raw positions + layout-score parts. Each training board becomes 8 versions: 4 table symmetries (as is, left-right mirror, end-to-end mirror, 180° rotation) × solids↔stripes swap (label negated). Prediction on a board is the average over its 8 versions (swapped ones with a minus sign). Tuning: 85/15 split by board (all versions of a board on one side), a 24-setting grid (learning rate 0.03/0.06, leaves 15/31/63, min leaf 100/400, L2 1/10), and the number of rounds picked by validation correlation. The best setting is refit on all training boards, with rounds scaled by 1/0.85. The clean 32-game set is scored once at the end and is not used for any choice.
- **Layout features under mirroring:** boris's plan was to recompute the layout features for each mirrored version. `layout_score.py` is fully symmetric (pocket mouths, pocket directions, pocket widths and the cue-position grid are all mirror-symmetric), so the recomputed numbers equal the originals. The script reuses the stored features and recomputes them on a sample of mirrored boards each run (`--check-n`, default 200). It stops if any part changes by more than 1e-6.
- **Alternatives:** recompute features for all ~770k mirrored boards (same numbers, hours of CPU); random flips instead of all 4 (fine for a network, but trees gain nothing from it); K-fold CV for tuning (≈5x the time for little gain with 96k boards); sklearn's built-in early stopping (its random validation rows would leak, because the versions of one board would land on both sides).
- **Why:** photos can come either way up, and simulated breaks always put the pack at the foot, so the model must not learn the break end. The swap already helped (+0.01 corr on 4-game labels). A board-level split keeps the tuning honest. Scoring the clean set once keeps it a real test.
- **Result (2026-12-16, Spot c2d-highcpu-56, 7 min):** the mirror check passed (max change 1.1e-15 on 200 boards). All 24 settings landed within validation corr 0.141–0.146 (4-game labels). The winner: learning rate 0.03, 15 leaves, min leaf 400, L2 1. It hit the 1,500-round cap, so the final model has 1,765 rounds. Clean set, scored once: **corr +0.338 [0.282, 0.392], pick acc 62.0%** (8-version average); board as is +0.336 / 62.8%; hand-made +0.243 / 59.5%. That's no different from the untuned signal-test model (+0.341). Tuning and mirror augmentation add nothing measurable, so GBM on these features looks saturated at ~0.34 of a ~0.46 ceiling. The model is in `models/gbm_20261216_210618.pkl`, with the report and log in `reports/`. Mirror averaging still matters for photos taken either way up.
- **Tradeoff:** 8x the training rows (~770k), so a full grid run is slow on the Mac (rough guess 30–90 min; `--grid small` and `--no-tune` are quicker). With 1,000 clean boards the result has a ±0.06 range, so small gains from tuning may not be visible there.

### Clean test set: 1,000 fixed boards relabeled with 32 games per group
- **Decision:** before more model work, build a clean test set. `clean_test_set.py` draws 1,000 random fast-labeled boards (sample seed 12345) into `splits/clean_test_seeds.txt` (tracked in git, unlike `data/`, so every machine uses the same list; the script refuses to overwrite it). They get relabeled with `label_breaks.py --seeds splits/clean_test_seeds.txt --games 32`. These boards are always left out of training: `signal_test.py` drops them automatically, and `--clean DIR` scores the model against the 32-game labels.
- **Alternatives:** keep measuring against 4-game labels only; more 4-game boards; fewer boards with more games (e.g. 500 × 64); use the remaining unlabeled boards instead (none left: the fast run now covers all ~97.7k legal breaks).
- **Why:** with 4 games per group, binomial noise is ~0.124 of the 0.128 label variance, so the best correlation any model could show is only ~0.18–0.20, and the current model is at ~0.14. Improvements would barely show. At 32 games the noise drops ~8x and the ceiling rises to roughly 0.45–0.5, so model differences become visible. 1,000 boards gives a ±0.06 range on correlation.
- **Result (2026-12-16):** relabeled on a Spot c2d-highcpu-56 VM in 0.84 h (999 good boards, 1 error; VM and firewall rule deleted after). Against the 32-game labels (label sd 0.141, rough ceiling corr ~0.46): GBM raw positions corr +0.147, pick acc 54.6%; hand-made `diff` +0.243, 59.5%; GBM + score parts + swap **+0.341 [0.285, 0.394], 62.6%**; shuffled control −0.018, 49.0%. The model reaches roughly three quarters of the ceiling and beats the hand score, though the two 95% ranges overlap slightly on 1,000 boards. The "same boards' 4-game label" row (corr +0.41) is inflated because those 4 games are inside the 32; ignore it.
- **Tradeoff:** ~40 CPU-hours (≈ 4.5 h on the Mac with 9 workers; splits with `--part`). 1,000 boards are removed from training (~1%). Game seeds are `seed*100 + g`, so the first 4 of the 32 games repeat the fast-bot games for those boards; fine because they are never trained on, but the 32-game label is not fully independent of their 4-game label. The ceiling estimate treats games as independent coin flips; shared seeds across groups make the real noise smaller, so the true ceiling is somewhat higher.

### Add hand-made score parts as inputs, and solids↔stripes swap augmentation (boris: "do both")
- **Decision:** `signal_test.py --score-features` adds `eight_q`, `diff` and every per-group `sol_*` / `str_*` part of the hand-made score to the raw positions. `--swap-aug` adds a copy of each training board with balls 1–7 ↔ 9–15, `sol_*` ↔ `str_*`, and `diff` and the label negated; it also reports a symmetrized prediction `(f(x) − f(swap x)) / 2`.
- **Alternatives:** raw positions only (learns less than the hand score); geometric augmentation (mirror/rotate), not done yet because the score parts would have to be recomputed for each mirrored board.
- **Why:** trees can't derive shot geometry from raw x/y; the score parts hand it over. The swap is exact under our rack (one solid and one stripe in the back corners, rest random), so it doubles the data for free.
- **Result (seed 0, 18,013 held-out boards):** raw 0.068 / 52.7% → raw + swap 0.091 / 53.3% (sym 0.095 / 53.9%) → raw + score parts 0.135 / 55.0% → both 0.146 [0.132, 0.160] / 55.5%. Hand-made `diff` 0.099 / 54.1%; control 0.006 / 49.9%. Both together beat the hand-made score with non-overlapping 95% ranges.
- **Tradeoff:** the model now depends on the hand-made score code, so the vision pipeline has to run `layout_score.py` on each board before the model can be used. Gains are small in absolute terms because the 4-game labels are so noisy.

### Signal test before any real model: GBM on raw positions vs fast-bot labels
- **Decision:** `signal_test.py` trains one gradient-boosted regressor (scikit-learn `HistGradientBoostingRegressor`) on raw post-break positions (cue + balls 1–15 x/y, NaN if pocketed, plus a scratch flag) against the fast-bot label (`(wins_solids - wins_stripes) / 4`), on a random 80/20 split by board. It reports held-out correlation, rank correlation and pick accuracy (sign agreement on boards with label ≠ 0), next to the hand-made score's `diff` on the same boards and a control model trained on shuffled labels. Fast-bot labels only; the 2,000 slow-bot labels are not used.
- **Alternatives:** classify the sign of the label (drops the 27% ties); add the hand-made score features as inputs; symmetry augmentation; a set/graph network.
- **Why:** the labels are close to coin flips, so first check that any learnable signal exists, cheaply, before choosing features or models. Regression keeps the tie boards and the size of the win margin. Raw positions only, so a positive result can't come from the hand-made score.
- **Tradeoff:** raw per-ball x/y is a poor input for trees (no notion of geometry or of which balls matter), so a weak result here does not prove the signal is absent. Not yet decided, to bring to boris: feature set for the real baseline, regression vs classification target, and symmetry augmentation (mirror/rotate, and swap solids↔stripes with the label negated).
- **Result (2026-12-16, seed 0, 18,013 held-out boards):** GBM on raw positions corr +0.068 [+0.053, +0.082], pick acc 52.7%; hand-made `diff` corr +0.099 [+0.085, +0.114], 54.1%; shuffled-label control +0.003, 50.0%. So the labels carry learnable signal, but raw x/y alone learns less than the hand-made score.
- **For reference:** on all 89,969 fast-labeled boards the hand-made `diff` has correlation +0.095 and pick accuracy 54.2% with the label.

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

### Vision: near-overhead, full-table photos only (no angled shots for now)
- **Decision (2026-12-17):** keep the current warp-then-detect pipeline and the Colab-trained models. Photos must be taken nearly straight down with all 6 pockets in frame.
- **Alternatives:** support angled shots (~45°) with wider-angle renders plus a raw-photo ball detector that predicts each ball's cloth-contact point (about half a day of code, ~10k renders, two 2–4 h Colab runs).
- **Why:** on 300 held-out renders the current pipeline gets 263/300 photos fully right, 99.9% recall, median 9 mm position error. An angled real photo failed completely (no table found; balls smear when flattened). Overhead shots are easy enough to take.
- **Tradeoff:** less convenient to shoot; real-photo accuracy is still untested. Pocket precision (median 3.6 px) is the main error source; retraining the pose model at imgsz 1280 is the likely fix if needed.

### Vision: render settings matched to real photos
- **Decision (2026-12-18):** retrain on renders that look like boris's actual phone shots. Supersedes "near-overhead photos only". Tilt goes from 0-8° to 0-58°, plus portrait shots, a wider lens, his ball colors, a plain cue ball, ceiling-light glare and phone-photo noise. Flatten-then-detect stays. The 11 real photos are a test set, not training data.
- **Alternatives:** ask for strictly overhead photos; fine-tune on real photos right away.
- **Why:** on 11 real photos the pocket finder failed on all of them. The photos solve to about 28-55° tilt. With hand-marked pockets the ball detector found 145/145 balls but got only 97 groups right. The old renders had a spotted cue ball and pink/brown 4, 12, 7 and 15.
- **Tradeoff:** ball height now matters. A ball's center sits 2.9 cm above the cloth, so at these angles it lands about 19 mm off (median, 33 mm p90) on the flattened table, and about 0.6% of balls fall just outside it. This needs a height correction in the pipeline (not built yet).

### Vision: work on any 7 ft table, not just boris's
- **Decision (2026-12-19):** train on varied renders plus real photos. Renders randomize cloth, rail, casting, pocket and diamond colors, five ball sets, and three cue ball styles. Real images come from pix2pockets (CC BY 4.0, credit required). Scope: standard solids/stripes sets, 7 ft only, all six pockets in frame, tilt up to about 55 degrees.
- **Alternatives:** varied renders only; mostly real photos; also covering 8 and 9 ft tables.
- **Why:** renders are free and exactly labeled, and real photos cover what one 3D table model can't. The solids/stripes predictor is trained on 7 ft breaks, so other sizes would need new simulations anyway.
- **Tradeoff:** every render shares one table shape, so unusual rails or pockets may still fail. pix2pockets is mostly pro tournament footage and has no pocket labels. boris's 11 photos stay test-only; photos of other unseen tables are still needed for testing.

### Vision: drop double detections and correct for ball height
- **Decision (2026-12-19, boris: "Add both fixes"):** two steps after the ball detector, both taken from the pix2pockets paper. (1) `drop_doubles` in `pipeline.py`: if two detections are closer than 1.2 ball radii, keep the more confident one, whatever its group. (2) `ball_height.py`: work out the camera position from the photo-to-table warp and shift each ball back by the offset its 2.9 cm height causes. No retraining for either.
- **Alternatives:** the paper's height correction (slide between the box's center and top by camera angle); Ultralytics' overlap-based filter across groups; learning the offset by training on it.
- **Why:** two real balls can't be closer than two radii, so distance is a safer test than overlap. The camera geometry is exact, so the paper's approximation isn't needed. On the 400 varied renders (true pockets, current ball detector), median position error went from 18.9 to 2.2 mm and extra detections from 1503 to 883. On boris's 11 photos (hand-marked pockets) extras went from 94 to 50, right groups from 97 to 99, and all 145 balls were still found.
- **Tradeoff:** the correction is only as good as the pockets: with simulated pocket errors of 8 px the median is still 12 mm. It assumes an uncropped photo and a normal phone lens. On the old 100 straight-down renders, whose camera is 3.4-3.9 m up with a longer lens than a phone, error with predicted pockets rose slightly (8.7 to 9.6 mm). The filter dropped 6 of 5,578 found balls on the renders. Position accuracy on the real photos is unmeasured, since their true positions aren't known. Balls pushed just outside the flattened image (about 0.9%) are still missed.

### Vision: draw rail sights, lamp glare and cloth marks onto the renders
- **Decision (2026-12-19):** hide the table model's round sights and draw our own on the finished render: round or diamond-shaped, with varied size, color, spacing and distance from the cushion, and none on 8% of tables. Also draw lamp streaks with bright flecks and chips on the rail, and chalk flecks, scuffs and spots on the cloth.
- **Why:** a first test detector trained on the plain renders found nearly all sights on held-out renders, but on 11 real photos it also marked rail glare and cloth flecks, and adding the sights made the alignment worse when the pockets were only 4 px off.
- **Tradeoff:** these are painted on, not simulated, so they only approximate real varnish. The sights stay out of the pipeline until they beat pockets alone on real photos.

### Vision: second rail-sight test, 2026-12-19 (result, pipeline use not decided)
- **Detector:** retrained on 400 of the new renders (15 epochs). On 40 held-out renders it found 642 of 646 sights with 1 false one; the first detector gave 614 and 528 on the same renders. On 11 real photos, false sights on the cloth went from 37 to 0. Chalk cubes and some furniture still fool it.
- **The earlier real-photo comparison was unreliable:** it graded against hand-marked pockets. One table layout fits the sights in all 11 photos to about 1 px, while those pocket marks are off by about 5 px (median) and 13 px (90th percentile).
- **Fairer check:** hide half the sights in each real photo and predict them. Pockets only: 7.3 mm median, 15.5 mm p90. Pockets plus the other sights: 1.6 mm and 4.2 mm, better in 11 of 11 photos.
- **Limits:** one table, errors measured at the rail and not at the balls, and the sight layout was learned from the other 10 photos of the same table. On a new table it would have to be estimated from a single photo.

### Vision: 5 cm border around the flattened table
- **Decision (2026-12-19, boris: "Yes"):** the flattened table image keeps 5 cm past the cushion line on every side, in the training images and the pipeline (`BORDER` in `vision/geometry.py`). It is now 545x1041 px, was 495x991. Scale stays 500 px/m.
- **Alternatives:** keep cutting at the cushion line; a raw-photo ball detector that needs no flattening.
- **Why:** balls stand 2.9 cm above the cloth, so from an angle one against a rail lands past the cushion line. Over 5,000 simulated shots (73,106 balls) the share of balls with their center outside the image fell from 0.82% to 0.007%, and the share with a clipped box from 6.2% to 0.12%. Half-visible balls without a label also teach the detector to ignore the rail.
- **Tradeoff:** ball detectors trained before this saw tightly cut images, so they need retraining (already planned), and older `balls/` training sets must not be mixed with new ones. The detector now also sees cushions, pocket mouths and a little rail. Pocket and dot training images are unchanged.

### Vision: align the table with pockets plus rail sights
- **Decision (2026-12-19, boris approved):** `vision/dots.py` fits the camera to the six pockets and the detected rail sights together, and estimates where this table's sights sit (distance from the cushion, height, spacing) from the same photo. With fewer than 8 matched sights, or a fit that doesn't make sense, the pipeline uses the pockets alone as before.
- **Checked on:** 40 held-out renders with simulated pocket errors. Pockets 4 px off: worst table point 12 mm with pockets, 4 mm with sights. 10 px off: 32 mm and 8 mm. Never more than 1 mm worse than pockets alone, including with 15 false sights added.
- **Tradeoff:** a third model to train and run, at 1280 px, so it's slower. It assumes an uncropped photo.

### Vision: the 20,000 render set, made on a cloud VM
- **Decision (2026-12-19, boris approved):** render on a Google Cloud Spot VM (c2d-highcpu-56) instead of the Mac. A 10-image comparison gave the same labels and near-identical pictures.
- **Package:** `vision/colab/data3d_any.zip`, with photos shrunk from 1600 to 1280 px, the largest size any model trains at. Seeds are recorded (seed 100, chunks of 200), so the originals can be rendered again.
- **Result:** all 20,000 rendered (18,000 train, 2,000 val, every image labeled for pockets, sights and balls). The zip is 5.4 GB. The Spot VM was reclaimed once, after the render had finished.
- **Training settings:** 40 epochs for pockets and balls (was 80 on 5,000 images), 15 for sights. More images per epoch, so still about twice the training steps for the first two.

### Vision: train on Kaggle after Colab's free GPU time ran out
- **Decision (2026-12-29, boris chose Kaggle):** the three vision models train on Kaggle with `vision/kaggle/train_pool_vision.ipynb`, run from the command line by `vision/kaggle/kaggle.sh`. The data goes up once as a private dataset; the Colab progress in Drive (`runs_any`) goes up as a second one, and each model continues from the copy that got furthest.
- **Why Kaggle:** free, and a "Save & Run All" run keeps going with the Mac off, unlike Colab, which stopped when the Mac slept. Kaggle's docs (Dec 2026) give 12 hours per run, 20 GB of saved output in `/kaggle/working`, and a T4 or P100 GPU; the weekly GPU allowance is not on the docs page (forum posts say about 30 hours).
- **Limits handled:** Kaggle keeps nothing from a run that passes 12 hours, so the notebook stops starting epochs after about 11 hours and saves a resumable `last.pt`; `kaggle.sh fetch`, `progress`, `train` carry it on. Resuming points the checkpoint at the new data and output folders, since it holds Colab's paths. Tested on the Mac with a small copy of the data: a Colab-style checkpoint continued from epoch 3, and a forced early stop continued in a second run.
- **Tradeoff:** one T4 of the two Kaggle offers, and 4 CPU cores, so data loading may be slower than on Colab. Two GPUs would need multi-GPU training, which the early-stop check doesn't support. Each new run re-copies the 5.4 GB of data, a few minutes.


### Vision: on Kaggle, read the training images in place instead of copying them

**Decision (2026-12-30, boris approved):** The Kaggle notebook no longer copies the 20,000 images out of the read-only input folder. It copies only the label files and the yaml files to `/tmp`, and puts a link to each image there. The dot set links to the pocket images and keeps its own labels. Before it decides, the notebook measures how fast it can read 200 input images. Below 150 images per second it copies the images as before.

**Why:** The first Kaggle run used 82 minutes of its 12-hour limit to copy the images, before any training. Links take seconds. YOLO needs the labels and its label cache in a folder it can write, so the labels are still copied.

**Tradeoffs:** The models, labels and training settings do not change. Reads from the Kaggle input folder can be slower than from the local disk, and that could make each epoch slower. The speed check catches a very slow input folder, but not a small slowdown. Watch the epoch time in the first run.

**Also:** the first Kaggle run failed because the account had no verified phone number, so Kaggle gave it no GPU and no Internet. The notebook now stops in its first minutes when either one is missing.

### Predictor: 30-board test against boris's own picks
- **Decision (2026-12-30, boris: "Do the minimal work necessary"):** boris picked solids or stripes on 30 clean test boards from a PDF, without seeing the predictor's pick or the label. The mix was 10 clear boards (strong pick, label agrees, label gap of 6+ games of 32), 10 conflict boards (same label gap, predictor picks the other group) and 10 toss-ups (toss-up level, label gap of 2 games or less). Breaks with a scratch were left out, because their labels allow the cue ball anywhere.
- **Alternatives:** 30 random boards; a web page to enter the picks.
- **Tradeoff:** the mix gives more useful differences than random boards, but no fair overall agreement rate. 30 boards show examples, not percentages.
- **Result:** clear boards: boris agreed on 8 of 10 (7 of the 8 he was sure about). Conflict boards: 5 with the labels, 5 with the predictor. Toss-ups: 4 of 10 with the predictor, and he was sure on 5.
- **Reading:** no sign of a large systematic gap in the bot, but the test is too small to exclude one. boris was sure and the label clearly went the other way on boards 10, 13, 23 and 28 (seeds 53799, 32833, 40026, 58111). His reasons for these are not known yet. Labels are noisy too: the standard error of a 32-game label gap is about 12 points.
- **Files:** `data/board_test/` (boards.pdf, key.csv, picks.csv), on the Mac only.
- **Board 10, boris's reason (2026-12-31):** the 1 is a problem ball, and stripes can run out with combinations: draw off the 12, then the 10 into the 15, the same with the 9 and 13. The label bot plays no combinations. Small test on this board, 250 new games per group and bot: label bot 52.4% as solids and 44.0% as stripes; with the paused bank and combo option (branch `claude/project-thread-2b97l0`) 55.2% and 48.8%. The solids lead is 8 and 6 points, each with a standard error of 4.5, so the option did not clearly change it. The lead in the first 32 games was 34 points, so much of that label was luck. The option did play his combinations (10 into 15 made 10 of 10; 13 into 9 made 9 of 23), but in at most 33 of 250 games, because the bot does not plan position for a combination.
