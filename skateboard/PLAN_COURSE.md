# Course plan: long rides, slopes, reset, backward (steer v15, v16)

> **For agentic workers:** REQUIRED SUB-SKILL: use
> superpowers:subagent-driven-development to implement this plan task by task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

Written 2026-11-30 for Demo Day 2026-12-03. Sim only until a policy passes;
nothing here moves the robot. Robot-side changes are proposals that Ethan
applies himself.

**Goal:** Pupper stays on the board for a whole demo ride, can ride a gentle
ramp up and down, and is easy to restart after an e-stop.

**Architecture:** two new training tasks built on the steer task, both resumed
from steer v10 (the policy Ethan found best on the robot, 2026-11-30). `Long`
changes only what keeps the deck feet in place over long rides. `Slope` is
`Long` plus a per-env slope, modelled by tilting gravity, so the scene, the
observation layout and the exported contract do not change. The steer task
itself is untouched, so its results stay comparable. Docs and config fixes that
need no training land first.

**Tech stack:** mjlab (MuJoCo Warp), rsl_rl, Colab (training), `uv` on the Mac
(CPU evaluation only).

## What Ethan asked for and what each gets

| Ask (2026-11-30) | Answer in this plan |
| --- | --- |
| Falls off on long rides (feet creep along the deck, under 30 s on the robot) | Task 1 (ride-length guidance now), Tasks 2 to 5 (`Long`, steer v15) |
| A course with slopes, no ramp built yet | Tasks 3 to 6 (`Slope`, steer v16) and a ramp build sheet from the angles that pass |
| Easy reset after the gamepad e-stop | Task 1 (procedure now, plus a config-only "split hold" proposal) |
| v10 as the voice default | Task 1 |
| Backward gait | Task 7, a stretch run started only after v15 and v16 are training |
| Tight turns for an obstacle course | Not attempted: the board, not the policy, sets the turn radius |

## What the investigation found (steer v10, sim, 2026-11-30)

Full text, tables and file:line evidence: `FINDINGS.md` in the old session's
job folder (copied into `.superpowers/sdd/PLAN_COURSE/FINDINGS.md` in Task 1).

- **Long rides.** 60 s at 0.3 m/s, 16 boards, x3 drag: no resets, but the deck
  feet creep along the deck at up to 0.122 cm/s. The worst board is at 7.19 cm
  of the 8 cm limit at 60 s. Training episodes are 20 s, `board_creep` charges
  full cost only from 2 cm/s, and the policy cannot see the board. The robot
  falls in under 30 s, so the real creep is several times faster than sim's.
- **Slopes.** v10 as it is: 3 degrees up holds 0.25 to 0.27 of 0.3 m/s; 6
  degrees up stalls; 3 degrees down at 0.3 loses the board sideways after 6 to
  7 s; 3 degrees down at zero command holds. Per-env gravity works by replacing
  `wp_model.opt.gravity` with one vector per world and tilting the robot's
  `gravity_vec_w` to match.
- **Backward.** v10 at -0.2 m/s barely moves and loses the deck in about 3 s. A
  backward ride is a new push gait.
- **Reset.** Square already eases the legs to the split pose over 2 s and then
  fades the policy in over 2 s. Nothing holds the pose in between.

## Design

`Long` (task `Mjlab-SkateSplit-Steer-Long-Pupper-v3`), three changes:

1. Episodes of 40 s, not 20, so the state the robot falls from is trained.
2. `board_creep` at full cost from 0.5 cm/s, not 2. At 0.1 cm/s it then costs
   0.2 a step instead of 0.05.
3. Deck-foot grip drawn from 0.3 to 1.4, not 0.5 to 1.4. The robot creeps
   faster than sim, and lower grip tape friction is the simplest cause. This
   widens a range; it does not tune to one value.

`deck_feet_slide` stays at steer's -2 (v7 tried -20 and lost right carves).

`Slope` (task `Mjlab-SkateSplit-Steer-Slope-Pupper-v3`) is `Long` plus a
startup event that gives each env its own slope: pitch -5 to +5 degrees along
world x (positive is uphill for a board facing +x), a cross slope of up to 1
degree, and 30% of envs flat. Play configs are flat unless a tool pins a slope.

Gravity tilt models a uniform slope. It does not model the kink where a ramp
meets the floor, so the ramp sheet asks for feathered edges and a run-up.

## Pass bars (set before training)

All at 0.3 m/s unless stated, 16 boards, seeds 0 to 2, hard-floor ranges, the
exported `_max0.3_policy.json`.

Both policies:

| Bar | Check | v10 today |
| --- | --- | --- |
| L1 | 60 s ride, x3 drag: 0 resets, worst deck slide at most 4.0 cm | 0 resets, 7.19 cm (seed 0) |
| L2 | Ride audit: every row v10 passes still passes | `policies/split_steer_v10_audit.txt` |
| L3 | Gait report at stick 0, ±0.15, ±0.3, ±0.5: at least 22 of 23 runs pass | 22 of 23 |
| L4 | 25 s drift, mean size at most 35 cm | 29.0 cm |

Slope policy only (20 s rides, x3 drag):

| Bar | Slope, command | Pass |
| --- | --- | --- |
| S1 | +3 degrees, 0.3 | at least 0.27 m/s, 0 resets |
| S2 | +5 degrees, 0.3 | at least 0.20 m/s, at most 1 reset in 48 |
| S3 | -3 degrees, 0.3 | at most 0.40 m/s, 0 resets |
| S4 | -5 degrees, 0.15 | at most 0.35 m/s, at most 1 reset in 48 |
| S5 | -3 and -5 degrees, 0 (10 s) | within 0.05 m/s of still, 0 resets |

A policy that passes is exported as a hardware candidate. One that misses is
not exported unless Ethan asks for a provisional file. No bar is moved after
training.

## Global constraints

- Sim only. No robot motion. Nothing is written under
  `~/claude/cs123/pupper/pupper_gait_deploy` (read-only mirror).
- One simulation at a time on the Mac, one per shell call, always
  `FORCE_CPU=1 uv run ...`. Never bare `python`, never `make check`.
- 88 columns, 2-space indent, tests are plain functions.
- Before each commit: `uv run ruff format`, `uv run ruff check --fix`,
  `uv run ty check`, and the test files named in the task.
- Commits: `<type>: <description>`, authored by Ethan's git config as it is, no
  co-author or tool attribution lines.
- Public repo: no W&B entity name, keys, robot IP, passwords or home-directory
  paths in any committed file. Scan the diff before pushing.
- Push only with `git push team HEAD:main`. Never push to `origin`. No history
  rewrites.
- Train to the full iteration count. Keep carpet and floor ranges wide.
- The steer task (`Mjlab-SkateSplit-Steer-Pupper-v3`), the split ride, balance
  and the centred tasks do not change behaviour. Existing tests pass unchanged.
- SDD workspace: `.superpowers/sdd/PLAN_COURSE/` (git-ignored). Scratch files
  go there, never `/tmp`.

---

## Task 1: fixes that need no training (docs and voice default)

**Files:**
- Modify: `skateboard/HARDWARE_TEST.md` (the "Deploy" paragraph, about line 29)
- Modify: `skateboard/DEMO_PREP.md` (new sections)
- Modify: `gemini_pupper/skate/skate.yaml`, `gemini_pupper/skate/DEMO.md`,
  `gemini_pupper/robot/test_tools.py`
- Create: `.superpowers/sdd/PLAN_COURSE/FINDINGS.md` (copy, not committed)

- [ ] **Step 1:** copy the findings into the workspace:
  `mkdir -p .superpowers/sdd/PLAN_COURSE && cp ~/.claude/jobs/bc321137/tmp/course/FINDINGS.md .superpowers/sdd/PLAN_COURSE/`
- [ ] **Step 2:** in `HARDWARE_TEST.md` replace the wrong install command
  (`python3 download_policy.py --file <file> --output policies/test_policy.json`
  and `./deploy.sh`) with the one verified on the robot on 2026-11-30:

  ```
  cd ~/pupper_gait_deploy
  cp <file> policies/test_policy.json
  ./deploy.sh
  ```

  Say that `download_policy.py --file` is for W&B runs, and that the policy
  files are in `~/gemini_pupper/skate/policies/` on the robot after a
  `git pull`. Drop the sentence "The robot-side commands have not yet been run
  with a skate policy." Leave the `--validate-only` mentions alone.
- [ ] **Step 3:** add to `DEMO_PREP.md` a section "Ride length": by gamepad,
  ride at most 10 s at a time, then stick to zero and check the left feet; if
  they have moved more than about 2 cm along the deck, e-stop, lift and
  re-place. State why (feet creep toward the nose; the robot fell in under 30 s
  on 2026-11-30; sim shows the same creep, slower) and that voice already caps
  one command at 5 s and a queue at 10 s.
- [ ] **Step 4:** add to `DEMO_PREP.md` a section "Reset after an e-stop" with
  two parts, both taken from FINDINGS section 4:
  - *Today, no change:* options button releases the e-stop; hold Pupper in the
    air off the board, untangle roughly, press square; the legs reach the
    split pose at 2 s and the policy is fully on at 4 s, so place Pupper on the
    board inside the first 2 s.
  - *Proposal, not applied (needs Ethan and a TA's OK):* triangle as a "split
    hold". Give the exact four `neural_controller` parameters from FINDINGS
    (`init_kps` 5.5, `init_duration: 5.0`, `fade_in_duration: 1000000.0`,
    `model_path` the same `test_policy.json`), that it is edited in the
    robot's own `~/pupper_gait_deploy/config.yaml` and needs a relaunch, the
    flow (e-stop, hold Pupper, triangle, wait 5 s, place on the board, square),
    that triangle then no longer walks, and every risk FINDINGS lists.
- [ ] **Step 5:** voice default. In `gemini_pupper/skate/skate.yaml` set
  `policy: steer_v10`; update the three `tested:` strings (v6, v10 and v13 all
  ran by gamepad on the robot on 2026-11-30; Ethan judged v10 best; v10 fell
  off within 30 s on long rides). Update `gemini_pupper/robot/test_tools.py`
  where it checks that the repo's `skate.yaml` selects `steer_v6` and its file
  (about lines 1505 to 1507) to `steer_v10` and
  `policies/split_steer_v10_max0.3_policy.json`. Leave the synthetic specs in
  that file that use `steer_v6` as a made-up catalogue entry. Update
  `gemini_pupper/skate/DEMO.md` wherever it says v6 is the current default.
- [ ] **Step 6:** run the Gemini Pupper desk checks the way
  `gemini_pupper/skate/DEMO.md` says to and report the pass count (629 before
  this task).
- [ ] **Step 7:** commit: `docs: correct the deploy command, add ride length and reset; v10 as voice default`

## Task 2: the Long task

**Files:**
- Modify: `src/mjlab/tasks/pupper_skate/pupper_skate_split_env_cfg.py`
- Modify: `src/mjlab/tasks/pupper_skate/config/__init__.py`
- Modify: `skateboard/tools/make_notebook.py` (task list in the config cell and
  the task table), then regenerate `notebooks/CS123_Pupper_Skate.ipynb`
- Test: `tests/test_pupper_skate_split.py`, `tests/test_skate_notebook.py`

**Interfaces, produces:**
- `COURSE_EPISODE_LENGTH_S = 40.0`
- `COURSE_BOARD_CREEP_CAP = 0.005`
- `COURSE_DECK_FOOT_FRICTION_RANGE: tuple[float, float] = (0.3, 1.4)`
- `pupper_skate_split_course_env_cfg(play: bool = False, slope: bool = False) -> ManagerBasedRlEnvCfg`
- Task id `Mjlab-SkateSplit-Steer-Long-Pupper-v3`. The name keeps `-Steer-` so
  the notebook's reward table gives it steer's weights.

- [ ] **Step 1: failing tests** in `tests/test_pupper_skate_split.py`:

  ```python
  def test_course_long_changes_only_the_creep_settings():
    for play in (False, True):
      steer = pupper_skate_split_steer_env_cfg(play=play)
      long = pupper_skate_split_course_env_cfg(play=play)
      assert long.rewards["board_creep"].params["rate_cap"] == 0.005
      assert steer.rewards["board_creep"].params["rate_cap"] == BOARD_CREEP_CAP
      grip = long.events["deck_foot_friction"].params["ranges"]
      assert grip == (0.3, 1.4)
      assert steer.events["deck_foot_friction"].params["ranges"] == (0.5, 1.4)
      assert "slope_gravity" not in long.events
      assert set(long.rewards) == set(steer.rewards)
      for name, term in steer.rewards.items():
        assert long.rewards[name].weight == term.weight
      assert set(long.terminations) == set(steer.terminations)
    assert pupper_skate_split_course_env_cfg().episode_length_s == 40.0
    assert pupper_skate_split_steer_env_cfg().episode_length_s == 20.0
    # Play keeps the base play config's unlimited episodes.
    assert (
      pupper_skate_split_course_env_cfg(play=True).episode_length_s
      == pupper_skate_split_steer_env_cfg(play=True).episode_length_s
    )


  def test_course_tasks_are_registered():
    from mjlab.tasks.registry import list_tasks

    assert "Mjlab-SkateSplit-Steer-Long-Pupper-v3" in list_tasks()
  ```

  Use the registry accessor the other tests in this file already use if it is
  not `list_tasks`; keep imports at the top of the file as the repo style asks.
- [ ] **Step 2:** run `FORCE_CPU=1 uv run pytest tests/test_pupper_skate_split.py -k course -x`; expect an ImportError.
- [ ] **Step 3: implement.** Add the three constants after
  `STEER_DECK_FEET_SLIDE_WEIGHT`, with a comment giving the reason for each
  (the Design section above and the 60 s numbers). Add after the steer config:

  ```python
  def pupper_skate_split_course_env_cfg(
    play: bool = False, slope: bool = False
  ) -> ManagerBasedRlEnvCfg:
    """The steer task for long rides, and with ``slope`` for ramps."""
    cfg = pupper_skate_split_steer_env_cfg(play=play)
    if not play:
      cfg.episode_length_s = COURSE_EPISODE_LENGTH_S
    creep = cfg.rewards["board_creep"]
    creep.params = {**creep.params, "rate_cap": COURSE_BOARD_CREEP_CAP}
    grip = cfg.events["deck_foot_friction"]
    grip.params = {**grip.params, "ranges": COURSE_DECK_FOOT_FRICTION_RANGE}
    return cfg
  ```

  (`slope` is used in Task 3.) Register the task in `config/__init__.py` next
  to the steer task, same `rl_cfg` and `runner_cls`.
- [ ] **Step 4:** in `make_notebook.py` add the Long line to the "Pick one"
  comment and the task table; regenerate the notebook with the command at the
  top of `make_notebook.py`; update `tests/test_skate_notebook.py` if it pins
  the task list.
- [ ] **Step 5:** run `FORCE_CPU=1 uv run pytest tests/test_pupper_skate_split.py tests/test_skate_notebook.py`; all pass.
- [ ] **Step 6:** commit: `feat: add the steer Long task for long rides`

## Task 3: the slope event and the Slope task

**Files:**
- Modify: `src/mjlab/tasks/pupper_skate/mdp/events.py` (new `slope_gravity`),
  `src/mjlab/tasks/pupper_skate/mdp/__init__.py` (export it)
- Modify: `src/mjlab/tasks/pupper_skate/pupper_skate_split_env_cfg.py`,
  `src/mjlab/tasks/pupper_skate/config/__init__.py`,
  `skateboard/tools/make_notebook.py` and the regenerated notebook
- Test: `tests/test_pupper_skate_split.py`

**Interfaces, produces:**
- `mdp.slope_gravity(env, env_ids, pitch_range_deg: tuple[float, float], cross_range_deg: tuple[float, float] = (0.0, 0.0), flat_share: float = 0.0, asset_cfg: SceneEntityCfg = _ROBOT) -> None`,
  a `mode="startup"` event. It also sets `env.skate_slope_pitch_rad`, a
  `(num_envs,)` tensor, for tools.
- `COURSE_SLOPE_PITCH_RANGE_DEG = (-5.0, 5.0)`,
  `COURSE_SLOPE_CROSS_RANGE_DEG = (-1.0, 1.0)`, `COURSE_SLOPE_FLAT_SHARE = 0.3`
- Task id `Mjlab-SkateSplit-Steer-Slope-Pupper-v3` =
  `pupper_skate_split_course_env_cfg(slope=True)`.

Reference: the working scratch probe
`.superpowers/sdd/PLAN_COURSE/slope_probe.py` (copy it from
`~/.claude/jobs/bc321137/tmp/course/slope_probe.py`).

- [ ] **Step 1: failing tests.** Build envs the way the existing steer tests in
  this file do (find the helper they use to make a small play env).

  ```python
  def test_slope_gravity_tilts_gravity_per_env():
    # Pinned +5 degrees: gravity pulls along -x in every world, and the
    # robot's own gravity vector matches; the board's does not move.
    env = _course_env(pitch=(5.0, 5.0))
    g = env.sim.wp_model.opt.gravity.numpy()
    assert g.shape == (env.num_envs, 3)
    np.testing.assert_allclose(g[:, 0], -9.81 * math.sin(math.radians(5)), atol=1e-4)
    np.testing.assert_allclose(g[:, 2], -9.81 * math.cos(math.radians(5)), atol=1e-4)
    unit = env.scene["robot"].data.gravity_vec_w.cpu().numpy()
    np.testing.assert_allclose(unit, g / 9.81, atol=1e-5)
    board = env.scene["board"].data.gravity_vec_w.cpu().numpy()
    np.testing.assert_allclose(board, [[0.0, 0.0, -1.0]] * env.num_envs)
    env.close()


  def test_slope_gravity_flat_share_and_zero_range_are_flat():
    for kwargs in ({"pitch": (0.0, 0.0)}, {"pitch": (5.0, 5.0), "flat_share": 1.0}):
      env = _course_env(**kwargs)
      g = env.sim.wp_model.opt.gravity.numpy()
      np.testing.assert_allclose(g, [[0.0, 0.0, -9.81]] * env.num_envs, atol=1e-5)
      env.close()


  def test_a_free_board_rolls_downhill():
    # Zero actions for 1 s: on +5 degrees the board rolls back (-x), on -5
    # forward. Wheel drag pinned at nominal so the board is free to roll.
    speeds = {}
    for deg in (5.0, -5.0):
      env = _course_env(pitch=(deg, deg), free_board=True)
      for _ in range(50):
        env.step(torch.zeros(env.num_envs, 12, device=env.device))
      speeds[deg] = env.scene["board"].data.root_link_lin_vel_w[:, 0].mean().item()
      env.close()
    assert speeds[5.0] < speeds[-5.0]


  def test_course_slope_task_draws_slopes_only_in_training():
    train = pupper_skate_split_course_env_cfg(slope=True)
    term = train.events["slope_gravity"]
    assert term.mode == "startup"
    assert term.params["pitch_range_deg"] == (-5.0, 5.0)
    assert term.params["cross_range_deg"] == (-1.0, 1.0)
    assert term.params["flat_share"] == 0.3
    play = pupper_skate_split_course_env_cfg(play=True, slope=True)
    assert play.events["slope_gravity"].params["pitch_range_deg"] == (0.0, 0.0)
    assert play.events["slope_gravity"].params["cross_range_deg"] == (0.0, 0.0)
  ```

  `_course_env(pitch, flat_share=0.0, free_board=False)` is a helper you
  write: a 4-env play config of the Slope task with the event's params
  replaced, built on `get_test_device()`. If the feet hold the board in the
  third test so the sign is not clear, compare instead the board's speed
  against a flat env's over the same steps; say which you used.
- [ ] **Step 2:** run them; expect failures on the missing names.
- [ ] **Step 3: implement the event** in `mdp/events.py`:

  ```python
  def slope_gravity(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    pitch_range_deg: tuple[float, float],
    cross_range_deg: tuple[float, float] = (0.0, 0.0),
    flat_share: float = 0.0,
    asset_cfg: SceneEntityCfg = _ROBOT,
  ) -> None:
    """Give each env its own uniform slope by tilting gravity. Startup only.

    A pitch of +p degrees is uphill for a board facing world +x: gravity
    gains a -x part of g sin(p). The cross slope tilts it along y. A
    ``flat_share`` of envs stay flat. The robot's gravity vector is tilted
    to match, so its projected gravity reads what the IMU reads on a ramp.
    The board's stays at the floor normal, so board terms still measure
    against the floor. MuJoCo Warp reads ``opt.gravity`` per world, so the
    model's one vector is replaced by one per env and the graph rebuilt.
    """
    del env_ids  # Every env, once.
    n, device = env.num_envs, env.device
    pitch = torch.deg2rad(sample_uniform(*pitch_range_deg, (n,), device))
    cross = torch.deg2rad(sample_uniform(*cross_range_deg, (n,), device))
    flat = torch.rand(n, device=device) < flat_share
    pitch[flat], cross[flat] = 0.0, 0.0
    x, y = -torch.sin(pitch), torch.sin(cross)
    unit = torch.stack([x, y, -torch.sqrt(1.0 - x * x - y * y)], dim=1)
    size = float(np.linalg.norm(env.sim.mj_model.opt.gravity))
    old = env.sim.wp_model.opt.gravity
    env.sim.wp_model.opt.gravity = wp.array(
      (unit * size).cpu().numpy().astype(np.float32),
      dtype=wp.vec3,
      device=old.device,
    )
    env.sim.model.clear_cache()
    env.sim.create_graph()
    robot: Entity = env.scene[asset_cfg.name]
    robot.data.gravity_vec_w[:] = unit
    env.skate_slope_pitch_rad = pitch
  ```

  Add `import numpy as np` and `import warp as wp`. The rebuild calls
  (`clear_cache`, `create_graph`) are the ones the probe used after the env
  was built; check in `src/mjlab/sim/sim.py` and the event manager what is
  right inside a startup event, and whether anything rewrites
  `gravity_vec_w` or `opt.gravity` afterwards (a reset, `apply_wp_opt`). The
  tests decide. If the ty checker objects to the new env attribute, keep the
  pitch in `env.extras` or a module-level dict keyed by `id(env)` and say so.
- [ ] **Step 4: config.** Add the three slope constants with a comment (FINDINGS
  section 2: v10 holds 3 degrees up, stalls at 6; 5 is the top of what one run
  might reach; the cross slope is the sideways part a board placed off the
  fall line sees). In `pupper_skate_split_course_env_cfg`, before `return`:

  ```python
    if slope:
      cfg.events["slope_gravity"] = EventTermCfg(
        mode="startup",
        func=mdp.slope_gravity,
        params={
          "pitch_range_deg": (0.0, 0.0) if play else COURSE_SLOPE_PITCH_RANGE_DEG,
          "cross_range_deg": (0.0, 0.0) if play else COURSE_SLOPE_CROSS_RANGE_DEG,
          "flat_share": COURSE_SLOPE_FLAT_SHARE,
        },
      )
  ```

  Register `Mjlab-SkateSplit-Steer-Slope-Pupper-v3`; add it to the notebook's
  task list and table; regenerate the notebook.
- [ ] **Step 5:** check every reward, termination and observation the Slope
  task uses for a hidden "gravity is world -z" or "the floor is level"
  assumption that tilted gravity breaks (FINDINGS names `fell_over`, `tilt`,
  `board_tipped`, `base_too_low`). Report each term and whether it is right on
  a slope; fix only what is wrong, with a test.
- [ ] **Step 6:** run `FORCE_CPU=1 uv run pytest tests/test_pupper_skate_split.py tests/test_skate_notebook.py`; all pass, including every test that was there before.
- [ ] **Step 7:** commit: `feat: add the steer Slope task with per-env slopes`

## Task 4: tools that read slide and ride a slope

**Files:**
- Modify: `skateboard/tools/timed_ride.py`
- Test: `tests/test_skate_timed_ride.py`

**Interfaces, produces:** `timed_ride.py` gains
- `--slope-deg X`: every env on a pitch of X degrees (cross slope 0), by adding
  the `slope_gravity` event to the env config in `configure`; `slope_deg` in
  the output (null without it).
- Output fields `slide_cm_mean`, `slide_cm_abs_max` (the deck feet's fore-aft
  slide at the end of the ride, from
  `mjlab.tasks.pupper_skate.mdp.terminations.board_slide(raw)`, over the kept
  envs), and `ride_m_per_s_end` (mean board speed along its heading over the
  last 2 s of the ride, which is what the slope bars read; `m_per_s` is the
  whole-ride mean and includes the push-off).
- `--coast-s 0` must work.

- [ ] **Step 1: failing tests** for a pure helper
  `slide_stats(slide_cm: np.ndarray, keep: np.ndarray) -> dict` (mean and
  largest size over kept envs; raises `ValueError` if none kept) and for
  `configure_slope(env_cfg, slope_deg)` adding an event with
  `pitch_range_deg == (X, X)`, `cross_range_deg == (0.0, 0.0)`,
  `flat_share == 0.0`, and adding nothing for `None`. Write them in the style
  of the existing tests in that file.
- [ ] **Step 2:** run `FORCE_CPU=1 uv run pytest tests/test_skate_timed_ride.py`; the new tests fail.
- [ ] **Step 3:** implement; update the module docstring.
- [ ] **Step 4:** run the test file; all pass. Then one real run as a smoke
  check (about 3 minutes):
  `FORCE_CPU=1 uv run python skateboard/tools/timed_ride.py skateboard/policies/split_steer_v10_max0.3_policy.json --ride-s 20 --coast-s 0 --wheel-drag 3 --envs 4 --slope-deg 3`
  Expected: `ride_m_per_s_end` near 0.25 to 0.27 and 0 resets (FINDINGS: 0.248
  to 0.269). Report the JSON line.
- [ ] **Step 5:** commit: `feat: timed ride reads deck slide and rides a slope`

## Task 5: train v15 (Long) and v16 (Slope) (controller, Colab)

- [ ] Final check of the branch: full test files of Tasks 2 to 4 pass; diff
  scanned for secrets and home paths; `git push team HEAD:main`.
- [ ] v10 baselines for the bars it has no number for yet, one sim at a time:
  L1 on seeds 1 and 2, and S1 to S5 on seed 0. Record in the Results section.
- [ ] Colab, Pro account (`authuser=1`), L4 preferred, never a CPU runtime.
  Config cell: `TASK` the Long task, `ITERATIONS = 3000`, `RESUME_FROM` v10's
  run path (run `74jsd4gb`; entity from the old job folder's
  `resume_path.txt`, typed into the notebook only). Run all. Tell Ethan.
- [ ] If a second GPU runtime is granted, start v16 the same way in a second
  tab with the Slope task. If not, v16 starts when v15 ends.
- [ ] Watch at 5, 10 and 15 minutes (crash state, episode length, task reward
  terms, terminations), then every 30 minutes. For v16 the first check also
  confirms the slope reached the GPU: episode length and
  `Episode_Reward/track_board_velocity` should start below the Long run's.
- [ ] When each ends: run id into `skateboard/policies/README.md`, download the
  final `model_<N>.pt` and `policy.json` from W&B into the workspace,
  disconnect and delete the runtime, close the tab.

## Task 6: evaluate, decide, write up (controller)

- [ ] For each policy run the bars above, one sim at a time: L1 (three seeds),
  L2 (`ride_audit.py`), L3 (`gait_report.py`, the 23 runs of
  `policies/split_steer_v10_gait.txt`), L4 (25 s `timed_ride.py`), and for v16
  S1 to S5 with `--slope-deg`. Check per-board worst cases, not only means.
- [ ] Add a "Results" section here with the tables, v10 beside each.
- [ ] Pass: copy `split_steer_v15_*` / `split_steer_v16_*` (capped json,
  checkpoint, audit and gait text) into `skateboard/policies/`, add README
  rows, add the policies to `gemini_pupper/skate/skate.yaml` as "sim only", and
  write the hardware order in `HARDWARE_TEST.md`. Miss: no export; say what
  missed and ask Ethan.
- [ ] Ramp build sheet in `DEMO_PREP.md` from the angles that passed: angle,
  at least 40 cm wide (the right feet ride on it too), feathered edges (a 6 to
  12 mm lip stops a 29 mm wheel), at least 1 m of flat run-up and run-out,
  segments under 5 s, a spotter or stop block at the low end (the e-stop makes
  the legs limp and the board has no brake), and that the kink between floor
  and ramp was never simulated.
- [ ] Ethan's layout (asked 2026-11-30): up ramp, then straight back down,
  with no stop block. The sheet gives this as a hump: up ramp, a flat top at
  least 60 cm long (longer than the 36.5 cm wheelbase, so the board is never
  on two slopes at the crest and the down ramp starts from a steady ride),
  down ramp at most 1 m long, then at least 2 m of flat carpet as the run-out
  in place of the block. It is allowed only at angles where S3 to S5 pass
  (the policy holds its speed and can stand still on the way down). A person
  still stands at the bottom: after an e-stop the legs go limp and a free
  board leaves a 1 m ramp at about 1 m/s at 3 degrees.
- [ ] Final whole-branch review, one fix wave, push.

## Task 7 (stretch): a backward policy

Started 2026-11-30 once v15 and v16 were training. It is a separate policy on
its own file, so v10's forward ride is not touched. Backward only, straight
only: no carves (the turn direction flips when rolling backward).

**Files:**
- Modify: `src/mjlab/tasks/pupper_skate/pupper_skate_split_env_cfg.py`,
  `src/mjlab/tasks/pupper_skate/config/__init__.py`,
  `src/mjlab/tasks/pupper_skate/mdp/rewards.py`,
  `skateboard/tools/make_notebook.py` and the regenerated notebook
- Test: `tests/test_pupper_skate_split.py`, `tests/test_skate_notebook.py`

**Interfaces, produces:**
- `BACK_SPEED_RANGE: tuple[float, float] = (-0.3, 0.0)`
- `pupper_skate_split_back_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg`,
  built on `pupper_skate_split_steer_env_cfg` (the task v10 was trained on, so
  only the direction changes).
- Task id `Mjlab-SkateSplit-Steer-Back-Pupper-v3` (`-Steer-` keeps the
  notebook's steer weights).

**What the Back config changes (and nothing else):**
- `twist.ranges.lin_vel_x = BACK_SPEED_RANGE`.
- No carves: every env rides straight (`rel_straight_envs = 1.0`,
  `carve_range` left as it is). The yaw range (`ang_vel_z`) becomes
  `(-STEER_HEADING_HOLD_CLIP, STEER_HEADING_HOLD_CLIP)` so the exported `wz`
  clip admits only the heading hold's correction.
- The exported `command_clip` for `vx` must come out as `[-0.3, 0.0]` (see
  `command_clip_from_env` in `src/mjlab/tasks/pupper/export.py`; check how it
  treats a range whose top is 0 and whose bottom is negative, and fix it there
  only if it would export something else, without changing what any existing
  task exports).

**Reward gates that read the forward speed command** (FINDINGS section 3 lists
them with old line numbers; find each by name): `push_stride`'s
`command_threshold`, the clamp in `stance_target`, the straight branch of
`track_board_yaw_rate` (`straight_min_speed`), and `board_heading_hold`'s
`min_speed`. Each compares the signed speed command (dim 0) with a positive
threshold, so a backward command never passes. Change each to compare the
command's absolute value. For every command at or above 0 the result must be
bit-for-bit what it was, so no existing task changes. `track_board_velocity`
is already symmetric; do not touch it. The steer command's
`yaw_min_speed` gate zeroes the carve under a positive speed; with every env
straight it has nothing to zero, so leave it.

- [ ] **Step 1: failing tests.**
  - Config: the Back task's `lin_vel_x` is `(-0.3, 0.0)`; `rel_straight_envs`
    is 1.0; `ang_vel_z` is `(-0.1, 0.1)`; its reward names, weights and
    terminations equal the steer task's; the steer, Long and Slope configs are
    unchanged; the task id is registered; the notebook offers it and gives it
    the steer weights.
  - Command: in a small Back env, after a resample every env's yaw command
    before the heading hold is 0 and every speed command is in [-0.3, 0].
  - Gates: for each of the four changed functions, a test that a command of
    -0.2 m/s now passes the gate where +0.2 does (same output for mirrored
    inputs where the function is otherwise symmetric, or simply non-zero where
    it was zero), and a test that for commands 0.0, 0.05, 0.2 and 0.3 the
    output equals the old expression's (compute the old expression in the
    test).
  - Export: exporting from a Back env gives `command_clip["vx"] == [-0.3, 0.0]`
    (use the export helper the existing steer export test uses).
- [ ] **Step 2:** run the new tests; they fail on the missing names.
- [ ] **Step 3:** implement; register the task; add it to the notebook's task
  list and table; regenerate the notebook.
- [ ] **Step 4:** check that `skateboard/tools/timed_ride.py --task
  Mjlab-SkateSplit-Steer-Back-Pupper-v3 --speed -0.2` runs (a 4-env, 5 s smoke
  ride with the v10 policy; v10 is expected to barely move and may reset: the
  point is that the tool and `fix_speed` accept a negative speed). Fix the
  tools only if they refuse it. Report the JSON line.
- [ ] **Step 5:** run `FORCE_CPU=1 uv run pytest tests/test_pupper_skate_split.py tests/test_skate_notebook.py tests/test_skate_timed_ride.py tests/test_skate_policy_loader.py`; all pass.
- [ ] **Step 6:** commit: `feat: add the steer Back task for a backward ride`

**Training (controller):** resume from v10 (`74jsd4gb`), 3000 iterations, on
the first Colab GPU that frees up. At about 1500 iterations download the
newest checkpoint and ride it at -0.2 m/s for 20 s: if the board is not moving
backward at 0.1 m/s or more, stop the run and report.

**Pass bar (set before training):** 16 boards, seeds 0 to 2, x3 drag, 20 s at
-0.2 m/s: end speed at or below -0.15 m/s and at most 1 reset in 48; 10 s at 0
command: 0 resets. A pass is exported as `split_back_v1_*` with `vx` clipped
to [-0.3, 0]; on the robot it is its own `test_policy.json`, never mixed with
the forward policy in one ride.

## Task 8: charge the unloaded deck foot (steer v17, "Grip")

Added 2026-11-30 after the mid-run checks (see the ledger): the Long run at
60% was worse than v10 on the 60 s ride, and every uphill fall of the Slope
run at 62% is `board_slid`, late in the ride. Both are the deck-foot creep.
Charging the creep rate harder did not help, because the policy cannot sense
where it stands along the deck. This task charges the cause instead. The
config comments record the mechanism (steer v6): when one right foot pushes
alone, the deck foot on the same end drops to 1 to 2 N and scuffs about 5 mm,
and about 1 mm of that stays each stride. A foot that keeps its load does not
scuff.

**Files:**
- Modify: `src/mjlab/tasks/pupper_skate/mdp/rewards.py` (new term),
  `src/mjlab/tasks/pupper_skate/mdp/__init__.py` if terms are exported there
- Modify: `src/mjlab/tasks/pupper_skate/pupper_skate_split_env_cfg.py`,
  `src/mjlab/tasks/pupper_skate/config/__init__.py`,
  `skateboard/tools/make_notebook.py` and the regenerated notebook
- Test: `tests/test_pupper_skate_split.py`, `tests/test_skate_notebook.py`

**Interfaces, produces:**
- `mdp.deck_foot_unloaded(env, sensor_name: str, min_load: float) -> torch.Tensor`:
  per env, the sum over the deck feet of
  `clamp((min_load - normal_force) / min_load, 0, 1)`, so 0 when both deck
  feet carry at least `min_load` newtons and 2 when both are in the air. Use
  the deck feet's existing contact sensor (the one `feet_on_deck` reads) and
  its normal force against the deck; if that sensor does not expose a force,
  add the field to it rather than a second sensor.
- `DECK_FOOT_MIN_LOAD = 4.0` (N) and `DECK_FOOT_UNLOADED_WEIGHT = -2.0`.
- `pupper_skate_split_grip_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg`
  = `pupper_skate_split_course_env_cfg(play, slope=True)` plus the reward
  term `deck_foot_unloaded` at `DECK_FOOT_UNLOADED_WEIGHT`.
- Task id `Mjlab-SkateSplit-Steer-Grip-Pupper-v3`.
- The notebook's reward table must give the Grip task
  `deck_foot_unloaded: -2.0` and must not add the term to any other task
  (the table sets weights by name, so a weight listed for every steer task
  would be wrong; follow how the table already branches on the task name).

- [ ] **Step 1: failing tests.**
  - The term: with hand-set forces (patch or stub the sensor data the way the
    existing reward tests in this file do) both feet at or above 4 N give 0;
    one at 2 N gives 0.5; one at 0 N and one at 8 N give 1.0; both at 0 give
    2.0.
  - Config: the Grip task has the term at -2.0 with `min_load` 4.0; every
    other reward, termination and event equals the Slope task's (training
    and play); steer, Long, Slope and Back configs do not have the term; the
    task id is registered; the notebook offers it and its weight table gives
    the Grip task -2.0 for the term and leaves the other tasks' tables as
    they were.
- [ ] **Step 2:** run the new tests; they fail on the missing names.
- [ ] **Step 3:** implement; register; notebook; regenerate.
- [ ] **Step 4: calibrate on v10** (one 16-env, 30 s play rollout on the steer
  task at 0.3 m/s, x3 drag, seed 0, with a scratch script in the workspace,
  not committed): report for each deck foot the 5th, 25th and 50th percentile
  of its normal force while riding, the share of steps under 4 N, and the
  mean of `deck_foot_unloaded` per step. Also report, per env, that mean
  beside the env's fore-aft creep rate (cm/s, from `board_slide` at the start
  and end) and their correlation across the 16 envs. If the mean penalty at
  weight -2.0 is outside 0.05 to 0.5 per step, change `DECK_FOOT_MIN_LOAD`
  (not the weight) to the round value that brings it inside, update the
  tests, and say so.
- [ ] **Step 5:** run `FORCE_CPU=1 uv run pytest tests/test_pupper_skate_split.py tests/test_skate_notebook.py`; all pass.
- [ ] **Step 6:** commit: `feat: add the steer Grip task that charges an unloaded deck foot`

**Training (controller):** resume from the Slope run (`eltxeogh`), 2000
iterations, in the slot that run frees. Check a checkpoint at about 500 and
1000 iterations against v10 and the Slope run on: the 60 s flat ride (worst
slide, resets), 20 s at +3 and -3 degrees. Stop and change it if the 60 s
slide is not below the Slope run's by 500 iterations.

## Task 9: make the Back task move (Back v2)

Added 2026-11-30. The first Back run (W&B run `vb7uifr2`) was stopped at 25
minutes: `push_stride` 0, no terminations, full-length episodes. The policy
stood still, because under commands between -0.3 and 0 m/s standing already
earns most of `track_board_velocity`, and nothing pays a first slow push.

**Files:**
- Modify: `src/mjlab/tasks/pupper_skate/mdp/rewards.py` (`board_progress`),
  `src/mjlab/tasks/pupper_skate/pupper_skate_split_env_cfg.py`,
  `skateboard/tools/make_notebook.py` and the regenerated notebook
- Test: `tests/test_pupper_skate_split.py`, `tests/test_pupper_skate.py` (the
  centred ride uses `board_progress`), `tests/test_skate_notebook.py`

**Changes:**
- `BACK_SPEED_RANGE` becomes `(-0.3, -0.1)`: every riding env is asked for at
  least 0.1 m/s backward. The steer task's standing share
  (`rel_standing_envs`) is kept, so standing on a zero command is still
  trained. The exported `command_clip["vx"]` must stay `[-0.3, 0.0]`, so the
  operator can still ask for a stop: check what `command_clip_from_env`
  exports for this range with a standing share, and set the clip for the
  Back task explicitly where the export reads it if it would come out as
  `[-0.3, -0.1]`. Do not change what any other task exports.
- `board_progress` becomes direction-aware: active when the command's size is
  above `command_threshold`; the share is `board_vx / command`, clamped to
  0 to 1, so rolling the commanded way pays whichever way that is and rolling
  the other way pays nothing. For every command above the threshold and
  positive, the result must be bit-for-bit what it was (the centred ride
  trains with this term).
- The Back config gains `board_progress` with `command_name="twist"`,
  `command_threshold=0.05`, at weight `BACK_BOARD_PROGRESS_WEIGHT = 4.0` (the
  centred ride's weight, where the same term got the first push started).
  No other task gains it. The notebook's weight table gives the Back task
  4.0 for it and leaves every other task's table as it was.

- [ ] **Step 1: failing tests.** `board_progress`: a command of -0.2 with the
  board at -0.1 m/s pays 0.5, at -0.3 pays 1.0, at +0.1 pays 0; a command of
  +0.2 with the board at +0.1, +0.3 and -0.1 pays exactly what the old
  expression pays (compute it in the test); commands of 0.0 and 0.04 pay 0.
  Config: range `(-0.3, -0.1)`; the term's weight and params on the Back
  task; steer, Long, Slope and Grip (if present) do not have the term; the
  Back export's `vx` clip is `[-0.3, 0.0]`; the notebook table.
- [ ] **Step 2:** run them; they fail.
- [ ] **Step 3:** implement; regenerate the notebook.
- [ ] **Step 4:** run `FORCE_CPU=1 uv run pytest tests/test_pupper_skate_split.py tests/test_pupper_skate.py tests/test_skate_notebook.py`; all pass.
- [ ] **Step 5:** commit: `fix: make the Back task pay for moving backward`

**Training (controller):** resume from v10 (`74jsd4gb`), 3000 iterations.
Checks at 10, 20 and 30 minutes on W&B: `push_stride` must be above zero and
`board_progress` rising by 30 minutes, or the run is stopped and changed
again. Pass bar unchanged (Task 7).

## Task 10: slope without the Long changes ("Ramp")

Added 2026-12-01 from the final evaluation of the Slope run (v16, W&B run
`eltxeogh`, checkpoint 34995; 16 boards, x3 drag):

| Check | v16 | v10 |
| --- | --- | --- |
| 60 s flat ride, resets (seeds 0, 1, 2) | 9, 10, 6 | 0, 2, 1 |
| 20 s at +3 / -3 degrees, resets | 2 / 0 | 2 / 14 |
| 6 s at +3, +4, -3, -4 degrees, resets | 0, 0, 0, 0 | not run |
| 20 s at -5 degrees and 0.15 m/s | 0 resets, 0.153 m/s | 14 resets, 0.41 m/s |

The slope training taught the downhill ride and the short ramp, but the policy
is far worse than v10 on a long flat ride. The Long run (the same three
changes without the slope) was also worse than v10 there at 60%. So the Long
changes (40 s episodes, `board_creep` cap 0.005, deck-foot grip from 0.3) are
the suspect, and the Slope task carried them. This task trains the slope
alone, on v10's own settings.

**Files:**
- Modify: `src/mjlab/tasks/pupper_skate/pupper_skate_split_env_cfg.py`,
  `src/mjlab/tasks/pupper_skate/config/__init__.py`,
  `skateboard/tools/make_notebook.py` and the regenerated notebook
- Test: `tests/test_pupper_skate_split.py`, `tests/test_skate_notebook.py`

**Interfaces, produces:**
- `RAMP_SLOPE_PITCH_RANGE_DEG = (-4.0, 4.0)` (v16 stalls at +5; a ramp is
  built to at most 3 degrees, so 4 is the margin).
- `pupper_skate_split_ramp_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg`:
  the steer config (`pupper_skate_split_steer_env_cfg`) plus exactly the two
  slope pieces the Slope task adds on top of Long: the `slope_gravity`
  startup event (pitch `RAMP_SLOPE_PITCH_RANGE_DEG`, cross
  `COURSE_SLOPE_CROSS_RANGE_DEG`, flat share `COURSE_SLOPE_FLAT_SHARE`; in
  play both ranges `(0.0, 0.0)`) and the `tilt` reward measured against the
  floor (`against_floor=True`), written the same way the Slope task writes
  them. Reuse, do not copy: factor the slope part of
  `pupper_skate_split_course_env_cfg` into one helper that both call, with
  the pitch range as its argument, and keep the Slope and Grip tasks'
  configs exactly as they are.
- Task id `Mjlab-SkateSplit-Steer-Ramp-Pupper-v3`.

- [ ] **Step 1: failing tests.** The Ramp config's episode length, the
  `board_creep` params and the `deck_foot_friction` ranges equal the steer
  task's (training and play); its `slope_gravity` params are as above; `tilt`
  has `against_floor` True; every other reward, termination and event equals
  the steer task's; Slope and Grip configs are unchanged (compare against
  values, not against the helper); the task id is registered; the notebook
  offers it and gives it the steer weights and no extra term.
- [ ] **Step 2:** run them; they fail on the missing names.
- [ ] **Step 3:** implement; register; notebook; regenerate.
- [ ] **Step 4:** run `FORCE_CPU=1 uv run pytest tests/test_pupper_skate_split.py tests/test_skate_notebook.py`; all pass.
- [ ] **Step 5:** commit: `feat: add the steer Ramp task (slope on v10's settings)`

**Training (controller):** resume from v10 (`74jsd4gb`), 2000 iterations.
Checkpoints at 500 and 1000 iterations against v10 and v16 on the 60 s flat
ride (must stay at v10's level: at most 2 resets in 16) and 20 s at +3 and -3
degrees (must approach v16's). Stop and change it if the flat ride degrades.

## Task 11: steering for the backward ride ("Back-Carve")

Asked for by Ethan on 2026-12-01 after Back v2 passed (W&B run `phnnrxd3`,
final checkpoint 34995: 20 s at -0.2 m/s, 0 resets in 48, -0.21 to -0.22 m/s,
heading change under 1 degree, worst sideways drift 8 to 14 cm; at -0.3 m/s
2 of 16 reset). Back v2 rides straight only.

**Sign convention (decided):** the yaw command keeps the meaning it has
everywhere else in this stack: a positive command asks the board for a positive
yaw rate about world z (counter-clockwise seen from above), whichever way the
board is rolling. The robot's heading hold emits corrections in that same
sense, so nothing on the robot changes. Rolling backward, the deck must lean
the other way to get the same yaw; the policy has to learn that, and the
rewards already measure the board's yaw rate, not the lean.

**Files:**
- Modify: `src/mjlab/tasks/pupper_skate/mdp/commands.py` (the
  `yaw_min_speed` gate), `src/mjlab/tasks/pupper_skate/pupper_skate_split_env_cfg.py`,
  `src/mjlab/tasks/pupper_skate/config/__init__.py`,
  `skateboard/tools/make_notebook.py` and the regenerated notebook
- Test: `tests/test_pupper_skate_split.py`, `tests/test_skate_notebook.py`

**Interfaces, produces:**
- `pupper_skate_split_back_carve_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg`:
  the Back config (`pupper_skate_split_back_env_cfg`) with the steer task's
  carve settings put back: `rel_straight_envs = STEER_STRAIGHT_SHARE` and the
  yaw range `(-top, top)` with `top = STEER_CARVE_COMMAND_RANGE[1]`, exactly as
  the steer config sets them. Everything else is the Back config's (speed
  range, `board_progress`, rewards, terminations, events).
- Task id `Mjlab-SkateSplit-Steer-Back-Carve-Pupper-v3` (it contains
  `-Steer-Back-`, so the notebook already gives it the Back weight table; add
  the task-list line and table row, and a test that its table equals the Back
  task's).
- `SteerVelocityCommand._resample_command`: the `yaw_min_speed` gate compares
  the size of the speed command, so a backward command of 0.1 m/s or more
  keeps its carve. For every speed command at or above 0 the result is
  bit-for-bit what it was.

Before changing anything, list every place the carve path reads the speed
command's sign or the direction of travel (`carve_yaw_target`,
`track_board_yaw_rate`'s carve branch, `board_turn_progress`,
`board_yaw_rate`, `track_yaw_rate`, the heading hold's release and recapture
around a carve, `board_alignment`). Report each as "sign-free" or "needs a
change"; change only what would stop a backward carve from being commanded or
rewarded under the convention above, with the same bit-for-bit rule for
forward commands and a test for each change. If a term cannot be made right
without changing forward behaviour, stop and report.

- [ ] **Step 1: failing tests.** Config (ranges, straight share, everything
  else equal to Back; steer, Long, Slope, Grip, Ramp and Back unchanged;
  registered; notebook). Command: in a small Back-Carve env after a resample,
  some envs have a non-zero yaw command with a speed command of -0.1 or
  lower, every yaw magnitude is 0 or in 0.1 to 0.6, and both signs occur
  (fixed seed, enough envs). The gate: for speed commands 0.0, 0.05, 0.1 and
  0.3 the resample gives exactly what the old comparison gives (compute it in
  the test); for -0.2 the carve is kept. Export: `wz` clip `[-0.6, 0.6]`,
  `vx` clip `[-0.3, 0.0]`.
- [ ] **Step 2:** run them; they fail on the missing names.
- [ ] **Step 3:** implement; register; notebook; regenerate.
- [ ] **Step 4:** run `FORCE_CPU=1 uv run pytest tests/test_pupper_skate_split.py tests/test_skate_notebook.py`; all pass.
- [ ] **Step 5:** commit: `feat: add the steer Back-Carve task (backward ride with carves)`

**Training (controller):** resume from Back v2 (`phnnrxd3`), 2500 iterations,
after the Ramp run. Checks at 10, 20 and 30 minutes on W&B (`board_progress`
must stay near Back v2's level; `board_turn_progress` must rise), and
checkpoint rides at 500 and 1000 iterations.

**Pass bar (set before training):** 16 boards, x3 drag, 20 s at -0.2 m/s,
`timed_ride.py --task Mjlab-SkateSplit-Steer-Back-Carve-Pupper-v3`:
- stick 0, seeds 0 to 2: Back v2's bar (at most 1 reset in 48, end speed at
  or below -0.15 m/s);
- sticks +0.3, -0.3, +0.5, -0.5, seeds 0 and 1: the board turns the commanded
  way at 0.4 or more of the asked rate (asked = 0.1 x stick rad/s, so 0.69
  and 1.15 deg/s), with at most 2 resets in 32 per stick.

## Task 13: the unloaded-foot charge on the flat task alone ("Hold")

Added 2026-12-01 from the final evaluations (16 boards, x3 drag):

| Check | v10 | v16 Slope | v17 Grip | v18 Ramp |
| --- | --- | --- | --- | --- |
| 60 s flat, resets over seeds 0 to 2 | 3 of 48 | 25 | 6 | 11 |
| Mean slide after 60 s (cm, - is toward the nose) | -2.5 | -3.4 to -4.8 | -0.9 to +0.1 | -0.2 to -2.6 |
| 20 s at -3 degrees, resets | 14 of 16 | 0 | 0 | 0 |
| 6 s at +3 / +4 degrees, resets (end speed) | not run | 0 / 0 | 0 (0.24) / 0 (0.15) | 0 (0.28) / 0 (0.21) |
| 20 s at +3 degrees, resets | 2 | 2 | 5 | 4 |
| Audit row wheel_drag_x6 | pass | not run | fail | fail |
| Steering runs passing (of 23) | 22 | not run | 20 | not run |

Slope training costs flat endurance and carpet-level drag whichever settings
it runs on (v18 has none of Long's changes and is still worse than v10 on the
flat). The unloaded-foot charge is what pulled v17 back toward v10 and removed
the nose-ward bias. It has never been trained without the slope. This task
does that: v10's own task plus the charge, to see whether it fixes the flat
creep and keeps v10's carpet and steering results.

**Files:**
- Modify: `src/mjlab/tasks/pupper_skate/pupper_skate_split_env_cfg.py`,
  `src/mjlab/tasks/pupper_skate/config/__init__.py`,
  `skateboard/tools/make_notebook.py` and the regenerated notebook
- Test: `tests/test_pupper_skate_split.py`, `tests/test_skate_notebook.py`

**Interfaces, produces:**
- `pupper_skate_split_hold_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg`:
  the steer config (`pupper_skate_split_steer_env_cfg`) plus the
  `deck_foot_unloaded` reward term, written exactly as the Grip task adds it
  (`DECK_FOOT_UNLOADED_WEIGHT`, `DECK_FOOT_MIN_LOAD`, the same sensor). Reuse,
  do not copy: one helper adds the term for both Grip and Hold. Nothing else
  differs from steer (no slope, none of Long's changes).
- Task id `Mjlab-SkateSplit-Steer-Hold-Pupper-v3`.
- The notebook's weight table gives the Hold task `deck_foot_unloaded: -2.0`,
  as it does for Grip, and no other task changes.

- [ ] **Step 1: failing tests.** The Hold config equals the steer config in
  every reward, termination, event, command and episode length (training and
  play) except for the one added term at -2.0 with `min_load` 4.0; Grip,
  Slope, Ramp, Long, Back, Back-Carve and steer are unchanged (literal
  values); the task id is registered; the notebook offers it, and running the
  training cell's weight loop leaves the term at -2.0.
- [ ] **Step 2:** run them; they fail on the missing names.
- [ ] **Step 3:** implement; register; notebook; regenerate.
- [ ] **Step 4:** run `FORCE_CPU=1 uv run pytest tests/test_pupper_skate_split.py tests/test_skate_notebook.py`; all pass.
- [ ] **Step 5:** commit: `feat: add the steer Hold task (flat ride with the unloaded-foot charge)`

**Training (controller):** resume from v10 (`74jsd4gb`), 2000 iterations.
Checkpoints at 500 and 1000 against v10 on the 60 s flat ride (resets and mean
slide), the audit rows `wheel_drag_x6` and `deck_grip_0.4`, and steering at
sticks +0.5 and -0.5. Stop it if the x6 row or the steering degrades.

## Task 14: a caster board in sim (asset only)

Asked for by Ethan on 2026-12-01: the team is looking at replacing the four
skateboard wheels with 2 inch swivel plate casters (Everbilt 49477, soft
rubber, 90 lb) so the board steers better, knowing it will ride straight
less willingly. This task builds the caster board in sim. The training task
and the feasibility rides are Task 15.

The product page could not be read (the shop blocks automated fetches), so the
caster's dimensions below are typical values for a 2 inch light-duty swivel
plate caster, NOT measurements. Each is a parameter; Ethan is asked to measure
the real part.

**Files:**
- Modify: `src/mjlab/asset_zoo/robots/mini_cruiser/skateboard_constants.py`
- Test: `tests/test_pupper_skateboard.py`

**Interfaces, produces:**
- New `SkateboardParams` fields (defaults leave today's board unchanged):
  - `running_gear: Literal["trucks", "casters"] = "trucks"`
  - `caster_wheel_radius: float = 0.0254` (2 inch wheel)
  - `caster_mount_height: float = 0.064` (floor to the top of the plate, which
    bolts to the underside of the deck; assumed)
  - `caster_trail: float = 0.025` (horizontal distance from the swivel axis
    back to the wheel axle; assumed)
  - `caster_x: float = 0.17` and `caster_y: float = 0.045` (swivel axes at
    plus and minus these from the deck centre: near the old truck positions,
    inside the deck's width)
  - `caster_rear_swivel: bool = True` (False locks the two rear casters
    straight, like a shopping cart)
  - `caster_swivel_damping: float = 0.002`, `caster_swivel_frictionloss: float = 0.005`
  - `caster_mass: float = 0.09` (each, assumed), `real_deck_thickness: float = 0.012`
  - `caster_wheel_friction: tuple[float, float, float] = (1.0, 0.005, 0.0001)`
- `CASTER_PARAMS = SkateboardParams(running_gear="casters", ...)` with
  `wheel_radius` and `deck_top_height` set consistently (deck top =
  `caster_mount_height + real_deck_thickness` = 0.076).
- With `running_gear="casters"` the spec has the same body, joint and geom
  NAMES the tasks address by name today, so every task term keeps working:
  `board` (free joint `board_free`), `deck` with joint `deck_roll` and geom
  `deck_collision`, site `deck_site`, wheel bodies and joints
  `wheel_{f,r}{l,r}` / `wheel_{f,r}{l,r}_spin` and geoms
  `wheel_{f,r}{l,r}_collision`. Differences:
  - no trucks, no steer equalities; `deck_roll` stays as a joint but is rigid
    in effect (range 0 with `limited=True`, or a very high stiffness: pick
    whichever keeps the solver stable and say which), because casters bolt
    straight to the deck;
  - each wheel hangs from a swivel body `caster_{f,r}{l,r}` with a hinge
    `caster_{f,r}{l,r}_swivel` about z at `(±caster_x, ±caster_y)`, and the
    wheel's axle sits `caster_trail` behind the swivel axis at the swivel's
    zero angle (wheel trailing for forward motion); a locked rear caster has
    no swivel joint;
  - the wheel is a sphere of `caster_wheel_radius` (as today's wheels are),
    spinning about the caster's local y;
  - the board's mass is the trucks board's mass less the trucks and wheels it
    loses plus four casters: state the number used and how it was got (the
    stock board is 1.523 kg whole; with no measurement, assume trucks and
    wheels are 0.9 kg of it and say so).
- `get_skateboard_cfg(CASTER_PARAMS)` works and rests the board on its wheels
  at the right height.

- [ ] **Step 1: failing tests** (plain MuJoCo on the compiled spec, CPU, no RL
  env; follow the style of the existing tests in this file):
  1. Names: the caster spec has every name listed above and no `truck_*`
     joints or steer equalities; the default spec is byte-for-byte what it was
     (compare `spec.to_xml()` of the default params before and after your
     change by keeping the old function reachable in the test, or compare
     against a stored hash you compute from the unmodified code first).
  2. Rest: dropped from its init pose and settled for 1 s, the deck top is at
     0.076 m within 2 mm and all four wheels touch the floor.
  3. Free in every direction: with all four swivelling, a 2 N force for 1 s
     along +x, along +y and along the diagonal each moves the board at least
     0.15 m in the pushed direction (compare with the trucks board, which
     moves along x but under 0.02 m for the +y push).
  4. Casters trail: after the +y push the four swivel angles are within 0.3
     rad of ±pi/2 (wheels turned to roll sideways).
  5. Locked rear: with `caster_rear_swivel=False` the same +y push at the
     deck centre moves the rear axle line under 0.03 m sideways (the board
     pivots about its rear instead of sliding).
  6. Yaw freedom: a 0.2 N*m torque about z for 1 s turns the all-swivel board
     by at least 0.5 rad and the trucks board by under 0.05 rad.
- [ ] **Step 2:** run them; they fail on the missing fields.
- [ ] **Step 3:** implement.
- [ ] **Step 4:** run `FORCE_CPU=1 uv run pytest tests/test_pupper_skateboard.py`; all pass, old tests unchanged.
- [ ] **Step 5:** commit: `feat: add a caster board (swivel plate casters) to the skateboard model`

## Task 15: ride tasks on the caster boards, and how v10 copes untrained

Task 14 built the boards (commit `79ed97e`). Its findings that shape this task:

- The real caster is the Everbilt 4334024EB (gray TPR, swivel, wheel brake):
  wheel 2 in, height 63.5 mm, plate 48 x 67 mm, 0.177 kg, trail about 24 mm.
- Hardware options (the team has no rigid casters): **four swivel casters**, or
  **two swivel casters at the front with the stock rear truck**.
- Bolted straight under the deck, the plates only fit with the swivel axes
  2.5 cm either side of the centre line. That is too narrow twice over: the
  two wheels of a pair sweep into each other (each reaches 4.9 cm from its
  axis, the axes are 5.0 cm apart), and the four-swivel board tips with half
  of Pupper's weight only 2 cm off the centre line. So the casters need a
  wider mount: an adapter block under the deck.
- A bare caster holds the deck top at 75.5 mm and the stock truck at 103 mm.
  A 27.5 mm block under each caster makes them equal.

**Decision:** model the casters on an adapter block 27.5 mm thick that is also
wider than the deck allows, with the swivel axes `CASTER_WIDE_Y = 0.06` m from
the centre line (0.12 m apart: the wheels clear each other by 2 cm at any
angle). The deck top is then 0.103 m in every layout, so the split stance and
the trained policies' geometry are unchanged.

**Files:**
- Modify: `src/mjlab/asset_zoo/robots/mini_cruiser/skateboard_constants.py`
  (presets only), `src/mjlab/tasks/pupper_skate/pupper_skate_split_env_cfg.py`,
  `src/mjlab/tasks/pupper_skate/config/__init__.py`,
  `skateboard/tools/make_notebook.py` and the regenerated notebook
- Test: `tests/test_pupper_skateboard.py`, `tests/test_pupper_skate_split.py`,
  `tests/test_skate_notebook.py`

**Interfaces, produces:**
- `CASTER_WIDE_Y = 0.06`; presets `CASTER4_WIDE_PARAMS` (four swivel casters,
  `caster_y = CASTER_WIDE_Y`, riser so the deck top is 0.103) and
  `CASTER_FRONT_WIDE_PARAMS` (front casters at `CASTER_WIDE_Y` with the same
  riser, stock rear truck). If the all-caster board has no riser field yet,
  give it the same `caster_riser` the front layout has.
- `pupper_skate_split_caster_env_cfg(play: bool = False, layout: Literal["four", "front"] = "front") -> ManagerBasedRlEnvCfg`:
  the steer config with the board entity built from the matching preset, plus
  a startup event that scales the swivel joints' damping and friction loss by
  one factor per env, log-uniform over x0.3 to x10 (reuse
  `mdp.scale_joint_drag`). Everything else is the steer config's. Any steer
  event that addresses a joint the caster board does not have, or that makes
  no sense on it (the truck stiffness draw acts on `deck_roll`, which is now
  locked), must be dropped or kept deliberately: list each steer event and
  what you did with it and why.
- Task ids `Mjlab-SkateSplit-Steer-Caster4-Pupper-v3` and
  `Mjlab-SkateSplit-Steer-CasterFront-Pupper-v3`, with the steer weight table
  in the notebook.
- `CASTER_CARVE_GAIN = 0.5`: on the caster tasks the board's asked yaw rate is
  0.5 x the stick (0.3 rad/s at full stick), not the trucks' 0.1 x, because the
  board can now actually turn. It replaces `STEER_CARVE_GAIN` wherever the
  steer config passes it (the carve reward params), on the caster tasks only.

- [ ] **Step 1: failing tests.** Presets (deck top 0.103, axes 0.12 apart, the
  wheels of a pair cannot overlap at any pair of swivel angles: check the
  worst case from geometry); the tip test of Task 14 repeated on both wide
  presets (record the table; assert no tip at y = 0.04 in every caster
  orientation); config (the board entity uses the preset; rewards,
  terminations, commands and weights equal steer's except the carve gain;
  the swivel event; the event list decisions); steer and every other task
  unchanged; registration; notebook.
- [ ] **Step 2:** run them; they fail on the missing names.
- [ ] **Step 3:** implement; register; notebook; regenerate.
- [ ] **Step 4: one-env build check** for each new task: the play env builds,
  resets and steps 100 zero-action steps without NaN, and the robot's feet
  start where the split stance expects (left feet on the deck, right on the
  floor). Report whether any caster wheel overlaps or touches a robot foot or
  leg in the start pose and how close the right front foot is to the
  front-right caster's sweep.
- [ ] **Step 5: how v10 copes untrained** (scratch script in the workspace's
  `eval/`, not committed; `skateboard/policies/split_steer_v10_max0.3_policy.json`,
  16 envs, seed 0, x3 wheel drag, 20 s, play configs): for each of the three
  boards (steer task = trucks, Caster4, CasterFront) ride at 0.3 m/s with the
  stick at 0, +0.5 and -0.5 and report resets with their termination names,
  end speed, heading change in degrees, sideways displacement, and the
  board's mean yaw rate. Note that under the caster tasks' gain a stick of 0.5
  asks 0.25 rad/s; v10 was trained to give 0.05, so report what it does, not
  pass or fail.
- [ ] **Step 6:** run `FORCE_CPU=1 uv run pytest tests/test_pupper_skateboard.py tests/test_pupper_skate_split.py tests/test_skate_notebook.py`; all pass.
- [ ] **Step 7:** commit: `feat: add ride tasks on the caster boards`

**Training (controller):** resume from v10 (`74jsd4gb`), 2500 iterations, the
front layout first (it is the more stable board), then the four-swivel one.
Checks at 10, 20 and 30 minutes; checkpoint rides at 500 and 1000 iterations:
20 s straight (resets, heading change) and sticks of +0.5 and -0.5 (the board
should turn the asked way at 0.4 or more of 0.25 rad/s).

## Task 16: backward and ramp tasks on the front-caster board

Ethan, 2026-12-01: the team built the board with two swivel casters at the
front and the stock rear truck, and every policy they will use (forward,
backward, ramp, steering) is to be retrained on it. The forward ride with
steering is Task 15's `Mjlab-SkateSplit-Steer-CasterFront-Pupper-v3` (training
as W&B run `wckra62q` from v10). This task adds the other two.

**Files:**
- Modify: `src/mjlab/tasks/pupper_skate/pupper_skate_split_env_cfg.py`,
  `src/mjlab/tasks/pupper_skate/config/__init__.py`,
  `skateboard/tools/make_notebook.py` and the regenerated notebook
- Test: `tests/test_pupper_skate_split.py`, `tests/test_skate_notebook.py`

**Interfaces, produces:**
- One helper that turns any split steer-family config into its front-caster
  version, holding everything `pupper_skate_split_caster_env_cfg(layout="front")`
  does on top of steer today (board entity from `CASTER_FRONT_WIDE_PARAMS`,
  `truck_stiffness` dropped, `swivel_drag`, `reset_caster_swivel`, the carve
  gain `CASTER_CARVE_GAIN` wherever the config passes a carve gain,
  `CASTER_BOARD_YAW_STD`, `CASTER_BOARD_HEADING_HOLD_WEIGHT`). The existing
  caster config must come out of it unchanged (pin it with a test written
  before the refactor).
- `pupper_skate_split_caster_back_carve_env_cfg(play=False)`: the Back-Carve
  config (`pupper_skate_split_back_carve_env_cfg`) through that helper. Task id
  `Mjlab-SkateSplit-Steer-Back-Carve-CasterFront-Pupper-v3`.
- `pupper_skate_split_caster_ramp_env_cfg(play=False)`: the steer config plus
  the slope (the Ramp task's `_add_slope` with `RAMP_SLOPE_PITCH_RANGE_DEG`)
  plus the unloaded-foot charge (the Hold task's helper), through the caster
  helper. None of Long's three changes. Task id
  `Mjlab-SkateSplit-Steer-Hold-Ramp-CasterFront-Pupper-v3`.
- Notebook: the caster branch of the reward table must apply to every caster
  task id. Change its condition from `"-Steer-Caster" in TASK` to
  `"Caster" in TASK`. The new ids then pick up, by their names, the Back
  branch (`-Steer-Back-`: `board_progress` 4.0) and the Hold branch
  (`-Steer-Hold-`: `deck_foot_unloaded` -2.0) as well. Add a table row and a
  pick line for each new id.

- [ ] **Step 1: failing tests.** The pin test for the existing caster config;
  each new config equals its trucks-board parent (Back-Carve; steer + slope +
  unloaded-foot charge) in commands, terminations, rewards and weights except
  exactly the caster helper's changes, in training and play; the board entity
  is the front-caster preset; every other task is unchanged; registration;
  for each new id, running the notebook's weight loop on its config ends with
  `board_heading_hold` 1.0 plus its parent's extra term (`board_progress` 4.0,
  or `deck_foot_unloaded` -2.0) and steer's weights for the rest; the export
  clips of the caster Back-Carve task are `vx [-0.3, 0.0]`, `wz [-0.6, 0.6]`.
- [ ] **Step 2:** run them; they fail on the missing names.
- [ ] **Step 3:** implement; register; notebook; regenerate.
- [ ] **Step 4:** one-env build check for each new task (play env builds,
  resets, 100 zero-action steps, no NaN); for the ramp task also with the
  slope pinned at +4 and -4 degrees.
- [ ] **Step 5:** run `FORCE_CPU=1 uv run pytest tests/test_pupper_skate_split.py tests/test_skate_notebook.py`; all pass.
- [ ] **Step 6:** commit: `feat: add backward and ramp tasks on the front-caster board`

**Training (controller):** caster Back-Carve resumes from the trucks-board
Back-Carve run (`87l787d6`); caster ramp resumes from the forward caster run
(`wckra62q`) once that has finished. 2500 iterations each, usual early checks
and checkpoint rides.

## Task 17: the board as built: one front caster, stock rear truck

Ethan, 2026-12-01 about 16:10, with two photos: two swivel casters do not fit
at the front, so the board now has ONE swivel caster (Everbilt 4334024EB) at
the front on a white printed adapter block bolted through the four original
front-truck holes, and the stock rear truck with its two wheels. A
three-wheeled board. The two-caster front layout (Tasks 15 and 16) is no
longer the hardware; its tasks stay in the code.

What changes physically, and so in the model:

- The front is a single point on the centre line. The support under the board
  is a triangle (front caster, two rear wheels 0.104 apart), and the caster's
  contact point moves up to the trail (0.024) to either side as it swivels.
- Nothing at the front stops the deck leaning any more. The deck rolls on the
  rear truck's bushings alone, and a lean steers the rear truck as before. So
  on this layout the `deck_roll` joint is LIVE again (not locked), with the
  rear truck's steer equality kept, and the roll stiffness is one truck's
  share: half the two-truck value.

**Files:**
- Modify: `src/mjlab/asset_zoo/robots/mini_cruiser/skateboard_constants.py`,
  `src/mjlab/tasks/pupper_skate/pupper_skate_split_env_cfg.py`,
  `src/mjlab/tasks/pupper_skate/config/__init__.py`,
  `skateboard/tools/make_notebook.py` and the regenerated notebook
- Test: `tests/test_pupper_skateboard.py`, `tests/test_pupper_skate_split.py`,
  `tests/test_skate_notebook.py`

**Interfaces, produces:**
- `running_gear` gains `"front_caster_single"`: one caster named `caster_f`
  with hinge `caster_f_swivel` on the centre line at `x = +wheelbase / 2`
  (the adapter uses the front truck's bolt holes, so the swivel axis is taken
  to be where the front axle was), carrying one wheel. The tasks address four
  wheels by name (`wheel_{fl,fr,rl,rr}_collision`, `wheel_.*_spin`): find
  every place those names are used (the split configs' sensors and events,
  `WHEEL_GEOM_NAMES`, the tools) and choose the smallest sound way to give
  this layout one front wheel: either a layout-aware list of wheel names used
  by the configs, or keeping the name `wheel_fl` for the single wheel and
  making the consumers tolerate a missing `wheel_fr`. State which and why. Do
  not fake a second front wheel.
- The single caster hangs from the DECK body if the solver is stable that way
  (it bolts to the deck); if not, from the board body, and say what that
  costs in fidelity.
- Rear: the stock rear truck exactly as on the trucks board, WITH its steer
  equality, and the `deck_roll` joint live with stiffness
  `0.5 * roll_stiffness`, damping `0.5 * roll_damping`, the stock roll limit.
- `caster_riser` such that the deck is level at 0.103: preset
  `CASTER_SINGLE_PARAMS`. Mass: stock board less one truck and two wheels
  (0.45 kg, assumed) plus one caster (0.177) plus the adapter block (assume
  0.05 kg, say so).
- Ride tasks through the existing `_on_casters` helper with a new layout
  value `"single"`, which on this layout KEEPS the `truck_stiffness` event
  (the deck leans again) and keeps everything else the helper does:
  - `Mjlab-SkateSplit-Steer-Caster1-Pupper-v3` (forward with steering)
  - `Mjlab-SkateSplit-Steer-Back-Carve-Caster1-Pupper-v3`
  - `Mjlab-SkateSplit-Steer-Hold-Ramp-Caster1-Pupper-v3`
  The notebook's caster branch (`"Caster" in TASK`) already covers them; add
  rows and pick lines.

- [ ] **Step 1: failing tests (model).** Names; default board hash unchanged;
  rest (deck top 0.103 within 2 mm, three wheels on the floor); pushes (+x
  rolls; +y at the deck centre pivots about the rear, rear slip in the board
  frame under 0.03 m, yaw change at least 0.3 rad); yaw under 0.4 N*m
  recorded; the deck leans under a side load and the rear truck steers with
  it (sign as on the trucks board).
- [ ] **Step 2: tip and lean table (report, with one robust assertion).** A
  steady 15 N down on the deck top at x = +0.10, 0.0 and -0.10 (about where
  the front left foot, the middle and the back left foot stand) and y = 0,
  +0.01, +0.02, +0.03, +0.04, for caster angles 0, +pi/2 and -pi/2: record
  the deck roll angle and which wheels stay on the floor. Same table for the
  trucks board and the two-caster front board. Assert only what is robustly
  true.
- [ ] **Step 3: failing tests (tasks)**, then implement: configs equal their
  two-caster counterparts except the board preset and the kept
  `truck_stiffness` event; every other task unchanged; registration; notebook
  weight loop gives each new id the same weights as its two-caster
  counterpart.
- [ ] **Step 4: build check** for the three tasks (play env builds, resets,
  100 zero-action steps, no NaN; feet where the split stance expects; closest
  approach between the caster wheel, its brake lever side excluded, and any
  robot link).
- [ ] **Step 5: untrained rides on the single-caster forward task** (scratch
  probe in `eval/`, 16 envs, seed 0, 0.3 m/s, 20 s, x3 wheel drag; sticks 0,
  +0.5, -0.5): steer v10
  (`skateboard/policies/split_steer_v10_max0.3_policy.json`) and the
  two-caster checkpoint at
  `.superpowers/sdd/PLAN_COURSE/eval/ckpt/caster2_latest.pt` if that file
  exists. Report resets by termination, end speed, heading change, board yaw
  rate, and the largest deck roll angle reached.
- [ ] **Step 6:** run `FORCE_CPU=1 uv run pytest tests/test_pupper_skateboard.py tests/test_pupper_skate_split.py tests/test_skate_notebook.py`; all pass.
- [ ] **Step 7:** commit: `feat: add the single front caster board and its ride tasks`

**Training (controller):** forward first, from whichever start rides the
single-caster board better untrained (v10 or the two-caster run), then
backward and ramp.

## Task 18: mount tasks on the single-caster board

Ethan, 2026-12-01: train Nicholas's reverse-curriculum mount policy (draft PR
#1, branch `feat/teleop-board-mount`, head af802dd) for the single-caster
board. Research: `.superpowers/sdd/PLAN_COURSE/mount-on-caster1.md` (git-ignored
workspace). Decisions taken from it:

- Use the PR's proprioceptive actor (its "contract 3" tasks: the actor sees the
  same 48 x 20 frame as the ride, only the critic sees the privileged mount
  state). The PR's qualified policy (contract 4, 268 inputs) reads the deck
  pose and support flags from the simulator and cannot run on the robot.
- Do not merge the PR (244 files). Bring in only what the mount tasks need,
  with Nicholas credited in the commit message body as the author of the
  approach and the copied files.
- Train from scratch through the PR's stages: settle, one foot on the deck,
  floor start. No checkpoint ships with the PR.

**Files:**
- Create (copied from the PR at af802dd, then adapted):
  `src/mjlab/tasks/pupper_skate/pupper_skate_mount_env_cfg.py`,
  `src/mjlab/tasks/pupper_skate/mdp/mount.py`, and any module those two import
  that is not on our branch (`mount_curriculum.py`, runner config), nothing
  else
- Modify: `src/mjlab/tasks/pupper_skate/pupper_skate_split_env_cfg.py` (a
  board-only caster helper), `src/mjlab/tasks/pupper_skate/config/__init__.py`,
  `src/mjlab/tasks/pupper_skate/mdp/__init__.py` if terms are exported there,
  `skateboard/tools/make_notebook.py` and the regenerated notebook
- Test: `tests/test_pupper_skate_mount.py` (new; bring the PR's mount tests
  that still apply), `tests/test_skate_notebook.py`

**Interfaces, produces:**
- `_caster_board(cfg, layout)`: the board-only half of `_on_casters` (board
  entity from the preset, `wheel_friction` on `wheel_geom_names`, swivel drag
  randomisation, `truck_stiffness` kept on `"single"`), with no reward edits;
  `_on_casters` calls it and then does its reward edits, behaviour unchanged.
- The mount reset must leave the caster swivel at a random angle in
  (-pi, pi): the PR's reset zeroes it; apply the swivel reset after the mount
  reset.
- Task ids, each the PR's contract-3 task on `CASTER_SINGLE_PARAMS`:
  `Mjlab-SkateSplit-MountSettle-Caster1-Pupper-v3`,
  `Mjlab-SkateSplit-MountOneFoot-Caster1-Pupper-v3`,
  `Mjlab-SkateSplit-Mount-Caster1-Pupper-v3` (floor start, free board).
  Any fixed-board stage must build the single-caster board, not the default.
- Success window: the PR's, with the board fore-aft bound tightened to 0.03 m
  so a mounted state is inside the Caster1 ride's start spread.
- `board_tipped` terminates the mount tasks.
- Notebook: a `-Mount` branch so the split branch does not overwrite the mount
  tasks' own weights (`action_rate_l2`, `torque_saturation`, `board_still`);
  rows and pick lines for the three ids, with RESUME_FROM guidance (stage N
  resumes from stage N-1's run).

- [ ] **Step 1:** fetch the PR (`git fetch team pull/1/head`), copy the files
  with `git show FETCH_HEAD:<path> > <path>`, list every import that does not
  resolve on our branch and bring or replace it.
- [ ] **Step 2: failing tests:** the three ids are registered and build; the
  actor observation is the ride's 48 x 20 proprio frame and no actor term
  reads the board; the critic has the privileged mount state; the board is
  the single-caster preset with three wheels; swivel angle after reset spans
  more than 3 rad over 64 envs; `board_tipped` is a termination; success
  bound 0.03; `_on_casters` configs fingerprint-identical to before; every
  other task unchanged; notebook weight loop leaves the mount weights alone.
- [ ] **Step 3:** implement; run failing tests to green.
- [ ] **Step 4: smoke test on CPU:** each task: 16 envs, reset, 200
  zero-action steps, no NaN; report termination counts, how many envs start
  inside the success window per stage, and the share that tips at zero action.
- [ ] **Step 5:** `FORCE_CPU=1 uv run pytest tests/test_pupper_skate_mount.py tests/test_pupper_skate_split.py tests/test_skate_notebook.py`; all pass.
- [ ] **Step 6:** commit: `feat: add mount tasks on the single front caster board`
  with a body line `Mount tasks and reverse curriculum by Nicholas (PR #1).`

**Training (controller):** settle about 300 iterations, one-foot about 800,
floor 2000+, each resumed from the stage before; audit each stage before the
next. Go/no-go for the demo on 2026-12-02 evening: under about half of sim
mounts succeeding means the dog is placed on the board by hand.

## Accounting

- **Skipped:** tight turns (board limit); ramp transitions in sim (gravity
  tilt only); the robot-side reset is a proposal, not a change.
- **Assumed:** the robot's faster creep is lower deck grip (range widened, not
  measured); a 5 degree top slope; v10, not v13, as the starting point.
- **Issues:** the first run of any new policy on the robot needs a TA's OK;
  per-env gravity on a GPU is only confirmed by the first Colab check.
