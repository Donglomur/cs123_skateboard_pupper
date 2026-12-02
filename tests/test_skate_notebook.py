"""The skate notebook's REWARD_WEIGHTS cell matches the env configs."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from mjlab.tasks.pupper_skate import mdp
from mjlab.tasks.pupper_skate.pupper_skate_env_cfg import (
  pupper_skate_balance_env_cfg,
  pupper_skate_ride_env_cfg,
)
from mjlab.tasks.pupper_skate.pupper_skate_mount_env_cfg import (
  pupper_skate_mount_caster1_env_cfg,
)
from mjlab.tasks.pupper_skate.pupper_skate_split_env_cfg import (
  pupper_skate_split_back_carve_env_cfg,
  pupper_skate_split_back_env_cfg,
  pupper_skate_split_balance_env_cfg,
  pupper_skate_split_caster_back_carve_env_cfg,
  pupper_skate_split_caster_env_cfg,
  pupper_skate_split_caster_ramp_env_cfg,
  pupper_skate_split_course_env_cfg,
  pupper_skate_split_grip_env_cfg,
  pupper_skate_split_hold_env_cfg,
  pupper_skate_split_ramp_env_cfg,
  pupper_skate_split_ride_env_cfg,
  pupper_skate_split_steer_env_cfg,
)
from mjlab.tasks.registry import load_env_cfg

REPO = Path(__file__).parent.parent
NOTEBOOK = REPO / "notebooks" / "CS123_Pupper_Skate.ipynb"
TASKS = (
  "Mjlab-Skate-Balance-Pupper-v3",
  "Mjlab-Skate-Ride-Pupper-v3",
  "Mjlab-SkateSplit-Balance-Pupper-v3",
  "Mjlab-SkateSplit-Ride-Pupper-v3",
)


def _reward_weights_cell() -> str:
  nb = json.loads(NOTEBOOK.read_text())
  cells = [
    "".join(c["source"])
    for c in nb["cells"]
    if c["cell_type"] == "code" and "REWARD_WEIGHTS = {" in "".join(c["source"])
  ]
  assert len(cells) == 1
  return cells[0]


@pytest.mark.parametrize(
  "task, make_cfg",
  [
    ("Mjlab-Skate-Balance-Pupper-v3", pupper_skate_balance_env_cfg),
    ("Mjlab-Skate-Ride-Pupper-v3", pupper_skate_ride_env_cfg),
    ("Mjlab-SkateSplit-Balance-Pupper-v3", pupper_skate_split_balance_env_cfg),
    ("Mjlab-SkateSplit-Ride-Pupper-v3", pupper_skate_split_ride_env_cfg),
    ("Mjlab-SkateSplit-Steer-Pupper-v3", pupper_skate_split_steer_env_cfg),
  ],
)
def test_reward_weights_match_the_env(task, make_cfg):
  scope: dict = {"TASK": task}
  exec(_reward_weights_cell(), scope)
  weights = scope["REWARD_WEIGHTS"]
  rewards = make_cfg().rewards
  # Every key is a term of this task (the train cell skips unknown names
  # silently, so a typo would go unnoticed), and every term is listed.
  assert set(weights) == set(rewards)
  # The notebook ships the env's defaults.
  for name, weight in weights.items():
    assert weight == pytest.approx(rewards[name].weight), name


def test_setup_cell_updates_an_existing_clone():
  nb = json.loads(NOTEBOOK.read_text())
  setup = [
    "".join(c["source"])
    for c in nb["cells"]
    if c["cell_type"] == "code" and "REPO_URL = " in "".join(c["source"])
  ]
  assert len(setup) == 1
  assert "!git -C /content/pupper-mjlab fetch --depth 1 origin {BRANCH}" in setup[0]
  assert "!git -C /content/pupper-mjlab reset --hard FETCH_HEAD" in setup[0]


def _code_cells() -> list[str]:
  nb = json.loads(NOTEBOOK.read_text())
  return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_settings_cell_lists_all_four_tasks():
  settings = [c for c in _code_cells() if "NUM_ENVS = " in c]
  assert len(settings) == 1
  for task in TASKS:
    assert f"#   {task}" in settings[0], task


@pytest.mark.parametrize("task", TASKS)
def test_gait_cell_runs_for_all_four_tasks(task):
  gait = [c for c in _code_cells() if "gait_report.py" in c]
  assert len(gait) == 1
  lines = gait[0].splitlines()
  # One shell command, not indented, so no `if` can skip it.
  commands = [line for line in lines if line.lstrip().startswith("!")]
  assert commands == [
    "!python skateboard/tools/gait_report.py {TASK} {ckpt} {SPEED_FLAG}"
  ]
  scope: dict = {"TASK": task}
  exec(_reward_weights_cell(), scope)
  exec("\n".join(line for line in lines if line.startswith("SPEED_FLAG = ")), scope)
  command = commands[0].format(ckpt="model_1499.pt", **scope)
  assert command.split()[2] == task
  if task == "Mjlab-Skate-Ride-Pupper-v3":
    # The tripod ride's top command.
    assert command.endswith(" --speed 0.3")
  elif "-Ride-" in task:
    assert command.endswith(" --speed 0.4")
  else:
    assert "--speed" not in command


def test_settings_cell_starts_fresh_by_default():
  settings = [c for c in _code_cells() if "NUM_ENVS = " in c]
  assert len(settings) == 1
  scope: dict = {}
  exec(settings[0], scope)
  assert scope["RESUME_FROM"] == ""
  assert "<entity>/mjlab/<run-id>" in settings[0]


def test_train_cell_resumes_only_when_asked():
  train = [c for c in _code_cells() if "launch_training(" in c]
  assert len(train) == 1
  lines = train[0].splitlines()
  # Empty RESUME_FROM: the same call as before warm starts existed.
  fresh = "  launch_training(TASK, TrainConfig(env=env_cfg, agent=agent_cfg))"
  assert lines[-2:] == ["else:", fresh]
  resume = train[0][train[0].index("if RESUME_FROM:") : train[0].index("\nelse:")]
  assert "agent_cfg.resume = True" in resume
  assert "wandb_run_path=RESUME_FROM" in resume


def test_steer_trains_on_steer_v13s_rewards():
  # The train cell's own loop, on the registered steer cfg: steer trains on
  # v13's weights (deck_feet_slide -2, board_side_creep and board_heading_hold
  # off) and v13's board yaw-rate params, which the table leaves alone (it sets
  # weights only); the split ride keeps deck_feet_slide -20 and has neither
  # term.
  train = [c for c in _code_cells() if "launch_training(" in c]
  assert len(train) == 1
  lines = train[0].splitlines()
  start = lines.index("for name, weight in REWARD_WEIGHTS.items():")
  apply = "\n".join(lines[start : start + 3])
  assert apply.endswith("env_cfg.rewards[name].weight = weight")
  for task in ("Mjlab-SkateSplit-Steer-Pupper-v3", "Mjlab-SkateSplit-Ride-Pupper-v3"):
    scope: dict = {"TASK": task}
    exec(_reward_weights_cell(), scope)
    scope["env_cfg"] = load_env_cfg(task)
    exec(apply, scope)
    rewards = scope["env_cfg"].rewards
    if "-Steer-" in task:
      assert scope["REWARD_WEIGHTS"]["deck_feet_slide"] == -2.0
      assert rewards["deck_feet_slide"].weight == -2.0
      # Still in the table, so the experiment can be turned back on.
      assert scope["REWARD_WEIGHTS"]["board_side_creep"] == 0.0
      assert rewards["board_side_creep"].func is mdp.board_side_creep
      assert rewards["board_side_creep"].weight == 0.0
      assert scope["REWARD_WEIGHTS"]["board_heading_hold"] == 0.0
      assert rewards["board_heading_hold"].func is mdp.board_heading_hold
      assert rewards["board_heading_hold"].weight == 0.0
      yaw = rewards["track_board_yaw_rate"]
      assert yaw.weight == 2.0
      assert yaw.params["straight_min_speed"] == 0.1
      assert yaw.params["straight_gain"] == 0.3
      assert rewards["board_alignment"].params["std_yaw"] == 0.04
    else:
      assert scope["REWARD_WEIGHTS"]["deck_feet_slide"] == -20.0
      assert rewards["deck_feet_slide"].weight == -20.0
      assert "board_side_creep" not in scope["REWARD_WEIGHTS"]
      assert "board_side_creep" not in rewards
      assert "board_heading_hold" not in scope["REWARD_WEIGHTS"]
      assert "board_heading_hold" not in rewards
  assert "board_side_creep" in NOTEBOOK.read_text()
  assert "board_heading_hold" in NOTEBOOK.read_text()


@pytest.mark.parametrize("task", (*TASKS, "Mjlab-SkateSplit-Steer-Pupper-v3"))
def test_only_the_steer_table_carries_the_board_heading_hold(task):
  # A term missing from the table could train at the wrong weight. Steer v14
  # trained it at 1.0 and did not improve on v13, so the table keeps it at 0.
  scope: dict = {"TASK": task}
  exec(_reward_weights_cell(), scope)
  weights = scope["REWARD_WEIGHTS"]
  if "-Steer-" in task:
    assert weights["board_heading_hold"] == 0.0
  else:
    assert "board_heading_hold" not in weights


def test_notebook_is_the_tools_output(tmp_path):
  out = tmp_path / "CS123_Pupper_Skate.ipynb"
  subprocess.run(
    [
      sys.executable,
      str(REPO / "skateboard" / "tools" / "make_notebook.py"),
      str(REPO / "notebooks" / "CS123_Pupper_mjlab.ipynb"),
      str(out),
    ],
    check=True,
    capture_output=True,
  )
  assert out.read_bytes() == NOTEBOOK.read_bytes()


def test_notebook_offers_the_long_task():
  long = "Mjlab-SkateSplit-Steer-Long-Pupper-v3"
  settings = [c for c in _code_cells() if "NUM_ENVS = " in c]
  assert len(settings) == 1
  assert f"#   {long}" in settings[0]
  assert f"| `{long}` |" in NOTEBOOK.read_text()
  # The long task trains on the steer table, and the table covers every term.
  scope: dict = {"TASK": long}
  exec(_reward_weights_cell(), scope)
  assert set(scope["REWARD_WEIGHTS"]) == set(
    pupper_skate_split_course_env_cfg().rewards
  )
  assert scope["REWARD_WEIGHTS"]["deck_feet_slide"] == -2.0


def test_notebook_offers_the_slope_task():
  slope = "Mjlab-SkateSplit-Steer-Slope-Pupper-v3"
  settings = [c for c in _code_cells() if "NUM_ENVS = " in c]
  assert len(settings) == 1
  assert f"#   {slope}" in settings[0]
  assert f"| `{slope}` |" in NOTEBOOK.read_text()
  # The slope task trains on the steer table, and the table covers every term.
  scope: dict = {"TASK": slope}
  exec(_reward_weights_cell(), scope)
  assert set(scope["REWARD_WEIGHTS"]) == set(
    pupper_skate_split_course_env_cfg(slope=True).rewards
  )


def test_notebook_offers_the_back_task():
  back = "Mjlab-SkateSplit-Steer-Back-Pupper-v3"
  settings = [c for c in _code_cells() if "NUM_ENVS = " in c]
  assert len(settings) == 1
  assert f"#   {back}" in settings[0]
  assert f"| `{back}` |" in NOTEBOOK.read_text()
  # The back task trains on the steer table, and the table covers every term.
  scope: dict = {"TASK": back}
  exec(_reward_weights_cell(), scope)
  weights = scope["REWARD_WEIGHTS"]
  rewards = pupper_skate_split_back_env_cfg().rewards
  assert set(weights) == set(rewards)
  for name, weight in weights.items():
    assert weight == pytest.approx(rewards[name].weight), name


def test_notebook_offers_the_grip_task():
  grip = "Mjlab-SkateSplit-Steer-Grip-Pupper-v3"
  settings = [c for c in _code_cells() if "NUM_ENVS = " in c]
  assert len(settings) == 1
  assert f"#   {grip}" in settings[0]
  assert f"| `{grip}` |" in NOTEBOOK.read_text()
  # The grip task trains on the steer table plus the unloaded deck foot, and
  # the table covers every term at the env's weight.
  scope: dict = {"TASK": grip}
  exec(_reward_weights_cell(), scope)
  weights = scope["REWARD_WEIGHTS"]
  rewards = pupper_skate_split_grip_env_cfg().rewards
  assert set(weights) == set(rewards)
  for name, weight in weights.items():
    assert weight == pytest.approx(rewards[name].weight), name
  assert weights["deck_foot_unloaded"] == -2.0


def test_grip_trains_the_unloaded_deck_foot_at_minus_2():
  # The train cell's own loop, on the registered Grip cfg.
  train = [c for c in _code_cells() if "launch_training(" in c]
  assert len(train) == 1
  lines = train[0].splitlines()
  start = lines.index("for name, weight in REWARD_WEIGHTS.items():")
  apply = "\n".join(lines[start : start + 3])
  grip = "Mjlab-SkateSplit-Steer-Grip-Pupper-v3"
  scope: dict = {"TASK": grip, "env_cfg": load_env_cfg(grip)}
  exec(_reward_weights_cell(), scope)
  exec(apply, scope)
  term = scope["env_cfg"].rewards["deck_foot_unloaded"]
  assert term.func is mdp.deck_foot_unloaded
  assert term.weight == -2.0


@pytest.mark.parametrize(
  "task",
  (
    *TASKS,
    "Mjlab-SkateSplit-Steer-Pupper-v3",
    "Mjlab-SkateSplit-Steer-Long-Pupper-v3",
    "Mjlab-SkateSplit-Steer-Slope-Pupper-v3",
    "Mjlab-SkateSplit-Steer-Back-Pupper-v3",
  ),
)
def test_only_the_grip_table_carries_the_unloaded_deck_foot(task):
  scope: dict = {"TASK": task}
  exec(_reward_weights_cell(), scope)
  assert "deck_foot_unloaded" not in scope["REWARD_WEIGHTS"]


def test_back_table_pays_board_progress_at_4():
  scope: dict = {"TASK": "Mjlab-SkateSplit-Steer-Back-Pupper-v3"}
  exec(_reward_weights_cell(), scope)
  assert scope["REWARD_WEIGHTS"]["board_progress"] == 4.0


@pytest.mark.parametrize(
  "task",
  (
    "Mjlab-SkateSplit-Balance-Pupper-v3",
    "Mjlab-SkateSplit-Ride-Pupper-v3",
    "Mjlab-SkateSplit-Steer-Pupper-v3",
    "Mjlab-SkateSplit-Steer-Long-Pupper-v3",
    "Mjlab-SkateSplit-Steer-Slope-Pupper-v3",
    "Mjlab-SkateSplit-Steer-Grip-Pupper-v3",
  ),
)
def test_only_the_back_split_table_carries_board_progress(task):
  scope: dict = {"TASK": task}
  exec(_reward_weights_cell(), scope)
  assert "board_progress" not in scope["REWARD_WEIGHTS"]


def test_notebook_offers_the_ramp_task():
  ramp = "Mjlab-SkateSplit-Steer-Ramp-Pupper-v3"
  settings = [c for c in _code_cells() if "NUM_ENVS = " in c]
  assert len(settings) == 1
  assert f"#   {ramp}" in settings[0]
  assert f"| `{ramp}` |" in NOTEBOOK.read_text()
  # The ramp task trains on the steer table, at the env's weights, with no
  # extra term.
  scope: dict = {"TASK": ramp}
  exec(_reward_weights_cell(), scope)
  weights = scope["REWARD_WEIGHTS"]
  rewards = pupper_skate_split_ramp_env_cfg().rewards
  assert set(weights) == set(rewards)
  for name, weight in weights.items():
    assert weight == pytest.approx(rewards[name].weight), name
  steer: dict = {"TASK": "Mjlab-SkateSplit-Steer-Pupper-v3"}
  exec(_reward_weights_cell(), steer)
  assert weights == steer["REWARD_WEIGHTS"]
  assert "deck_foot_unloaded" not in weights
  assert "board_progress" not in weights


def test_notebook_offers_the_back_carve_task():
  carve = "Mjlab-SkateSplit-Steer-Back-Carve-Pupper-v3"
  settings = [c for c in _code_cells() if "NUM_ENVS = " in c]
  assert len(settings) == 1
  assert f"#   {carve}" in settings[0]
  assert f"| `{carve}` |" in NOTEBOOK.read_text()
  # The id contains -Steer-Back-, so it trains on the Back table, which covers
  # every term at the env's weight.
  scope: dict = {"TASK": carve}
  exec(_reward_weights_cell(), scope)
  weights = scope["REWARD_WEIGHTS"]
  rewards = pupper_skate_split_back_carve_env_cfg().rewards
  assert set(weights) == set(rewards)
  for name, weight in weights.items():
    assert weight == pytest.approx(rewards[name].weight), name
  back: dict = {"TASK": "Mjlab-SkateSplit-Steer-Back-Pupper-v3"}
  exec(_reward_weights_cell(), back)
  assert weights == back["REWARD_WEIGHTS"]
  assert weights["board_progress"] == 4.0


HOLD = "Mjlab-SkateSplit-Steer-Hold-Pupper-v3"


def test_notebook_offers_the_hold_task():
  settings = [c for c in _code_cells() if "NUM_ENVS = " in c]
  assert len(settings) == 1
  assert f"#   {HOLD}" in settings[0]
  assert f"| `{HOLD}` |" in NOTEBOOK.read_text()
  # The steer table plus the unloaded deck foot, at the env's weights.
  scope: dict = {"TASK": HOLD}
  exec(_reward_weights_cell(), scope)
  weights = scope["REWARD_WEIGHTS"]
  rewards = pupper_skate_split_hold_env_cfg().rewards
  assert set(weights) == set(rewards)
  for name, weight in weights.items():
    assert weight == pytest.approx(rewards[name].weight), name
  assert weights["deck_foot_unloaded"] == -2.0
  steer: dict = {"TASK": "Mjlab-SkateSplit-Steer-Pupper-v3"}
  exec(_reward_weights_cell(), steer)
  assert weights == {**steer["REWARD_WEIGHTS"], "deck_foot_unloaded": -2.0}
  assert "board_progress" not in weights


def test_hold_trains_the_unloaded_deck_foot_at_minus_2():
  # The train cell's own loop, on the registered Hold cfg.
  train = [c for c in _code_cells() if "launch_training(" in c]
  assert len(train) == 1
  lines = train[0].splitlines()
  start = lines.index("for name, weight in REWARD_WEIGHTS.items():")
  apply = "\n".join(lines[start : start + 3])
  scope: dict = {"TASK": HOLD, "env_cfg": load_env_cfg(HOLD)}
  exec(_reward_weights_cell(), scope)
  exec(apply, scope)
  term = scope["env_cfg"].rewards["deck_foot_unloaded"]
  assert term.func is mdp.deck_foot_unloaded
  assert term.weight == -2.0


@pytest.mark.parametrize(
  "task, layout",
  [
    ("Mjlab-SkateSplit-Steer-Caster4-Pupper-v3", "four"),
    ("Mjlab-SkateSplit-Steer-CasterFront-Pupper-v3", "front"),
  ],
)
def test_notebook_offers_the_caster_tasks(task, layout):
  settings = [c for c in _code_cells() if "NUM_ENVS = " in c]
  assert len(settings) == 1
  assert f"#   {task}" in settings[0]
  assert f"| `{task}` |" in NOTEBOOK.read_text()
  # The steer weight table, at the env's weights, with no extra term.
  scope: dict = {"TASK": task}
  exec(_reward_weights_cell(), scope)
  weights = scope["REWARD_WEIGHTS"]
  rewards = pupper_skate_split_caster_env_cfg(layout=layout).rewards
  assert set(weights) == set(rewards)
  for name, weight in weights.items():
    assert weight == pytest.approx(rewards[name].weight), name
  steer: dict = {"TASK": "Mjlab-SkateSplit-Steer-Pupper-v3"}
  exec(_reward_weights_cell(), steer)
  # The steer table, with the board paid for holding the line.
  assert weights == {**steer["REWARD_WEIGHTS"], "board_heading_hold": 1.0}
  assert steer["REWARD_WEIGHTS"]["board_heading_hold"] == 0.0


def test_caster_front_trains_the_heading_hold_at_1():
  # The train cell's own loop, on the registered CasterFront cfg.
  task = "Mjlab-SkateSplit-Steer-CasterFront-Pupper-v3"
  train = [c for c in _code_cells() if "launch_training(" in c]
  assert len(train) == 1
  lines = train[0].splitlines()
  start = lines.index("for name, weight in REWARD_WEIGHTS.items():")
  apply = "\n".join(lines[start : start + 3])
  scope: dict = {"TASK": task, "env_cfg": load_env_cfg(task)}
  exec(_reward_weights_cell(), scope)
  exec(apply, scope)
  rewards = scope["env_cfg"].rewards
  assert rewards["board_heading_hold"].weight == 1.0
  steer: dict = {"TASK": "Mjlab-SkateSplit-Steer-Pupper-v3"}
  exec(_reward_weights_cell(), steer)
  for name, weight in steer["REWARD_WEIGHTS"].items():
    if name != "board_heading_hold":
      assert rewards[name].weight == pytest.approx(weight), name
  assert rewards["track_board_yaw_rate"].params["std"] == 0.05


@pytest.mark.parametrize(
  "task, make_cfg, extra",
  [
    (
      "Mjlab-SkateSplit-Steer-Back-Carve-CasterFront-Pupper-v3",
      pupper_skate_split_caster_back_carve_env_cfg,
      {"board_progress": 4.0},
    ),
    (
      "Mjlab-SkateSplit-Steer-Hold-Ramp-CasterFront-Pupper-v3",
      pupper_skate_split_caster_ramp_env_cfg,
      {"deck_foot_unloaded": -2.0},
    ),
  ],
)
def test_notebook_offers_the_new_caster_tasks(task, make_cfg, extra):
  settings = [c for c in _code_cells() if "NUM_ENVS = " in c]
  assert len(settings) == 1
  assert f"#   {task}" in settings[0]
  assert f"| `{task}` |" in NOTEBOOK.read_text()
  # The table covers every term at the env's weight.
  scope: dict = {"TASK": task}
  exec(_reward_weights_cell(), scope)
  weights = scope["REWARD_WEIGHTS"]
  rewards = make_cfg().rewards
  assert set(weights) == set(rewards)
  for name, weight in weights.items():
    assert weight == pytest.approx(rewards[name].weight), name
  # Steer's table, the board paid for the line, and the parent's extra term.
  steer: dict = {"TASK": "Mjlab-SkateSplit-Steer-Pupper-v3"}
  exec(_reward_weights_cell(), steer)
  assert weights == {**steer["REWARD_WEIGHTS"], "board_heading_hold": 1.0, **extra}
  # The train cell's own loop, on the registered cfg.
  train = [c for c in _code_cells() if "launch_training(" in c]
  assert len(train) == 1
  lines = train[0].splitlines()
  start = lines.index("for name, weight in REWARD_WEIGHTS.items():")
  apply = "\n".join(lines[start : start + 3])
  scope["env_cfg"] = load_env_cfg(task)
  exec(apply, scope)
  trained = scope["env_cfg"].rewards
  assert trained["board_heading_hold"].weight == 1.0
  for name, weight in extra.items():
    assert trained[name].weight == weight, name
  for name, weight in steer["REWARD_WEIGHTS"].items():
    if name != "board_heading_hold":
      assert trained[name].weight == pytest.approx(weight), name
  assert trained["track_board_yaw_rate"].params["std"] == 0.05


@pytest.mark.parametrize(
  "task, layout_task, make_cfg, extra",
  [
    (
      "Mjlab-SkateSplit-Steer-Caster1-Pupper-v3",
      "Mjlab-SkateSplit-Steer-CasterFront-Pupper-v3",
      lambda: pupper_skate_split_caster_env_cfg(layout="single"),
      {},
    ),
    (
      "Mjlab-SkateSplit-Steer-Back-Carve-Caster1-Pupper-v3",
      "Mjlab-SkateSplit-Steer-Back-Carve-CasterFront-Pupper-v3",
      lambda: pupper_skate_split_caster_back_carve_env_cfg(layout="single"),
      {"board_progress": 4.0, "board_heading_wide": 2.0},
    ),
    (
      "Mjlab-SkateSplit-Steer-Hold-Ramp-Caster1-Pupper-v3",
      "Mjlab-SkateSplit-Steer-Hold-Ramp-CasterFront-Pupper-v3",
      lambda: pupper_skate_split_caster_ramp_env_cfg(layout="single"),
      {"deck_foot_unloaded": -2.0},
    ),
  ],
)
def test_notebook_offers_the_single_caster_tasks(task, layout_task, make_cfg, extra):
  settings = [c for c in _code_cells() if "NUM_ENVS = " in c]
  assert len(settings) == 1
  assert f"#   {task}" in settings[0]
  assert f"| `{task}` |" in NOTEBOOK.read_text()
  scope: dict = {"TASK": task}
  exec(_reward_weights_cell(), scope)
  weights = scope["REWARD_WEIGHTS"]
  rewards = make_cfg().rewards
  assert set(weights) == set(rewards)
  for name, weight in weights.items():
    assert weight == pytest.approx(rewards[name].weight), name
  # Steer's table, the board paid for the line, and the parent's extra term:
  # the same weights as the two-caster counterpart, but for the backward
  # task's wide line term, which only the Caster1 backward task carries.
  steer: dict = {"TASK": "Mjlab-SkateSplit-Steer-Pupper-v3"}
  exec(_reward_weights_cell(), steer)
  assert weights == {**steer["REWARD_WEIGHTS"], "board_heading_hold": 1.0, **extra}
  other: dict = {"TASK": layout_task}
  exec(_reward_weights_cell(), other)
  assert "board_heading_wide" not in other["REWARD_WEIGHTS"]
  wide = {k: v for k, v in extra.items() if k == "board_heading_wide"}
  assert weights == {**other["REWARD_WEIGHTS"], **wide}
  # The train cell's own loop, on the registered cfg.
  train = [c for c in _code_cells() if "launch_training(" in c]
  assert len(train) == 1
  lines = train[0].splitlines()
  start = lines.index("for name, weight in REWARD_WEIGHTS.items():")
  apply = "\n".join(lines[start : start + 3])
  scope["env_cfg"] = load_env_cfg(task)
  exec(apply, scope)
  trained = scope["env_cfg"].rewards
  for name, weight in weights.items():
    assert trained[name].weight == pytest.approx(weight), name
  assert trained["track_board_yaw_rate"].params["std"] == 0.05


MOUNT_TASKS = (
  "Mjlab-SkateSplit-MountSettle-Caster1-Pupper-v3",
  "Mjlab-SkateSplit-MountOneFoot-Caster1-Pupper-v3",
  "Mjlab-SkateSplit-Mount-Caster1-Pupper-v3",
)


@pytest.mark.parametrize("stage, task", list(enumerate(MOUNT_TASKS)))
def test_notebook_offers_the_mount_tasks_at_their_own_weights(stage, task):
  settings = [c for c in _code_cells() if "NUM_ENVS = " in c]
  assert len(settings) == 1
  assert f"#   {task}" in settings[0]
  assert f"| `{task}` |" in NOTEBOOK.read_text()
  scope: dict = {"TASK": task}
  exec(_reward_weights_cell(), scope)
  weights = scope["REWARD_WEIGHTS"]
  rewards = pupper_skate_mount_caster1_env_cfg(stage=stage).rewards
  assert set(weights) == set(rewards)
  # Also the env's own default, for a run started from an older cell.
  assert weights["mount_yaw"] == rewards["mount_yaw"].weight == 2.0
  for name, weight in weights.items():
    assert weight == pytest.approx(rewards[name].weight), name
  # The train cell's own loop leaves the mount weights alone; the split
  # balance table would set these three to its own numbers.
  train = [c for c in _code_cells() if "launch_training(" in c]
  assert len(train) == 1
  lines = train[0].splitlines()
  start = lines.index("for name, weight in REWARD_WEIGHTS.items():")
  apply = "\n".join(lines[start : start + 3])
  scope["env_cfg"] = load_env_cfg(task)
  exec(apply, scope)
  trained = scope["env_cfg"].rewards
  for name, term in rewards.items():
    assert trained[name].weight == pytest.approx(term.weight), name
  assert trained["action_rate_l2"].weight == -0.03
  assert trained["torque_saturation"].weight == -1.5
  assert trained["board_still"].weight == -1.0
  balance: dict = {"TASK": "Mjlab-SkateSplit-Balance-Pupper-v3"}
  exec(_reward_weights_cell(), balance)
  assert balance["REWARD_WEIGHTS"]["board_still"] == -2.0


def test_settings_cell_says_how_the_mount_stages_chain():
  settings = [c for c in _code_cells() if "NUM_ENVS = " in c]
  assert len(settings) == 1
  assert "stage 2 resumes from stage 1's run" in settings[0]
  for task in MOUNT_TASKS[1:]:
    row = [ln for ln in NOTEBOOK.read_text().splitlines() if f"| `{task}` |" in ln]
    assert len(row) == 1 and "RESUME_FROM" in row[0]


def test_only_the_caster1_back_table_carries_the_wide_line_term():
  # Every task the settings cell lists: the wide term is in the Caster1
  # backward table alone, at the env's weight.
  settings = [c for c in _code_cells() if "NUM_ENVS = " in c]
  assert len(settings) == 1
  tasks = re.findall(r"^#   (Mjlab-\S+)", settings[0], flags=re.M)
  assert "Mjlab-SkateSplit-Steer-Back-Carve-Caster1-Pupper-v3" in tasks
  for task in tasks:
    scope: dict = {"TASK": task}
    exec(_reward_weights_cell(), scope)
    weights = scope["REWARD_WEIGHTS"]
    if task == "Mjlab-SkateSplit-Steer-Back-Carve-Caster1-Pupper-v3":
      assert weights["board_heading_wide"] == 2.0
      rewards = load_env_cfg(task).rewards
      assert rewards["board_heading_wide"].weight == 2.0
    else:
      assert "board_heading_wide" not in weights, task


def test_notebook_offers_the_settle_wide_mount_at_the_settle_weights():
  task = "Mjlab-SkateSplit-MountSettleWide-Caster1-Pupper-v3"
  settings = [c for c in _code_cells() if "NUM_ENVS = " in c]
  assert len(settings) == 1
  assert f"#   {task}" in settings[0]
  row = [ln for ln in NOTEBOOK.read_text().splitlines() if f"| `{task}` |" in ln]
  assert len(row) == 1 and "RESUME_FROM" in row[0]
  scope: dict = {"TASK": task}
  exec(_reward_weights_cell(), scope)
  rewards = load_env_cfg(task).rewards
  assert set(scope["REWARD_WEIGHTS"]) == set(rewards)
  for name, weight in scope["REWARD_WEIGHTS"].items():
    assert weight == pytest.approx(rewards[name].weight), name
  assert repr(rewards) == repr(load_env_cfg(MOUNT_TASKS[0]).rewards)


@pytest.mark.parametrize(
  "task, base",
  [
    ("Mjlab-SkateSplit-MountSettleWide2-Caster1-Pupper-v3", 0),
    ("Mjlab-SkateSplit-MountOneFootMix-Caster1-Pupper-v3", 1),
  ],
)
def test_notebook_offers_the_wide2_and_mix_mounts_at_their_stage_weights(task, base):
  settings = [c for c in _code_cells() if "NUM_ENVS = " in c]
  assert len(settings) == 1
  assert f"#   {task}" in settings[0]
  row = [ln for ln in NOTEBOOK.read_text().splitlines() if f"| `{task}` |" in ln]
  assert len(row) == 1 and "RESUME_FROM" in row[0]
  scope: dict = {"TASK": task}
  exec(_reward_weights_cell(), scope)
  rewards = load_env_cfg(task).rewards
  assert set(scope["REWARD_WEIGHTS"]) == set(rewards)
  for name, weight in scope["REWARD_WEIGHTS"].items():
    assert weight == pytest.approx(rewards[name].weight), name
  assert repr(rewards) == repr(load_env_cfg(MOUNT_TASKS[base]).rewards)


def test_notebook_offers_the_caster1_robust_task_at_the_caster1_weights():
  task = "Mjlab-SkateSplit-Steer-Caster1-Robust-Pupper-v3"
  settings = [c for c in _code_cells() if "NUM_ENVS = " in c]
  assert len(settings) == 1
  assert f"#   {task}" in settings[0]
  row = [ln for ln in NOTEBOOK.read_text().splitlines() if f"| `{task}` |" in ln]
  assert len(row) == 1 and "RESUME_FROM" in row[0]
  scope: dict = {"TASK": task}
  exec(_reward_weights_cell(), scope)
  caster1: dict = {"TASK": "Mjlab-SkateSplit-Steer-Caster1-Pupper-v3"}
  exec(_reward_weights_cell(), caster1)
  assert scope["REWARD_WEIGHTS"] == caster1["REWARD_WEIGHTS"]
  rewards = load_env_cfg(task).rewards
  assert set(scope["REWARD_WEIGHTS"]) == set(rewards)
  for name, weight in scope["REWARD_WEIGHTS"].items():
    assert weight == pytest.approx(rewards[name].weight), name
  caster1_rewards = load_env_cfg("Mjlab-SkateSplit-Steer-Caster1-Pupper-v3").rewards
  assert repr(rewards) == repr(caster1_rewards)
