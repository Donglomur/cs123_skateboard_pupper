"""Optional readiness wiring on the generic launcher; scheduler/container mocked.

Run with --noconftest. No native checkpoint, policy, simulator or scheduler runs.
"""

import json
from pathlib import Path

import pytest
import test_board_mount_sherlock_scripts as h


@pytest.fixture
def shell(tmp_path):
  setup = h.board_shell.__wrapped__(tmp_path)
  setup["checkpoint"] = h._checkpoint(setup)
  return setup


def options(shell):
  return [
    "--stage",
    "floor_free",
    "--iterations",
    "7",
    "--num-envs",
    "64",
    "--seed",
    "11",
    "--save-interval",
    "32",
    "--easier-start-fraction",
    "0.25",
    "--checkpoint",
    str(shell["checkpoint"]),
    "--checkpoint-sha256",
    h._sha(shell["checkpoint"]),
  ]


def launch(shell, coefficient="2.0"):
  extra = (
    []
    if coefficient is None
    else [
      "--readiness-objective",
      "--readiness-pose-lambda",
      coefficient,
    ]
  )
  submitted = h._submit(shell, *options(shell), *extra)
  assert submitted.returncode == 0, submitted.stderr
  args = h._arguments(shell)
  result = h._batch(shell, args)
  return result, args, Path(args[10]), Path(args[11])


@pytest.mark.parametrize("coefficient", ["2.0", "0", None])
def test_opt_in_only_changes_smoke_training_and_explicit_status(shell, coefficient):
  digest = h._sha(shell["checkpoint"])
  result, args, run, durable = launch(shell, coefficient)
  assert result.returncode == 0, (result.stdout, result.stderr)
  smoke, train = h._commands(shell, "skateboard.tools.train_board_mount")
  assert "--smoke-test" in smoke and "--smoke-test" not in train
  assert ("--checkpoint" in smoke) == (coefficient is not None)
  if coefficient is not None:
    assert smoke[smoke.index("--checkpoint") + 1] == str(shell["checkpoint"])
  assert train[train.index("--checkpoint") + 1] == str(shell["checkpoint"])
  for flag, value in [
    ("--iterations", "7"),
    ("--num-envs", "64"),
    ("--seed", "11"),
    ("--save-interval", "32"),
    ("--easier-start-fraction", "0.25"),
  ]:
    assert train[train.index(flag) + 1] == value
  for call in (smoke, train):
    assert ("--readiness-objective" in call) == (coefficient is not None)
    assert ("--readiness-pose-lambda" in call) == (coefficient is not None)
    if coefficient is not None:
      assert call[call.index("--readiness-pose-lambda") + 1] == coefficient
  assert args[12:] == (
    [] if coefficient is None else ["--readiness-objective", coefficient]
  )
  exports = h._commands(shell, "mjlab.scripts.export_pupper_policy")
  assert len(exports) == 1
  audits = h._commands(shell, "skateboard.tools.mount_audit")
  for call in exports + audits:
    assert not any(arg.startswith("--readiness") for arg in call)
  assert [
    (
      Path(c[c.index("--output") + 1]).name,
      c[c.index("--num-envs") + 1],
      c[c.index("--seed") + 1],
      "--nominal" in c,
      c[c.index("--criterion") + 1],
    )
    for c in audits
  ] == [
    ("input_audit.json", "64", "11", False, "physical"),
    ("input_nominal_audit.json", "1", "11", True, "physical"),
    ("audit.json", "64", "11", False, "physical"),
    ("nominal_audit.json", "1", "11", True, "physical"),
  ]
  assert [c[c.index("--policy") + 1] for c in audits[2:]] == [
    str(run / "train/policy.json")
  ] * 2
  status = json.loads((durable / "status.json").read_text())
  assert ("readiness_training" in status) == (coefficient is not None)
  if coefficient is not None:
    assert status["readiness_training"] == {
      "enabled": True,
      "pose_lambda": float(coefficient),
      "smoke_uses_input_checkpoint": True,
      "scope": "training_only",
    }
  assert status["template_resources"]["time_limit_minutes"] == 60
  assert status["status"] == "trained_audited" and status["audits_completed"]
  submitted = h._calls(shell, "sbatch")[0]["args"]
  assert all(
    v in submitted
    for v in (
      "--no-requeue",
      "--time=01:00:00",
      "--cpus-per-task=4",
      "--mem=16G",
      "--constraint=GPU_SKU:A40|GPU_SKU:L40S",
    )
  )
  assert h._sha(shell["checkpoint"]) == digest


@pytest.mark.parametrize(
  "extra",
  [
    ["--readiness-objective"],
    ["--readiness-pose-lambda", "2.0"],
    *[
      ["--readiness-objective", "--readiness-pose-lambda", value]
      for value in ("nan", "inf", "-1", "11", "wrong")
    ],
  ],
)
def test_invalid_or_unpaired_selection_never_submits(shell, extra):
  result = h._submit(shell, *options(shell), *extra)
  assert result.returncode != 0 and not h._calls(shell, "sbatch")


@pytest.mark.parametrize("stage", ["settle_fixed", "one_foot_fixed", "floor_fixed"])
def test_readiness_is_limited_to_floor_free_continuation(shell, stage):
  result = h._submit(
    shell,
    *options(shell),
    "--stage",
    stage,
    "--readiness-objective",
    "--readiness-pose-lambda",
    "2.0",
  )
  assert result.returncode != 0 and not h._calls(shell, "sbatch")


def test_readiness_cannot_join_bc_bootstrap(shell):
  result = h._submit(
    shell,
    *h._bootstrap_options(shell),
    "--stage",
    "floor_free",
    "--readiness-objective",
    "--readiness-pose-lambda",
    "2.0",
  )
  assert result.returncode != 0 and not h._calls(shell, "sbatch")
  assert "no BC bootstrap" in result.stderr


@pytest.mark.parametrize(
  "tail",
  [
    ["--readiness-objective", "nan"],
    ["--wrong-marker", "2.0"],
    ["--readiness-objective"],
    ["--readiness-objective", ""],
  ],
)
def test_direct_batch_rejects_invalid_pair_before_container(shell, tail):
  submitted = h._submit(shell, *options(shell))
  assert submitted.returncode == 0, submitted.stderr
  result = h._batch(shell, h._arguments(shell) + tail)
  assert result.returncode != 0 and not h._calls(shell, "apptainer")


def test_direct_batch_cannot_bypass_readiness_stage_constraint(shell):
  submitted = h._submit(shell, *options(shell))
  assert submitted.returncode == 0, submitted.stderr
  args = h._arguments(shell)
  args[2] = "floor_fixed"
  result = h._batch(shell, args + ["--readiness-objective", "2.0"])
  assert result.returncode != 0 and not h._calls(shell, "apptainer")


def test_readiness_dry_run_does_not_submit_or_create_run(shell):
  result = h._submit(
    shell,
    *options(shell),
    "--readiness-objective",
    "--readiness-pose-lambda",
    "2.0",
    "--dry-run",
  )
  assert result.returncode == 0, result.stderr
  assert "--readiness-objective 2.0" in result.stdout
  assert not h._calls(shell, "sbatch")
  assert not (shell["scratch"] / "runs").exists()
  assert not shell["durable"].exists()


def test_readiness_preemption_preserves_checkpoint_and_objective(shell):
  shell["env"]["MOCK_TRAIN_SIGTERM"] = "1"
  result, _, _, durable = launch(shell)
  assert result.returncode == 143
  status = json.loads((durable / "status.json").read_text())
  assert status["status"] == "interrupted" and not status["audits_completed"]
  assert status["readiness_training"]["pose_lambda"] == 2.0
  assert (durable / "checkpoints/model_50.pt").is_file()  # Synthetic bytes only.
  assert len(h._commands(shell, "skateboard.tools.mount_audit")) == 2
