#!/usr/bin/env bash
# Bounded refinement of a physically tested BC candidate; sequential GPU stages.
# Runtime/staging mirrors bootstrap_pipeline.sh; all inputs pinned by source archive.
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && -n "${CUDA_VISIBLE_DEVICES:-}" ]] || exit 2
(($# == 3)) || exit 2
caster_archive=$1 caster_sha=$2 caster_name=$3
[[ "$caster_name" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
caster_run=${SCRATCH:?}/pupper_caster_mount/runs/$caster_name
caster_durable=${GROUP_HOME:?}/${USER:?}/pupper_caster_mount/results/$caster_name
caster_local=${L_SCRATCH_JOB:?}/$caster_name
caster_source=$caster_local/source
caster_environment=$SCRATCH/skate/venv_c
[[ ! -e "$caster_run" && ! -e "$caster_durable" && ! -e "$caster_local" ]] || exit 2
mkdir -p "$caster_run" "$caster_durable" "$caster_source" "$caster_local/cache" "$caster_local/tmp"
caster_started=$(date +%s)
python3 - "$caster_archive" "$caster_sha" "$caster_run" <<'PY'
import hashlib,json,os,pathlib,socket,sys
p=pathlib.Path(sys.argv[1]); digest=hashlib.sha256(p.read_bytes()).hexdigest()
if digest != sys.argv[2]: raise RuntimeError('Source SHA mismatch')
pathlib.Path(sys.argv[3],'allocation.json').write_text(json.dumps(dict(
    job_id=os.environ['SLURM_JOB_ID'],step_id=os.environ.get('SLURM_STEP_ID'),
    host=socket.gethostname(),cpus=os.environ.get('SLURM_CPUS_PER_TASK'),
    source_sha256=digest,
    shared_allocation=os.environ.get('CASTER_SHARED_ALLOCATION','0') == '1',
    qualified=False),indent=2)+'\n')
PY
tar -xzf "$caster_archive" -C "$caster_source"
caster_child=
caster_stop_requested=0
caster_signal() {
  caster_stop_requested=1
  [[ -z "$caster_child" ]] || kill -USR1 "$caster_child" 2>/dev/null || true
}
caster_preserve() {
  caster_exit=$?
  trap - EXIT
  python3 - "$caster_run" "$caster_durable" "$caster_exit" "$caster_started" <<'PY'
import hashlib,json,pathlib,shutil,sys,time
src,dst=map(pathlib.Path,sys.argv[1:3]); files={}
for p in src.rglob('*'):
    if not p.is_file() or p.is_symlink(): continue
    if p.suffix not in ('.json','.jsonl','.pt','.npz','.yaml','.txt','.log','.mjb'): continue
    q=dst/p.relative_to(src); q.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(p,q); files[str(q.relative_to(dst))]=hashlib.sha256(q.read_bytes()).hexdigest()
allocation=json.loads((src/'allocation.json').read_text())
record=dict(exit_code=int(sys.argv[3]),step_wall_seconds=time.time()-float(sys.argv[4]),
            shared_allocation=allocation['shared_allocation'],allocation=allocation,
            sha256=files,qualified=False)
(dst/'artifact_manifest.json').write_text(json.dumps(record,indent=2)+'\n')
shutil.copyfile(dst/'artifact_manifest.json',src/'artifact_manifest.json')
PY
  exit "$caster_exit"
}
trap caster_preserve EXIT
trap caster_signal USR1 TERM INT
caster_container=(apptainer exec --nv --cleanenv
  --bind "$caster_local:$caster_local:rw" --bind "$caster_source:$caster_source:ro"
  --bind "$caster_environment:$caster_environment:ro"
  --bind "$SCRATCH/pupper_caster_mount:$SCRATCH/pupper_caster_mount:rw"
  "$SCRATCH/skate/pytorch.sif" env "PYTHONPATH=$caster_source/src:$caster_source"
  PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GIT_PYTHON_REFRESH=quiet WANDB_MODE=offline MUJOCO_GL=egl
  "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" "SLURM_JOB_ID=$SLURM_JOB_ID"
  "SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-1}"
  "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}" "MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}"
  "OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}" "TMPDIR=$caster_local/tmp"
  "XDG_CACHE_HOME=$caster_local/cache" "WARP_CACHE_PATH=$caster_local/cache/warp"
  "$caster_environment/bin/python")
caster_exec() {
  ((caster_stop_requested == 0)) || return 75
  "${caster_container[@]}" "$@" &
  caster_child=$!
  # A signal can arrive after the pre-launch check but before assigning $!.
  if ((caster_stop_requested)); then kill -USR1 "$caster_child" 2>/dev/null || true; fi
  set +e
  wait "$caster_child"; caster_result=$?
  while kill -0 "$caster_child" 2>/dev/null; do wait "$caster_child"; caster_result=$?; done
  caster_child=
  set -e
  # Even if a child finished normally after receiving the warning, no new
  # stage may start once this allocation has been asked to stop.
  ((caster_stop_requested == 0)) || return 75
  return "$caster_result"
}
# Input checkpoint and export are included in the hashed archive, never fetched
# dynamically. Preserve the already-tested candidate independently of PPO.
mkdir -p "$caster_run/bootstrap"
cp "$caster_source/inputs/bc_seed44/model_0.pt" "$caster_run/bootstrap/model_0.pt"
cp "$caster_source/inputs/bc_seed44/policy.json" "$caster_run/bootstrap/policy.json"
cp "$caster_source/inputs/bc_seed44/bootstrap.json" "$caster_run/bootstrap/bootstrap.json"
# GPU nominal-reference parity is a gate: do not train on a simulator that
# cannot reproduce the CPU teacher's passing physical endpoint.
caster_exec -m skateboard.caster_mount.evaluate --reference --profile nominal   --seed 43 --num-envs 1 --device cuda:0 --output "$caster_run/reference_gpu"
# The physical BC endpoint must also transfer before PPO changes any weights.
caster_exec -m skateboard.caster_mount.evaluate --policy "$caster_run/bootstrap/policy.json"   --profile nominal --seed 43 --num-envs 1 --device cuda:0 --output "$caster_run/bc_gpu"
caster_exec "$caster_source/skateboard/caster_mount/train.py" --run-dir "$caster_run/ppo"   --total-iterations 500 --num-envs 512 --seed 42 --checkpoint-every 50   --profile prepared --device cuda:0 --max-seconds 1800   --bootstrap "$caster_run/bootstrap/model_0.pt"
# Retain every scheduled candidate and evaluate separately. A physical fail is
# evidence, not a broken script; runtime errors or preemption stop the pipeline.
for caster_count in 50 100 250 500; do
  caster_policy="$caster_run/ppo/policy_${caster_count}.json"
  [[ -f "$caster_policy" ]] || continue
  if caster_exec -m skateboard.caster_mount.evaluate --policy "$caster_policy"       --profile nominal --seed 43 --num-envs 1 --device cuda:0       --output "$caster_run/eval_${caster_count}"; then
    :
  else
    caster_result=$?
    ((caster_result == 1)) || exit "$caster_result"
  fi
done
# Full controller semantics on the same GPU backend for candidates that pass
# the raw diagnostic; neutral walking prefix remains a diagnostic, not final
# nonzero-approach qualification. Never run a second simultaneous CUDA context.
for caster_count in bc 50 100 250 500; do
  if [[ "$caster_count" == bc ]]; then
    caster_policy="$caster_run/bootstrap/policy.json"
    caster_report="$caster_run/bc_gpu/report.json"
  else
    caster_policy="$caster_run/ppo/policy_${caster_count}.json"
    caster_report="$caster_run/eval_${caster_count}/report.json"
  fi
  [[ -f "$caster_report" ]] || continue
  if ! python3 - "$caster_report" <<'PASS'
import json,sys
raise SystemExit(0 if json.load(open(sys.argv[1]))['pass'] else 1)
PASS
  then continue; fi
  if caster_exec -m skateboard.caster_mount.controller_sequence --mount-policy "$caster_policy"       --walk-policy "$caster_source/inputs/default_policy.json"       --ride-policy "$caster_source/skateboard/policies/split_caster1_steer_v19_max0.3_policy.json"       --profile nominal --seed 43 --device cuda:0 --control-hz 52       --output "$caster_run/controller_${caster_count}"; then
    :
  else
    caster_result=$?
    ((caster_result == 1)) || exit "$caster_result"
  fi
done
