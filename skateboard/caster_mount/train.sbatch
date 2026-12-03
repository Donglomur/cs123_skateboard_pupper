#!/usr/bin/env bash
# Resource values are explicit at submission; training stays inside Slurm.
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@180
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && -n "${CUDA_VISIBLE_DEVICES:-}" ]] || exit 2
(($# >= 3)) || { echo 'usage: train.sbatch SOURCE_TGZ SHA256 RUN_NAME [train.py arguments]' >&2; exit 2; }
caster_archive=$1 caster_sha=$2 caster_name=$3
shift 3
[[ "$caster_name" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
caster_run=${SCRATCH:?}/pupper_caster_mount/runs/$caster_name
caster_durable=${GROUP_HOME:?}/${USER:?}/pupper_caster_mount/results/$caster_name
caster_local=${L_SCRATCH_JOB:?}/caster_mount
caster_source=$caster_local/source
caster_environment=$SCRATCH/skate/venv_c
caster_image=$SCRATCH/skate/pytorch.sif
[[ ! -e "$caster_run" && ! -e "$caster_durable" ]] || { echo 'Run already exists; choose a fresh run name and explicit --resume.' >&2; exit 2; }
mkdir -p "$caster_run" "$caster_durable" "$caster_source" "$caster_local/tmp" "$caster_local/cache"
python3 - "$caster_archive" "$caster_sha" "$caster_run" <<'PY'
import hashlib,json,os,pathlib,socket,sys,time
p=pathlib.Path(sys.argv[1]); actual=hashlib.sha256(p.read_bytes()).hexdigest()
if actual != sys.argv[2]: raise RuntimeError('Source archive SHA mismatch')
record=dict(job_id=os.environ['SLURM_JOB_ID'],host=socket.gethostname(),source_sha256=actual,
            started_unix=time.time(),cpus=os.environ.get('SLURM_CPUS_PER_TASK'),
            memory_mb=os.environ.get('SLURM_MEM_PER_NODE'),partition=os.environ.get('SLURM_JOB_PARTITION'))
pathlib.Path(sys.argv[3],'allocation.json').write_text(json.dumps(record,indent=2)+'\n')
PY
tar -xzf "$caster_archive" -C "$caster_source"
caster_child=
caster_signal() {
  if [[ -n "$caster_child" ]]; then kill -USR1 "$caster_child" 2>/dev/null || true; fi
}
caster_preserve() {
  caster_exit=$?
  trap - EXIT
  python3 - "$caster_run" "$caster_durable" "$caster_exit" <<'PY'
import hashlib,json,pathlib,shutil,sys,time
src,dst=map(pathlib.Path,sys.argv[1:3]); manifest={}
# Small checkpoint/report bundles only; raw training I/O stays on scratch.
for p in src.rglob('*'):
    if not p.is_file() or p.is_symlink(): continue
    if p.suffix not in ('.json','.jsonl','.pt','.npz','.yaml','.txt','.log'): continue
    relative=p.relative_to(src); q=dst/relative; q.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(p,q); manifest[str(relative)]=hashlib.sha256(q.read_bytes()).hexdigest()
allocation=json.loads((src/'allocation.json').read_text())
record=dict(exit_code=int(sys.argv[3]),elapsed_seconds=time.time()-allocation['started_unix'],
            allocation=allocation,sha256=manifest,qualified=False)
(dst/'artifact_manifest.json').write_text(json.dumps(record,indent=2)+'\n')
shutil.copyfile(dst/'artifact_manifest.json',src/'artifact_manifest.json')
PY
  exit "$caster_exit"
}
trap caster_preserve EXIT
trap caster_signal USR1 TERM INT

caster_container=(apptainer exec --nv --cleanenv
  --bind "$caster_local:$caster_local:rw"
  --bind "$caster_source:$caster_source:ro"
  --bind "$caster_environment:$caster_environment:ro"
  --bind "$SCRATCH/pupper_caster_mount:$SCRATCH/pupper_caster_mount:rw"
  --bind "$GROUP_HOME/$USER/pupper_caster_mount:$GROUP_HOME/$USER/pupper_caster_mount:ro"
  "$caster_image" env
  "PYTHONPATH=$caster_source/src:$caster_source"
  PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GIT_PYTHON_REFRESH=quiet WANDB_MODE=offline MUJOCO_GL=egl
  "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" "SLURM_JOB_ID=$SLURM_JOB_ID"
  "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}" "MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}"
  "OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}" "TMPDIR=$caster_local/tmp"
  "XDG_CACHE_HOME=$caster_local/cache" "WARP_CACHE_PATH=$caster_local/cache/warp"
  "$caster_environment/bin/python")
caster_train() {
  "${caster_container[@]}" "$caster_source/skateboard/caster_mount/train.py" "$@" &
  caster_child=$!
  set +e
  wait "$caster_child"
  caster_result=$?
  # wait is interrupted by the warning signal; let the child finish its PPO
  # boundary/checkpoint before preserving the result.
  while kill -0 "$caster_child" 2>/dev/null; do
    wait "$caster_child"
    caster_result=$?
  done
  caster_child=
  set -e
  return "$caster_result"
}
caster_resume=0
for caster_arg in "$@"; do
  if [[ "$caster_arg" == --resume || "$caster_arg" == --resume=* ]]; then caster_resume=1; fi
done
if ((caster_resume == 0)); then
  # Representative executable preflight before the full 2048-world batch.
  # argparse's final values override the main dose; keep the same task/profile.
  caster_train --run-dir "$caster_run/preflight" "$@" --num-envs 32 --total-iterations 2 --checkpoint-every 2 --max-seconds 900
fi
caster_train --run-dir "$caster_run" "$@"
