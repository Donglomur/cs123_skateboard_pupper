#!/usr/bin/env bash
# Root selects partition/features explicitly after Sherlock discovery.
#SBATCH -G 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --signal=B:USR1@420
#SBATCH --no-requeue
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && -n "${CUDA_VISIBLE_DEVICES:-}" ]] || exit 2
(($# == 3 || $# == 5)) || { echo 'usage: robust_pipeline.sh SOURCE_TGZ SHA256 RUN_NAME [--resume CHECKPOINT]' >&2; exit 2; }
robust_archive=$1 robust_sha=$2 robust_name=$3
robust_resume=
if (($# == 5)); then
  [[ "$4" == --resume && "$5" == /* ]] || exit 2
  robust_resume=$5
fi
[[ "$robust_name" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
robust_entry=${BASH_SOURCE[0]:-$0}
robust_run=${SCRATCH:?}/pupper_caster_mount/runs/$robust_name
robust_durable=${GROUP_HOME:?}/${USER:?}/pupper_caster_mount/results/$robust_name
robust_local=${L_SCRATCH_JOB:?}/robust_$robust_name
robust_source=$robust_local/source
robust_environment=$SCRATCH/skate/venv_c
[[ ! -e "$robust_local" ]] || exit 2
if [[ -z "$robust_resume" ]]; then
  [[ ! -e "$robust_run" && ! -e "$robust_durable" ]] || exit 2
else
  [[ -f "$robust_resume" && ( -d "$robust_run" || -d "$robust_durable" ) ]] || exit 2
  case "$robust_resume" in
    "$robust_run"/*|"$robust_durable"/*) ;;
    *) echo 'Resume checkpoint must belong to this run' >&2; exit 2 ;;
  esac
fi
mkdir -p "$robust_run" "$robust_durable" "$robust_source" "$robust_local/cache" "$robust_local/tmp"
robust_stop=$robust_run/stop_${SLURM_JOB_ID}.flag
trap 'touch "$robust_stop"' USR1 TERM INT
python3 - "$robust_archive" "$robust_sha" "$robust_source" "$robust_run" "$robust_durable" "$robust_entry" "$robust_resume" <<'PY'
import hashlib,json,os,pathlib,shutil,socket,sys,tarfile,time
archive,source,run,durable,entry=map(pathlib.Path,(sys.argv[1],*sys.argv[3:7]))
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
# Sherlock's host Python may be 3.6; dirs_exist_ok was added only in 3.8.
def merge_tree(src,dst):
    dst.mkdir(parents=True,exist_ok=True)
    for item in src.iterdir():
        target=dst/item.name
        if item.is_dir():
            merge_tree(item,target)
        else:
            shutil.copy2(str(item),str(target))
    shutil.copystat(str(src),str(dst))
if digest(archive) != sys.argv[2]:
    raise RuntimeError('Robustness archive SHA mismatch')
if sys.argv[7] and not (run/'batch.json').exists():
    merge_tree(durable,run)
with tarfile.open(archive,'r:gz') as bundle:
    for member in bundle.getmembers():
        p=pathlib.PurePosixPath(member.name)
        if p.is_absolute() or '..' in p.parts or not (member.isfile() or member.isdir()):
            raise RuntimeError('Source archive must contain regular relative files/directories')
    bundle.extractall(source)
entry_sha=digest(entry)
if entry_sha != digest(source/'skateboard/caster_mount/robust_pipeline.sh'):
    raise RuntimeError('Executed entry differs from frozen source archive')
job=os.environ['SLURM_JOB_ID']; receipt=run/'allocations'/job
receipt.mkdir(parents=True,exist_ok=False)
shutil.copyfile(entry,receipt/'executed_entry.sh')
(receipt/'startup.json').write_text(json.dumps(dict(job_id=job,host=socket.gethostname(),
    archive_sha256=sys.argv[2],executed_entry_sha256=entry_sha,started_unix=time.time(),
    resume_path=sys.argv[7] or None,cpus=os.environ.get('SLURM_CPUS_PER_TASK'),
    qualified=False),indent=2)+'\n')
target=durable/'allocations'/job
merge_tree(receipt,target)
PY
# Validated scalar expansions work on macOS Bash 3.2 with nounset as well.
exec apptainer exec --nv --cleanenv \
  --bind "$robust_local:$robust_local:rw" --bind "$robust_source:$robust_source:ro" \
  --bind "$robust_environment:$robust_environment:ro" \
  --bind "$robust_run:$robust_run:rw" --bind "$robust_durable:$robust_durable:rw" \
  "$SCRATCH/skate/pytorch.sif" env \
  "PYTHONPATH=$robust_source/src:$robust_source" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
  GIT_PYTHON_REFRESH=quiet WANDB_MODE=offline MUJOCO_GL=egl \
  "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" "SLURM_JOB_ID=$SLURM_JOB_ID" \
  "SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-4}" \
  "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}" "MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}" \
  "OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}" "TMPDIR=$robust_local/tmp" \
  "XDG_CACHE_HOME=$robust_local/cache" "WARP_CACHE_PATH=$robust_local/cache/warp" \
  "$robust_environment/bin/python" "$robust_source/skateboard/caster_mount/robust_batch.py" \
  --source "$robust_source" --archive-sha256 "$robust_sha" --run "$robust_run" \
  --durable "$robust_durable" --stop-file "$robust_stop" \
  ${robust_resume:+--resume} ${robust_resume:+"$robust_resume"}
