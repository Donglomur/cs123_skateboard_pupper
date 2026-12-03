#!/usr/bin/env bash
# Prepared only: submit explicitly after review and the CPU approach gate.
#SBATCH -G 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --signal=B:USR1@420
#SBATCH --no-requeue
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && -n "${CUDA_VISIBLE_DEVICES:-}" ]] || exit 2
(($# == 3 || $# == 4)) || { echo 'usage: qualification_pipeline.sh SOURCE_TGZ SHA256 RUN_NAME [--resume]' >&2; exit 2; }
caster_archive=$1 caster_sha=$2 caster_name=$3
caster_resume=${4:-}
[[ "$caster_name" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
[[ -z "$caster_resume" || "$caster_resume" == --resume ]] || exit 2
caster_run=${SCRATCH:?}/pupper_caster_mount/runs/$caster_name
caster_durable=${GROUP_HOME:?}/${USER:?}/pupper_caster_mount/results/$caster_name
caster_local=${L_SCRATCH_JOB:?}/qualification_$caster_name
caster_source=$caster_local/source
caster_environment=$SCRATCH/skate/venv_c
[[ ! -e "$caster_local" ]] || exit 2
if [[ -z "$caster_resume" ]]; then
  [[ ! -e "$caster_run" && ! -e "$caster_durable" ]] || exit 2
else
  [[ -d "$caster_run" || -d "$caster_durable" ]] || exit 2
fi
mkdir -p "$caster_run" "$caster_durable" "$caster_source" "$caster_local/cache" "$caster_local/tmp"
caster_stop=$caster_run/stop_${SLURM_JOB_ID}.flag
# Before exec, latch a warning to disk. After exec, the Python batch owns
# signals and child boundaries; no shell wait/poll loop or second CUDA context.
trap 'touch "$caster_stop"' USR1 TERM INT
python3 - "$caster_archive" "$caster_sha" "$caster_source" "$caster_run" "$caster_durable" "$caster_resume" <<'PY'
import hashlib,pathlib,shutil,sys,tarfile
archive=pathlib.Path(sys.argv[1]); source,run,durable=map(pathlib.Path,sys.argv[3:6])
if hashlib.sha256(archive.read_bytes()).hexdigest() != sys.argv[2]:
    raise RuntimeError('Qualification archive SHA mismatch')
if sys.argv[6] and not (run/'batch.json').exists():
    shutil.copytree(durable,run,dirs_exist_ok=True)
with tarfile.open(archive,'r:gz') as bundle:
    for member in bundle.getmembers():
        p=pathlib.PurePosixPath(member.name)
        if p.is_absolute() or '..' in p.parts or member.issym() or member.islnk():
            raise RuntimeError('Archive must contain regular files/directories only')
    bundle.extractall(source)
PY
# Bash 3.2 treats an empty array expansion as unbound under set -u. This
# validated scalar expands to zero arguments or exactly the single --resume.
exec apptainer exec --nv --cleanenv \
  --bind "$caster_local:$caster_local:rw" --bind "$caster_source:$caster_source:ro" \
  --bind "$caster_environment:$caster_environment:ro" \
  --bind "$caster_run:$caster_run:rw" --bind "$caster_durable:$caster_durable:rw" \
  "$SCRATCH/skate/pytorch.sif" env \
  "PYTHONPATH=$caster_source/src:$caster_source" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
  GIT_PYTHON_REFRESH=quiet WANDB_MODE=offline MUJOCO_GL=egl \
  "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" "SLURM_JOB_ID=$SLURM_JOB_ID" \
  "SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-4}" \
  "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}" "MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}" \
  "OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}" "TMPDIR=$caster_local/tmp" \
  "XDG_CACHE_HOME=$caster_local/cache" "WARP_CACHE_PATH=$caster_local/cache/warp" \
  "$caster_environment/bin/python" "$caster_source/skateboard/caster_mount/qualification_batch.py" \
  --source "$caster_source" --archive-sha256 "$caster_sha" --run "$caster_run" \
  --durable "$caster_durable" --stop-file "$caster_stop" --threads 4 --case-max-seconds 360 \
  ${caster_resume:+"$caster_resume"}
