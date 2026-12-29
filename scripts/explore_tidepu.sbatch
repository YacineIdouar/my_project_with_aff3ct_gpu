#!/bin/bash
# Runs scripts/explore_tidepu.py as a Slurm job. Edit the command at the end, then, from the root of the repository:
#   sbatch scripts/explore_tidepu.sbatch

#SBATCH --job-name=tidepu_explore          # Name of the job
#SBATCH --output=tidepu_explore_%j.log     # Logs of the job (stdout and stderr)
#SBATCH --partition=az4-n4090              # Partition
#SBATCH --nodes=1                          # One node
#SBATCH --ntasks=1                         # One process
#SBATCH --exclusive                        # The whole node: no other job disturbs the measurements
#SBATCH --time=01:20:00                    # Maximum duration of the job (hh:mm:ss)
#SBATCH --signal=B:USR1@180                # SIGUSR1 3 min before the end: the sweep stops cleanly

exec python3 -u scripts/explore_tidepu.py --api CUDA --k-min 1000 --k-max 3000 --k-step 1000 --frame-min 8 --frame-max 64 --max-replicas 4 --replicas-step 0 --pip-threads 1,6,1,2,x,1 --max-time 10 --shuffle --out tidepu_explore/CUDA_$SLURM_JOB_ID
