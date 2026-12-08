#!/bin/bash
#SBATCH --job-name=TFM                                  # You can overwrite this with --job-name in sbatch
#SBATCH --output=src/logs_slurm/%x_output_%j.out        # %x = job-name, %j = job ID
#SBATCH --error=src/logs_slurm/%x_error_%j.err          # %x = job-name, %j = job ID
#SBATCH -N 1                                            # Request 1 node
#SBATCH -c 32                                           # Request 32 CPU cores (mandatory FT3 ratio)
#SBATCH --mem=120G                                      # Request 120 GB of RAM
#SBATCH --time=12:00:00                                 # Maximum runtime (adjusted to 100 mobilnetv4 epochs with 16 batch size, 32 CPU cores, and 120 GB RAM)
#SBATCH --gres=gpu:1                                    # Request 1 GPU

# Take CONFIG_FILE from $1 if passed as an argument, or from environment variable
CONFIG_FILE="${1:-${CONFIG_FILE:-config.json}}"

# 1. Load Python module
module load python/3.10.8

# 2. Activate virtual environment
source $STORE/env_tfm/bin/activate

# 3. Move to code directory
cd $HOME/TFM/src

# 4. Set environment variable for PyTorch CUDA memory allocation (avoid memory fragmentation)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 5. Execute the training script
echo "Initiating training with config: ${CONFIG_FILE} (job: ${SLURM_JOB_NAME}, id: ${SLURM_JOB_ID})..."
python main.py --config "${CONFIG_FILE}"
echo "Training finished."


# Execution example: sbatch --job-name=mobilenetv4_lr3e-4_wd1e-4 run_job.sh configs_mobilenetv4/config_mnv4_lr3e-4_wd1e-4_bs64.json