#!/bin/bash
#SBATCH --job-name=TFM_subsets
#SBATCH --output=src/logs_slurm/subsets_output_%j.out
#SBATCH --error=src/logs_slurm/subsets_error_%j.err
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH --time=02:00:00

# 1. Load Python module
module load python/3.10.8

# 2. Activate virtual environment
source $STORE/env_tfm/bin/activate

# 3. Move to code directory
cd $HOME/TFM/src

# 4. Run stratified subset generation script
echo "Initiating stratified subset generation..."
python create_stratified_subsets.py
echo "Stratified subset generation finished."