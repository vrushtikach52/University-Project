#! /usr/bin/env bash
#
#SBATCH --job-name=astroresearch            
#SBATCH --output=multiclass_without_aug_output.txt
#SBATCH --error=main_error.txt
#
#SBATCH --ntasks=1                     # Number of CPU tasks
#SBATCH --time=01:00:00                # Max run time (hh:mm:ss)
#SBATCH --partition=ampere24           # Partition (queue) to submit to
#SBATCH --gres=gpu:a30:1               # Request 1 A30 GPU

# Load necessary modules
module purge
module load Python/Python3.12.3  

source venv/bin/activate

# Run your Python program
python3.12 main.py 7M
