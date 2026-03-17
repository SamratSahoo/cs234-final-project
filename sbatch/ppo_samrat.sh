#!/bin/bash
#SBATCH --account=iliad
#SBATCH --partition=iliad
#SBATCH --time=72:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=50G
#SBATCH --gres=gpu:l40s:1
#SBATCH --job-name="dex8"
#SBATCH --output=%A.out
#SBATCH --error=%A.err

echo "SLURM_JOBID="$SLURM_JOBID
echo "SLURM_JOB_NODELIST"=$SLURM_JOB_NODELIST
echo "SLURM_NNODES"=$SLURM_NNODES
echo "SLURMTMPDIR="$SLURMTMPDIR
echo "working directory = "$SLURM_SUBMIT_DIR

# sample process (list hostnames of the nodes you've requested)
NPROCS=$(srun --nodes=${SLURM_NNODES} bash -c 'hostname' | wc -l)
echo NPROCS=$NPROCS
export PROJECT_DIR='/iliad/u/samrat/PROGRESS'

# Conda init
echo "Running BOHG conda initialize..."
__conda_setup="$('/iliad/u/samrat/anaconda3/bin/conda' 'shell.zsh' 'hook' 2>/dev/null)"
if [ $? -eq 0 ]; then
    eval "$__conda_setup"
else
    if [ -f "/iliad/u/samrat/anaconda3/etc/profile.d/conda.sh" ]; then
        . "/iliad/u/samrat/anaconda3/etc/profile.d/conda.sh"
    else
        export PATH="/iliad/u/samrat/anaconda3/bin:$PATH"
    fi
fi
unset __conda_setup

# Conda activate
echo "Setting up conda environment..."
conda activate dexmachina2
echo "Done setting up conda environment."

# Navigate to working directory
echo "cd-ing..."
cd /iliad/u/samrat/PROGRESS
echo "Done cd-ing"

# Set up wandb
echo "Setting wandb api key..."
wandb login $WANDB_API_KEY

# GPU + MuJoCo setup
if [ -d "/usr/lib/nvidia" ]; then
    export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/lib/nvidia
fi
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:~/.mujoco/mujoco210/bin
export MUJOCO_GL="egl"
export HYDRA_FULL_ERROR=1
export WANDB_CACHE_DIR=/iliad/u/samrat/.wandb_cache
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$(pwd):$PYTHONPATH

# --------------------------------------------------
# Default values for $1 and $2
# --------------------------------------------------
DEFAULT_CONFIG="config.yaml"
# DEFAULT_AGENT_YAML="dexmachina/rl/configs/agent_default.yaml"
# DEFAULT_CURRICULUM_YAML="dexmachina/rl/configs/agent_default.yaml"

config="${1:-$DEFAULT_CONFIG}"
# agent_yaml="${2:-$DEFAULT_AGENT_YAML}"
# curriculum_yaml="${3:-$DEFAULT_CURRICULUM_YAML}"

# echo "Using exp_cfg: $exp_cfg"
# echo "Using agent_yaml: $agent_yaml"

# --------------------------------------------------
# Run training command
# --------------------------------------------------
export CUDA_LAUNCH_BLOCKING=1

nvidia-cuda-mps-control -d
command="python $PROJECT_DIR/rl/train_rl_games.py \
    --config=$config \
    env_cfg.num_envs=11000"
echo ps | nvidia-cuda-mps-control
    # robot_cfgs.right.action_mode=joint_delta_on_demo_arm_fingers
    # robot_cfgs.left.action_mode=joint_delta_on_demo_arm_fingers"
    
    # reward_cfg.force_penalty=0.1 \
    # reward_cfg.action_penalty=0 \
    # bc_coef=0.2 \
    # reward_cfg.vel_arm_penalty=0.01 \
    # reward_cfg.vel_finger_penalty=0.01 \
    # reward_cfg.bc_rew_weight=0 \
    # reward_cfg.bc_finger_rew_weight=0 \

    # --exp_cfg=$exp_cfg \
    # agent_yaml=$agent_yaml \
    # curriculum_cfg.rand_cfg.trans_x=0.02 \
    # curriculum_cfg.rand_cfg.trans_y=0.02 \
    # curriculum_cfg.rand_cfg.max_rot_rad=0.03 \
    # curriculum_cfg.rand_cfg.min_rot_rand=-0.03"

echo "Running command: $command"
$command

echo "DONE"
