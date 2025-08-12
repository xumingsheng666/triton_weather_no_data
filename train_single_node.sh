wandb_group='triton'
yaml_config='config/Model.yaml'
config='Triton' # ''Masked_AE_Ocean 
batch_size=4
run_num=$(date "+%Y%m%d-%H%M%S")
# run_num='20250725-213617'
multi_steps_finetune=1
finetune_max_epochs=0

CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=16 torchrun --nproc_per_node=4 --master_port=22481 train.py --yaml_config=$yaml_config --config=$config --run_num=$run_num --batch_size=$batch_size --multi_steps_finetune=$multi_steps_finetune --finetune_max_epochs=$finetune_max_epochs >> ./logs/${config}_${wandb_group}_rank0_${SLURM_JOB_ID}_${run_num}.log 2>&1 &
