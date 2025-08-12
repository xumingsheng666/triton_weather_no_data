
prediction_length=10

exp_dir='./exp'
config='Triton'
run_num='20250812-163733'
finetune_dir=''
ics_type='default'
weight_path='exp/Triton/20250812-194028/training_checkpoints/ep0002/mp_rank_00000_tp0_cp0_ep0002.pt'

CUDA_VISIBLE_DEVICES=0 python inference.py --exp_dir=${exp_dir} --config=${config} --run_num=${run_num} \
 --finetune_dir=$finetune_dir --prediction_length=${prediction_length} --ics_type=${ics_type} --weight_path=${weight_path}


# torchrun --standalone --nproc_per_node=4 dis_infer.py --exp_dir ${exp_dir} --config ${config} --run_num ${run_num} --prediction_length ${prediction_length}

