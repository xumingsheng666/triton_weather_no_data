import os
import sys
import json
import time
import glob
import h5py
import logging
import argparse
import numpy as np
from icecream import ic
from collections import OrderedDict
import torch
import torchvision
import torch.nn as nn
import torch.distributed as dist

import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + '/../')
from my_utils.YParams import YParams
from my_utils.data_loader import get_data_loader
from my_utils import logging_utils
logging_utils.config_logger()


def is_main():
    return (not dist.is_initialized()) or dist.get_rank() == 0

def dump_params(params):
    # 1) 常见接口
    for m in ("as_dict", "to_dict", "dict", "_asdict"):
        if hasattr(params, m) and callable(getattr(params, m)):
            d = getattr(params, m)()
            break
    else:
        # 2) 类字典接口
        if hasattr(params, "keys") and hasattr(params, "__getitem__"):
            d = {k: params[k] for k in params.keys()}
        # 3) 普通对象属性
        elif hasattr(params, "__dict__"):
            d = {k: v for k, v in vars(params).items() if not k.startswith("_")}
        else:
            # 4) 最后兜底：遍历可见属性
            ks = [k for k in dir(params) if not k.startswith("_") and not callable(getattr(params, k, None))]
            d = {k: getattr(params, k) for k in ks}
    return d

# --------------- 模型与权重 ---------------
def load_model(model, checkpoint_file):
    ckpt = torch.load(checkpoint_file, map_location="cpu")
    # 兼容 {"model": state} 或 {"model_state": ...}
    state = ckpt.get("model_state", ckpt.get("model", ckpt))
    # 去常见前缀
    new_state = OrderedDict()
    for k, v in state.items():
        nk = k
        for pref in ("module.", "model."):
            if nk.startswith(pref):
                nk = nk[len(pref):]
        new_state[nk] = v
    missing, unexpected = model.load_state_dict(new_state, strict=False)
    if is_main():
        if missing:
            logging.info(f"[load] missing keys (show 8): {missing[:8]}")
        if unexpected:
            logging.info(f"[load] unexpected keys (show 8): {unexpected[:8]}")
    model.eval()
    return model

def setup(params):
    device = torch.cuda.current_device() if torch.cuda.is_available() else 'cpu'

    valid_data_loader, valid_dataset = get_data_loader(params, params.test_data_path, dist.is_initialized(), train=False)

    img_shape_x = valid_dataset.img_shape_x
    img_shape_y = valid_dataset.img_shape_y
    params.img_shape_x = img_shape_x
    params.img_shape_y = img_shape_y

    in_channels = np.array(params.in_channels)
    out_channels = np.array(params.out_channels)
    n_in_channels = len(in_channels)
    n_out_channels = len(out_channels)
    
    
    params['N_in_channels'] = n_in_channels
    params['N_out_channels'] = n_out_channels
    
    # print(json.dumps(dump_params(params), indent=2, ensure_ascii=False, default=str))

    if params.normalization == 'zscore': 
        params.means = np.load(params.global_means_path)
        params.stds = np.load(params.global_stds_path)

    if params.nettype == 'Triton':
        from models.Triton import Triton as model
    else:
        raise Exception("not implemented")

    checkpoint_file  = params['weight_path']
    logging.info('Loading trained model checkpoint from {}'.format(checkpoint_file))
    # import pdb;pdb.set_trace()
    model = model(params).to(device) 
    model = load_model(model, checkpoint_file)
    model = model.to(device)

    files_paths = glob.glob(params.test_data_path + "/*.h5")
    files_paths.sort()

    yr = 0
    logging.info('Loading inference data')
    logging.info('Inference data from {}'.format(files_paths[yr]))
    valid_data_full = h5py.File(files_paths[yr], 'r')['fields']
    
    return valid_data_full, model

    
def autoregressive_inference(params, init_condition, valid_data_full, model): 
    icd = int(init_condition) 
    
    device = torch.cuda.current_device() if torch.cuda.is_available() else 'cpu'
    exp_dir = params['experiment_dir'] 
    dt                = int(params.dt)
    prediction_length = int(params.prediction_length/dt)
    n_history      = params.n_history
    img_shape_x    = params.img_shape_x
    img_shape_y    = params.img_shape_y
    in_channels    = np.array(params.in_channels)
    out_channels   = np.array(params.out_channels)
    atmos_channels = np.array(params.atmos_channels)
    n_in_channels  = len(in_channels)
    n_out_channels = len(out_channels)


    seq_real        = torch.zeros((prediction_length, n_out_channels, 720, 1440))
    seq_pred        = torch.zeros((prediction_length, n_out_channels, 720, 1440))
    # print('seq_real.shape', seq_real.shape, 'seq_pred.shape', seq_pred)


    valid_data = valid_data_full[icd:(icd+prediction_length*dt+n_history*dt):dt][:, params.in_channels][:, :, :720, :]
    valid_data = np.nan_to_num(valid_data, nan=0)
    logging.info(f'valid_data_full: {valid_data_full.shape}')
    logging.info(f'valid_data: {valid_data.shape}')
    
    if params.normalization == 'zscore': 
        valid_data = (valid_data - params.means[:,params.in_channels])/params.stds[:,params.in_channels]
    valid_data = torch.as_tensor(valid_data, dtype=torch.float64)

    logging.info('Begin autoregressive inference')
    
    with torch.no_grad():
        for i in range(valid_data.shape[0]): 
            if i==0:
                first = valid_data[0:n_history+1]
                ic(valid_data.shape, first.shape)
                future = valid_data[n_history+1]
                ic(future.shape)
                # import pdb;pdb.set_trace()
                for h in range(n_history+1):
                    seq_real[h] = first[h*n_in_channels : (h+1)*n_in_channels, :] 
                    seq_pred[h] = seq_real[h]
                
                first = first.to(device, dtype=torch.float)
                future_pred = model(first)
                
            else:
                if i < prediction_length-1:
                    future = valid_data[n_history+i+1]

                inf_one_step_start = time.time()
              
                future_pred = model(future_pred.to(device, dtype=torch.float))
                inf_one_step_time = time.time() - inf_one_step_start

                # logging.info(f'inference one step time: {inf_one_step_time}')

            if i < prediction_length - 1:
                seq_pred[n_history+i+1] = future_pred
                seq_real[n_history+i+1] = future[:]
                # import pdb;pdb.set_trace()
                # mse = F.mse_loss(future_pred.to(device).float(), future.to(device).float(), reduction='mean')
                
                history_stack = seq_pred[i+1:i+2+n_history]

            future_pred = history_stack

            pred = torch.unsqueeze(seq_pred[i], 0)
            tar  = torch.unsqueeze(seq_real[i], 0)
            print(i, torch.mean((pred-tar)**2))

    seq_real = seq_real * params.stds[:,params.out_channels] + params.means[:,params.out_channels]
    seq_real = seq_real.numpy()
    seq_pred = seq_pred * params.stds[:,params.out_channels] + params.means[:,params.out_channels]
    seq_pred = seq_pred.numpy()
    
    return (np.expand_dims(seq_real[n_history:], 0),
            np.expand_dims(seq_pred[n_history:], 0),
            )

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", default='./exp', type=str)
    parser.add_argument("--config", default='OneForecast', type=str)
    parser.add_argument("--run_num", default='00', type=str)
    parser.add_argument("--prediction_length", default=41, type=int)
    parser.add_argument("--finetune_dir", default='', type=str)
    parser.add_argument("--weight_path", default='', type=str)

    parser.add_argument("--ics_type", default='default', type=str)
    parser.add_argument("--year", default=2012, type=int)
    
    args = parser.parse_args()

    config_path = os.path.join(args.exp_dir, args.config, args.run_num, 'config.yaml')
    params = YParams(config_path, args.config)
    
    

    params['resuming']           = False
    params['interp']             = 0 
    params['world_size']         = 1
    params['local_rank']         = 0
    params['prediction_length']  = args.prediction_length
    params['year']         = args.year
    params['ics_type']     = args.ics_type
    params['multi_steps_finetune'] = 1
    params['weight_path'] = args.weight_path

    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True
    # Set up directory
    if args.finetune_dir == '':
        script_dir = os.path.dirname(os.path.abspath(__file__))
        exp_dir_path = os.path.join(script_dir, params.exp_dir)
        expDir = os.path.join(exp_dir_path, args.config, str(args.run_num))
    else:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        exp_dir_path = os.path.join(script_dir, params.exp_dir)
        expDir = os.path.join(exp_dir_path, args.config, str(args.run_num), args.finetune_dir)
    logging.info(f'expDir: {expDir}')
    params['experiment_dir']       = expDir 
    params['best_checkpoint_path'] = os.path.join(expDir, '')

    # set up logging
    logging_utils.log_to_file(logger_name=None, log_filename=os.path.join(expDir, 'inference.log'))
    logging_utils.log_versions()
    params.log()

    if params["ics_type"] == 'default':
        ics = np.arange(0, 1300, 1)
        n_ics = len(ics)
        print('init_condition:', ics)

    logging.info("Inference for {} initial conditions".format(n_ics))

    valid_data_full, model = setup(params)

    seq_pred = []
    seq_real = []

    for i, ic_ in enumerate(ics):
        logging.info("Initial condition {} of {}".format(i+1, n_ics))
        seq_real, seq_pred = autoregressive_inference(params, ic_, valid_data_full, model)

        prediction_length = seq_real[0].shape[0]
        n_out_channels = seq_real[0].shape[1]
        img_shape_x = seq_real[0].shape[2]
        img_shape_y = seq_real[0].shape[3]

        save_path = os.path.join(params['experiment_dir'], 'results.h5')
        logging.info("Saving to {}".format(save_path))
        print(f'saving to {save_path}')
        if i==0:
            f = h5py.File(save_path, 'w')
            f.create_dataset(
                    "ground_truth",
                    data=seq_real,
                    maxshape=[None, prediction_length, n_out_channels, img_shape_x, img_shape_y], 
                    dtype=np.float32)
            f.create_dataset(
                    "predicted",       
                    data=seq_pred, 
                    maxshape=[None, prediction_length, n_out_channels, img_shape_x, img_shape_y], 
                    dtype=np.float32)
            f.close()
        else:
            f = h5py.File(save_path, 'a')

            f["ground_truth"].resize((f["ground_truth"].shape[0] + 1), axis = 0)
            f["ground_truth"][-1:] = seq_real 

            f["predicted"].resize((f["predicted"].shape[0] + 1), axis = 0)
            f["predicted"][-1:] = seq_pred 

            f.close()
