"""
Testing script for GCLF
"""
import sys
from run import DLF_run

dataset_name = sys.argv[1] if len(sys.argv) > 1 else 'mosei'
DLF_run(model_name='GCLF', dataset_name=dataset_name, is_tune=False, seeds=[1111], model_save_dir="./pt",
         res_save_dir="./result", log_dir="./log", mode='test', is_training=False)
