"""
Training script for GCLF
"""
import sys
from run import DLF_run


if __name__ == '__main__':
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else 'mosi'
    DLF_run(model_name='GCLF', dataset_name=dataset_name, is_tune=False, seeds=[2026], model_save_dir="./pt",
             res_save_dir="./result", log_dir="./log", mode='train', is_training=True)
