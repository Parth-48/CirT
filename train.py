import os
# Set visible GPU before importing torch or lightning
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['WANDB_MODE'] = 'disabled'

import argparse
from pathlib import Path
import yaml
import torch
import lightning.pytorch as pl
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint

# Enable Tensor Cores for modern NVIDIA architecture
torch.set_float32_matmul_precision('medium')

pl.seed_everything(42)

from CIRT.models import model


def main(args):
    """
    Training script given .yaml config
    Example usage:
        1) `python train.py --config_filepath CIRT/configs/CirT.yaml`
    """
    
    # Retrieve hyperparameters
    with open(args.config_filepath, 'r') as config_filepath:
        hyperparams = yaml.load(config_filepath, Loader=yaml.FullLoader)
        
    model_args = hyperparams['model_args']
    data_args = hyperparams['data_args']
        
    # Initialize model
    baseline = model.S2SBenchmarkModel(model_args=model_args, data_args=data_args)
    baseline.setup()
    
    # Initialize training
    log_dir = Path('logs') / model_args['model_name']
    wandb_logger = WandbLogger(project="S2S")
    checkpoint_callback = ModelCheckpoint(monitor='val_loss', mode='min')

    # Configured for single-GPU execution to avoid DDP/NCCL collisions on GPU 1
    trainer = pl.Trainer(
    devices=1,
    accelerator='gpu',
    strategy='auto',   
    max_epochs=model_args['epochs'],
    logger=wandb_logger,
    callbacks=[checkpoint_callback],
    gradient_clip_val=0.5,       # Enforce strict gradient clipping
    gradient_clip_algorithm='norm'
)

    trainer.fit(baseline)
    trainer.test(baseline, ckpt_path=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_filepath', default='CIRT/configs/CirT.yaml', help='Provide the filepath string to the model config...')
    args = parser.parse_args()
    main(args)