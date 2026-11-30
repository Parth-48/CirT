import os
from lightning.pytorch.utilities.types import EVAL_DATALOADERS
import torch

torch.autograd.set_detect_anomaly(True)
from torch.optim.lr_scheduler import CosineAnnealingLR
import lightning.pytorch as pl
import yaml
from torch_geometric.loader import DataLoader
import torch.nn.functional as F

from CIRT.models import CirT
from CIRT import dataset, config, utils, criterion


class S2SBenchmarkModel(pl.LightningModule):

    def __init__(self, model_args, data_args):
        super(S2SBenchmarkModel, self).__init__()
        self.save_hyperparameters()
        self.model_args = model_args
        self.data_args = data_args

        input_size = self.model_args['input_size']
        output_size = self.model_args['output_size']

        self.model = CirT.Model(input_size=input_size)
        self.loss = self.init_loss_fn()
        self.val_loss = criterion.RMSE()

    def init_loss_fn(self):
        return criterion.MSE()

    def forward(self, x):
        return self.model(x)

    def _compute_step_loss(self, preds, y, loss_fn):
        if preds.dim() == 4 and y.dim() == 5:
            preds = preds.unsqueeze(1)

        if preds.shape[-2:] != y.shape[-2:]:
            h_y, w_y = y.shape[-2], y.shape[-1]
            preds = preds[..., :h_y, :w_y]

    # Clamp prediction bounds to prevent float32 inf values
        preds = torch.clamp(preds, min=-1e6, max=1e6)
        
        loss = loss_fn(preds, y)
        return loss

    def training_step(self, batch, batch_idx):
        timestamp, x, y = batch
        preds = self(x)

        loss = self._compute_step_loss(preds, y, self.loss)

        # Check for NaN and log step metrics
        if torch.isnan(loss):
            print(f"[Warning] NaN detected at batch_idx {batch_idx}")

        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def validation_step(self, batch, batch_idx):
        timestamp, x, y = batch
        preds = self(x)

        loss = self._compute_step_loss(preds, y, self.loss)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def test_step(self, batch, batch_idx):
        timestamp, x, y = batch
        preds = self(x)

        loss = self._compute_step_loss(preds, y, self.val_loss)
        self.log("test_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def configure_optimizers(self):
        # Use lower base learning rate for AdamW
        lr = self.model_args.get('learning_rate', 1e-4)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-5)
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': CosineAnnealingLR(
                    optimizer, 
                    T_max=self.model_args.get('t_max', 500), 
                    eta_min=lr / 10
                ),
                'interval': 'epoch',
            }
        }

    def setup(self, stage=None):
        self.train_dataset = dataset.S2SDataset(
            data_dir=self.data_args['data_dir'],
            years=self.data_args['train_years'],
            n_step=self.data_args['n_step'],
            lead_time=self.data_args['lead_time'],
            single_vars=self.data_args['single_vars'],
            pred_single_vars=self.data_args['pred_single_vars'],
            pred_pressure_vars=self.data_args['pred_pressure_vars'],
        )
        self.val_dataset = dataset.S2SDataset(
            data_dir=self.data_args['data_dir'],
            years=self.data_args['val_years'],
            n_step=self.data_args['n_step'],
            lead_time=self.data_args['lead_time'],
            single_vars=self.data_args['single_vars'],
            pred_single_vars=self.data_args['pred_single_vars'],
            pred_pressure_vars=self.data_args['pred_pressure_vars'],
        )
        self.test_dataset = dataset.S2SDataset(
            data_dir=self.data_args['data_dir'],
            years=self.data_args['test_years'],
            n_step=self.data_args['n_step'],
            lead_time=self.data_args['lead_time'],
            single_vars=self.data_args['single_vars'],
            pred_single_vars=self.data_args['pred_single_vars'],
            pred_pressure_vars=self.data_args['pred_pressure_vars'],
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            num_workers=self.model_args['num_workers'],
            batch_size=self.data_args['batch_size'],
            shuffle=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            num_workers=self.model_args['num_workers'],
            batch_size=self.data_args['batch_size']
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            num_workers=self.model_args['num_workers'],
            batch_size=self.data_args['batch_size']
        )