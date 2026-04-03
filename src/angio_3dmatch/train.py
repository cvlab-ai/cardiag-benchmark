import torch
import argparse

from clearml import Task
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint


def trainer_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max_epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--save_every_n_epochs', type=int, default=20, help='Saving frequency')
    args, _ = parser.parse_known_args()
    return args


def train_with_clearml(task_name, *args, tags=None):
    task = Task.init(task_name=task_name, project_name="segment cardiag", tags=tags)
    model = train(task_name, *args)
    task.close()
    return model


def train(task_name, model, dm, args):
    torch.set_float32_matmul_precision('medium')

    checkpoint_callback = ModelCheckpoint(
        dirpath='checkpoints',
        filename=task_name + '-epoch-{epoch:02d}',
        save_top_k=-1,
        every_n_epochs=args.save_every_n_epochs,
    )
    trainer = Trainer(
        max_epochs=args.max_epochs,
        callbacks=[checkpoint_callback],
        accelerator="gpu",
        devices=-1,
        strategy="ddp_find_unused_parameters_true"
    )
    trainer.fit(model, dm)
    return model
