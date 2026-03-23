import torch
import argparse

from clearml import Task
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint


def trainer_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max_epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-5, help='Learning rate')
    parser.add_argument('--save_every_n_epochs', type=int, default=20, help='Saving frequency')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--data_path', type=str, default="/home/shared/embeddings_dataset/arcade_challenge_datasets")
    args, _ = parser.parse_known_args()
    return args


def train_with_clearml(task_name, *args, tags=None):
    Task.init(task_name=task_name, project_name="segment", tags=tags)
    train(task_name, *args)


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
