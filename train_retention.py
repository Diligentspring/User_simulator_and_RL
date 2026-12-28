"""Train a current-session revisit regressor and evaluate the selected checkpoint."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from model.simulator.UserRetentionModel import UserRetentionModel
from reader.RetentionReader import RetentionReader
import utils


def run_epoch(model, reader, args, phase):
    train = phase == 'train'
    model.train(train)
    reader.set_phase(phase)
    batch_size = args.batch_size if train else getattr(args, phase + '_batch_size')
    loader = DataLoader(reader, batch_size=batch_size, shuffle=train, num_workers=reader.n_worker)
    total = torch.zeros(3, device=args.device, dtype=torch.float64)
    with torch.set_grad_enabled(train):
        for batch in tqdm(loader, desc=phase):
            features = batch['sess_encoding'].to(args.device)
            target = batch['revisit_gap'].to(args.device)
            if train:
                model.optimizer.zero_grad(set_to_none=True)
            # Do not send labels, user identifiers or historical gaps to the predictor.
            output = model({'sess_encoding': features})
            loss = model.get_loss({'revisit_gap': target}, output)['loss']
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite {phase} loss')
            if train:
                loss.backward()
                model.optimizer.step()
            error = output['preds'].detach().flatten().double() - target.double()
            total += torch.stack((loss.detach() * len(target), error.abs().sum(), error.square().sum()))
    loss, mae, mse = (total / len(reader)).tolist()
    return {'loss': loss, 'mae': mae, 'mse': mse, 'rmse': mse**0.5}


def train(args, writer):
    utils.set_random_seed(args.seed)
    reader = RetentionReader(args)
    stats = reader.get_statistics()
    print('Data statistics', stats)
    model = UserRetentionModel(args, stats, args.device).to(args.device)
    model.optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_mse = float('inf')
    best_path = args.model_path + '.checkpoint'
    for epoch in range(1, args.epoch + 1):
        reports = {}
        for phase in ('train', 'val'):
            reports[phase] = run_epoch(model, reader, args, phase)
            print(epoch, phase, reports[phase])
            for key, value in reports[phase].items():
                writer.add_scalar(f'{key}/{phase}', value, epoch)
        checkpoint = {
            'model_state_dict': model.state_dict(), 'optimizer_state_dict': model.optimizer.state_dict(),
            'reader_stats': stats, 'output_hidden_dims': args.output_hidden_dims,
            'dropout_rate': args.dropout_rate, 'epoch': epoch,
            **{f'{phase}_{key}': value for phase, report in reports.items() for key, value in report.items()},
        }
        torch.save(checkpoint, args.model_path + f'_epoch{epoch}.checkpoint')
        if reports['val']['mse'] < best_mse:
            best_epoch = epoch
            best_mse = reports['val']['mse']
            torch.save(checkpoint, best_path)
        elif epoch - best_epoch >= args.patience:
            break
    best = torch.load(best_path, map_location=args.device, weights_only=True)
    model.load_state_dict(best['model_state_dict'])
    result = {'best_epoch': best['epoch'], 'epochs': epoch, 'val_mse': best_mse,
              'test': run_epoch(model, reader, args, 'test'), 'reader_stats': stats}
    print('Test result', result)
    Path(args.model_path + '.summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reader', choices=['RetentionReader'], default='RetentionReader')
    parser.add_argument('--model', choices=['UserRetentionModel'], default='UserRetentionModel')
    parser.add_argument('--seed', type=int, default=619607)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--val_batch_size', type=int, default=1024)
    parser.add_argument('--test_batch_size', type=int, default=1024)
    parser.add_argument('--epoch', type=int, default=20)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--cuda', type=int, default=-1)
    parser.add_argument('--log_dir', default='runs/')
    parser.add_argument('--experiment_name', default=None)
    UserRetentionModel.parse_model_args(parser)
    RetentionReader.parse_data_args(parser)
    args = parser.parse_args()
    if min(args.epoch, args.patience, args.batch_size, args.val_batch_size, args.test_batch_size) < 1:
        parser.error('Expected positive epochs, patience and batch sizes')
    if not args.model_path:
        parser.error('Specify a checkpoint prefix with --model_path')
    if args.cuda >= 0 and not torch.cuda.is_available():
        parser.error('CUDA unavailable. Set CUDA=-1 for CPU.')
    args.device = f'cuda:{args.cuda}' if args.cuda >= 0 else 'cpu'
    print(args)
    Path(args.model_path).parent.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir) / (args.experiment_name or utils.get_local_time())
    with SummaryWriter(log_dir=str(log_dir)) as writer:
        train(args, writer)


if __name__ == '__main__':
    main()
