from tqdm import tqdm
from time import time
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import argparse
import numpy as np
from model.simulator.ResponseLeaveModel_twotower_tarrein import ResponseLeaveModel_twotower_tarrein
from reader.MixLeaveReader import MixLeaveReader
import os
import utils
from sklearn.metrics import roc_auc_score

def compute_auc(labels, scores):
    y = np.concatenate(labels)
    if np.unique(y).size < 2:
        return None  # Undefined for a single class in a small split.
    return float(roc_auc_score(y, np.concatenate(scores)))


def do_eval(model, reader, args, epoch=None, writer=None, phase='val'):
    model.eval()
    reader.set_phase(phase)
    eval_loader = DataLoader(reader, batch_size=args.val_batch_size, shuffle=False, pin_memory=False, num_workers=reader.n_worker)
    val_report = {'loss': [], 'auc': {}}
    batch_count = 0
    Y_dict = {f: [] for f in model.feedback_types}
    P_dict = {f: [] for f in model.feedback_types}
    pbar = tqdm(total=len(reader))
    with torch.no_grad():
        for i, batch_data in enumerate(eval_loader):
            wrapped_batch = utils.wrap_batch(batch_data, device=args.device)
            out_dict = model.do_forward_and_loss(wrapped_batch)
            loss = out_dict['loss']
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite evaluation loss')
            batch_count += 1
            val_report['loss'].append(loss.item())
            for j, f in enumerate(model.feedback_types):
                Y_dict[f].append(wrapped_batch[f].view(-1).detach().cpu().numpy())
                P_dict[f].append(out_dict['preds'][:, :, j].view(-1).detach().cpu().numpy())
            pbar.update(len(batch_data['user_id']))
            if batch_count % 100 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
    val_report['loss'] = (np.mean(val_report['loss']), np.min(val_report['loss']), np.max(val_report['loss']))
    for f in model.feedback_types:
        val_report['auc'][f] = compute_auc(Y_dict[f], P_dict[f])
    pbar.close()
    if writer is not None and epoch is not None:
        writer.add_scalar(f'Loss/{phase}', val_report['loss'][0], epoch)
        for f in model.feedback_types:
            if val_report['auc'][f] is not None:
                writer.add_scalar(f'AUC/{phase}/{f}', val_report['auc'][f], epoch)
    return val_report


if __name__ == '__main__':
    torch.multiprocessing.set_sharing_strategy('file_system')
    parser = argparse.ArgumentParser()
    parser.add_argument('--reader', choices=[MixLeaveReader.__name__], default=MixLeaveReader.__name__)
    parser.add_argument('--model', choices=[ResponseLeaveModel_twotower_tarrein.__name__],
                        default=ResponseLeaveModel_twotower_tarrein.__name__)
    parser.add_argument('--seed', type=int, default=9, help='random seed')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--batch_size', type=int, default=128, help='batch size')
    parser.add_argument('--val_batch_size', type=int, default=128, help='validation batch size')
    parser.add_argument('--test_batch_size', type=int, default=128, help='test batch size')
    parser.add_argument('--save_with_val', action='store_true', help='save when validation check is true')
    parser.add_argument('--epoch', type=int, default=10, help='number of epoch')
    parser.add_argument('--cuda', type=int, default=-1, help='cuda device number; set to -1 (default) if using cpu')
    parser.add_argument('--log_dir', type=str, default='runs/', help='TensorBoard log directory')
    parser.add_argument('--experiment_name', type=str, default=None, help='Experiment name for TensorBoard')
    parser = ResponseLeaveModel_twotower_tarrein.parse_model_args(parser)
    parser = MixLeaveReader.parse_data_args(parser)
    args = parser.parse_args()
    if args.cuda >= 0 and not torch.cuda.is_available():
        parser.error('CUDA unavailable. Set CUDA=-1 to use CPU.')
    print(argparse.Namespace(reader=args.reader, model=args.model))
    print(args)
    utils.set_random_seed(args.seed)
    reader = MixLeaveReader(args)
    if args.epoch < 1 or not len(reader.data['train']) or not len(reader.data['val']):
        raise ValueError('Require positive epochs and nonempty train and validation splits')
    print('data statistics:\n', reader.get_statistics())
    if args.cuda >= 0:
        torch.cuda.set_device(args.cuda)
        device = f'cuda:{args.cuda}'
    else:
        device = 'cpu'
    args.device = device
    model = ResponseLeaveModel_twotower_tarrein(args, reader.get_statistics(), device)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    model.optimizer = optimizer
    if args.experiment_name:
        log_dir = os.path.join(args.log_dir, f'{args.experiment_name}')
    else:
        log_dir = os.path.join(args.log_dir, utils.get_local_time())
    writer = SummaryWriter(log_dir=log_dir)
    print(f'TensorBoard logs will be saved to: {log_dir}')
    try:
        best_auc = {f: 0 for f in model.feedback_types}
        print(f'validation before training:')
        val_report = do_eval(model, reader, args, epoch=0, writer=writer, phase='val')
        print(f'Val result:')
        print(val_report)
        epo = 0
        stop_count = 0
        while epo < args.epoch:
            epo += 1
            print(f'epoch {epo} training')
            model.train()
            reader.set_phase('train')
            train_loader = DataLoader(reader, batch_size=args.batch_size, shuffle=True, pin_memory=device != 'cpu', num_workers=reader.n_worker)
            t1 = time()
            pbar = tqdm(total=len(reader))
            step_loss = []
            step_behavior_loss = {fb: [] for fb in model.feedback_types}
            train_report = {'auc': {}, 'loss': []}
            Y_dict = {f: [] for f in model.feedback_types}
            P_dict = {f: [] for f in model.feedback_types}
            for i, batch_data in enumerate(train_loader):
                optimizer.zero_grad()
                wrapped_batch = utils.wrap_batch(batch_data, device=device)
                out_dict = model.do_forward_and_loss(wrapped_batch)
                loss = out_dict['loss']
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite training loss')
                loss.backward()
                step_loss.append(loss.item())
                train_report['loss'].append(loss.item())
                for fb, v in out_dict['behavior_loss'].items():
                    step_behavior_loss[fb].append(v)
                optimizer.step()
                for j, f in enumerate(model.feedback_types):
                    Y_dict[f].append(wrapped_batch[f].view(-1).detach().cpu().numpy())
                    P_dict[f].append(out_dict['preds'][:, :, j].view(-1).detach().cpu().numpy())
                pbar.update(len(batch_data['user_id']))
                if i % 50 == 0:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                if i % 100 == 0:
                    print(f'Iteration {i}, loss: {np.mean(step_loss[-100:])}')
                    print({fb: np.mean(v[-100:]) for fb, v in step_behavior_loss.items()})
                    if writer is not None:
                        global_step = (epo - 1) * len(train_loader) + i
                        writer.add_scalar('Loss/train_batch', np.mean(step_loss[-100:]), global_step)
            pbar.close()
            print('Epoch {}; time {:.4f}'.format(epo, time() - t1))
            train_loss_epoch = np.mean(train_report['loss'])
            for f in model.feedback_types:
                train_report['auc'][f] = compute_auc(Y_dict[f], P_dict[f])
            print(f'Training result:')
            print(f"Loss: {train_loss_epoch}, AUC: {train_report['auc']}")
            if writer is not None:
                writer.add_scalar('Loss/train', train_loss_epoch, epo)
                for f in model.feedback_types:
                    if train_report['auc'][f] is not None:
                        writer.add_scalar(f'AUC/train/{f}', train_report['auc'][f], epo)
                for fb, losses in step_behavior_loss.items():
                    if losses:
                        writer.add_scalar(f'BehaviorLoss/train/{fb}', np.mean(losses), epo)
            t2 = time()
            print(f'epoch {epo} validating')
            val_report = do_eval(model, reader, args, epoch=epo, writer=writer, phase='val')
            print(f'Val result:')
            print(val_report)
            improve = 0
            for f, v in val_report['auc'].items():
                if v is not None and v > best_auc[f]:
                    improve += 1
                    best_auc[f] = v
            # Keep NumPy scalar pickles out of checkpoints loaded with weights_only=True.
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': model.optimizer.state_dict(),
                'reader_stats': model.reader_stats,
                'epoch': epo,
                'train_loss': float(train_loss_epoch),
                'val_loss': float(val_report['loss'][0]),
                'train_auc': train_report['auc'],
                'val_auc': val_report['auc'],
                'best_auc': {k: float(v) for k, v in best_auc.items()},
            }, model.model_path + f'_epoch{epo}.checkpoint')
            print('Model (checkpoint) saved to ' + model.model_path + f'_epoch{epo}' + '.checkpoint')
            if args.save_with_val:
                if epo == 1 or improve >= 1:
                    model.save_checkpoint()
                    stop_count = 0
                else:
                    stop_count += 1
                if stop_count >= 3:
                    break
            else:
                model.save_checkpoint()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if writer is not None:
            writer.close()
            print(f'TensorBoard logs saved to: {log_dir}')
        if 'pbar' in locals():
            pbar.close()
    except KeyboardInterrupt:
        print('Early stop manually')
        exit_here = input('Exit completely without evaluation? (y/n) (default n):')
        if exit_here.lower().startswith('y'):
            print(os.linesep + '-' * 20 + ' END: ' + utils.get_local_time() + ' ' + '-' * 20)
            if writer is not None:
                writer.close()
            exit(1)
