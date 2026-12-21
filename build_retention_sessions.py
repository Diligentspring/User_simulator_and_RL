"""Encode completed Mix training sessions with a frozen User Response Model."""
import argparse
from itertools import islice
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch.utils.data import default_collate
from tqdm import tqdm

from env.BaseRLEnvironment import read_simulator_args
from model.simulator.ResponseLeaveModel_twotower_tarrein import ResponseLeaveModel_twotower_tarrein
from reader.MixLeaveReader import MixLeaveReader
from utils import wrap_batch


def labeled_sessions(events, max_length):
    """Yield row positions within each current group, paired with its outgoing gap."""
    ranks = events['model_session_index'].to_numpy()
    targets = events['model_next_gap_ms'].to_numpy(dtype=float)
    for uid, rows in events.groupby('user_id', sort=False).indices.items():
        # Overlapping groups can be interleaved in exposure order. Group by
        # training rank while preserving the original order within each group.
        rows = rows[np.argsort(ranks[rows], kind='stable')]
        rank = ranks[rows]
        if rank[0] != 1 or not np.isin(np.diff(rank), [0, 1]).all():
            raise ValueError('Expected consecutive model_session_index values in training order')
        ends = np.r_[np.flatnonzero(np.diff(rank)), len(rows) - 1]
        gaps = targets[rows]
        # The last group has no successor. Every earlier group has one
        # label on its final row, even if the measured interval is negative.
        if not np.array_equal(np.flatnonzero(~np.isnan(gaps)), ends[:-1]):
            raise ValueError('Expected one outgoing gap at the end of each non-final group')
        start = 0
        for end in ends[:-1]:
            selected = rows[max(start, end + 1 - max_length):end + 1]
            yield (uid, int(rank[end]), gaps[end] / 60_000), selected
            start = end + 1


def encode_input(reader, uid, rows):
    history, length, meta, response = reader.get_user_history(rows)
    sample = dict(user_id=reader.user_id_vocab[uid], history=history, history_length=length)
    sample.update(reader.get_user_meta_data(uid))
    sample.update({'history_' + k: v for k, v in {**meta, **response}.items()})
    return sample


def build(reader, model, events, device, batch_size, path):
    if batch_size < 1 or path.exists():
        raise ValueError('Use a positive batch size and a new output path')
    if not np.array_equal(events['user_id'].to_numpy(), reader.event_users):
        raise ValueError('Session labels and response data have different user order')
    model.eval().requires_grad_(False)
    iterator = labeled_sessions(events, reader.max_hist_seq_len)
    total = int(events.model_next_gap_ms.count())
    if not total:
        raise ValueError('No revisit labels in this log')
    with TemporaryDirectory(dir=path.parent) as temp, torch.inference_mode(), tqdm(total=total) as progress:
        partial = Path(temp) / path.name
        header = True
        while batch := list(islice(iterator, batch_size)):
            keys, positions = zip(*batch)
            samples = [encode_input(reader, key[0], rows) for key, rows in zip(keys, positions)]
            feed = wrap_batch(default_collate(samples), device)
            state = model.encode_state(feed, len(keys))['state'].cpu().numpy()
            if not np.isfinite(state).all():
                raise ValueError('Non-finite session representation')
            frame = pd.DataFrame(keys, columns=['user_id', 'session_id', 'revisit_gap'])
            enc = pd.DataFrame(state, columns=[f'session_enc_{i}' for i in range(state.shape[1])])
            pd.concat([frame, enc], axis=1).to_csv(partial, mode='a', index=False, header=header)
            header = False
            progress.update(len(batch))
        os.link(partial, path)  # Publish only complete files and never overwrite a cache.
    print(f'Wrote {total} labeled sessions to {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('simulator_log', type=Path, help='Response training .model.log')
    parser.add_argument('--checkpoint', type=Path, help='Optional epoch checkpoint from the same run')
    parser.add_argument('--output', type=Path, help='Default: retention_sessions.csv beside log_session.csv')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--device', default='cpu')
    options = parser.parse_args()
    args = read_simulator_args(options.simulator_log)
    path = options.output or Path(args.train_file).with_name('retention_sessions.csv')
    if path.exists():
        parser.error(f'{path} exists. Choose a fresh --output path.')
    checkpoint = options.checkpoint or Path(args.model_path + '.checkpoint')
    if not checkpoint.is_file():
        parser.error(f'Missing {checkpoint}. Finish response training or specify --checkpoint.')
    data = torch.load(checkpoint, map_location='cpu', weights_only=True)
    reader = MixLeaveReader(args)
    stats = reader.get_statistics()
    if data['reader_stats'] != stats:
        raise ValueError('Response checkpoint and training data differ. Check the vocabulary and split.')
    model = ResponseLeaveModel_twotower_tarrein(args, stats, options.device)
    model.load_state_dict(data['model_state_dict'])
    del data
    # The response reader deliberately excludes label columns from its features.
    events = pd.read_csv(args.train_file, sep=args.data_separator,
                         usecols=['user_id', 'model_session_index', 'model_next_gap_ms'],
                         dtype={'model_next_gap_ms': float})
    build(reader, model.to(options.device), events, options.device, options.batch_size, path)


if __name__ == '__main__':
    os.umask(0o077)
    main()
