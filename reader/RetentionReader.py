"""One labeled row per completed Mix training session, ordered within user."""
import numpy as np
import pandas as pd

from reader.BaseReader import BaseReader


class RetentionReader(BaseReader):
    @staticmethod
    def parse_data_args(parser):
        parser = BaseReader.parse_data_args(parser)
        parser.set_defaults(data_separator=',', n_worker=0)
        parser.add_argument('--revisit_gap_unit', default='minutes', choices=['minutes', 'hours'])
        parser.add_argument('--val_holdout_per_user', type=int, default=1)
        parser.add_argument('--test_holdout_per_user', type=int, default=2)
        return parser

    def _read_data(self, args):
        val, test = args.val_holdout_per_user, args.test_holdout_per_user
        if min(val, test) < 1:
            raise ValueError('Validation and test each need at least one labeled session per user')
        source = dict(filepath_or_buffer=args.train_file, sep=args.data_separator)
        header = pd.read_csv(**source, nrows=0)
        cols = [c for c in header if c.startswith('session_enc_')]
        self.enc_dim = len(cols)
        features = [f'session_enc_{i}' for i in range(self.enc_dim)]
        if not features or set(cols) != set(features):
            raise ValueError('Expected contiguous session_enc_0 ... session_enc_N columns')
        keys = ['user_id', 'session_id']
        frame = pd.read_csv(**source, usecols=keys + ['revisit_gap'] + features,
                            dtype={k: np.float32 for k in features})
        if frame.empty or frame[keys].isna().any().any() or frame.duplicated(keys).any():
            raise ValueError('Expected nonempty data and unique user/session keys')
        self.features = frame[features].to_numpy(dtype=np.float32)
        self.targets = frame['revisit_gap'].to_numpy(dtype=np.float32, copy=True)
        if args.revisit_gap_unit == 'minutes':
            self.targets /= 60
        if not np.isfinite(self.targets).all() or not np.isfinite(self.features).all():
            raise ValueError('Missing or non-finite session representation or revisit target')

        # The input file is in training order. Preserve the original order even
        # when users are interleaved or session IDs are randomized.
        users = frame.groupby('user_id', sort=False)
        self.user_ids = users.ngroup().to_numpy() + 1
        self.n_users = users.ngroups
        size = users['session_id'].transform('size').to_numpy()
        tail = users.cumcount(ascending=False).to_numpy()
        # Keep at least half of each eligible user's labels for training.
        eligible = size >= 2 * (val + test)
        self.data = {
            'train': np.flatnonzero(eligible & (tail >= val + test)),
            'val': np.flatnonzero(eligible & (tail >= test) & (tail < val + test)),
            'test': np.flatnonzero(eligible & (tail < test)),
        }
        if not len(self.data['train']):
            raise ValueError(f'Need a user with at least {2 * (val + test)} labeled sessions')

    def __getitem__(self, idx):
        row = self.data[self.phase][idx]
        return {'user_id': self.user_ids[row], 'sess_encoding': self.features[row],
                'revisit_gap': self.targets[row]}

    def get_statistics(self):
        return {'raw_data_size': len(self.targets),
                'data_size': [len(self.data[k]) for k in ('train', 'val', 'test')],
                'n_user': self.n_users, 'enc_dim': self.enc_dim,
                'input': 'current_session', 'target_unit': 'hours'}
