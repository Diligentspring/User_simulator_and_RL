import numpy as np
import pandas as pd
try:
    from tqdm import tqdm
except Exception:

    def tqdm(x, *args, **kwargs):
        return x
import hashlib
from bisect import bisect_left
from reader.BaseReader import BaseReader
from utils import get_onehot_vocab

class MixLeaveReader(BaseReader):

    @staticmethod
    def parse_data_args(parser):
        parser = BaseReader.parse_data_args(parser)
        parser.add_argument('--user_meta_file', type=str, required=True, help='user raw feature file_path')
        parser.add_argument('--item_meta_file', type=str, required=True, help='item raw feature file_path')
        parser.add_argument('--max_hist_seq_len', type=int, default=100, help='maximum history length in the sample')
        parser.add_argument('--val_holdout', type=int, default=1, help='number of holdout records for val set')
        parser.add_argument('--test_holdout', type=int, default=2, help='number of holdout records for test set')
        parser.add_argument('--meta_file_sep', type=str, default=',', help='separater of user/item meta csv file')
        return parser

    def log(self):
        super().log()
        print(f'\tval_holdout: {self.val_holdout}')
        print(f'\ttest_holdout: {self.test_holdout}')

    def __init__(self, args):
        print('initiate Mix Leave Reader')
        self.max_hist_seq_len = args.max_hist_seq_len
        self.val_holdout = args.val_holdout
        self.test_holdout = args.test_holdout
        super().__init__(args)

    def _read_data(self, args):
        print(f'Loading data files')
        self.response_list = ['is_click', 'long_view', 'short_view', 'is_like', 'is_comment', 'is_forward', 'is_follow', 'is_leave']
        self.response_dim = len(self.response_list)
        columns = ['user_id', 'item_id', 'ad_proportion_range'] + self.response_list
        self.log_data = pd.read_csv(args.train_file, sep=args.data_separator, usecols=columns,
                                    dtype={f: np.float32 for f in self.response_list})
        if self.log_data.empty or self.log_data.isna().any().any() or self.max_hist_seq_len < 1:
            raise ValueError('Expected a nonempty interaction log without missing values and a positive history length')
        print('Load item meta data')
        item_meta_file = pd.read_csv(args.item_meta_file, sep=args.meta_file_sep, keep_default_na=False)
        print('Load user meta data')
        user_meta_file = pd.read_csv(args.user_meta_file, sep=args.meta_file_sep, keep_default_na=False)
        self.user_meta = user_meta_file.set_index('user_id').to_dict('index')
        self.users = list(self.log_data['user_id'].unique())
        self.event_users = self.log_data['user_id'].to_numpy()
        self.context = self.log_data['ad_proportion_range'].to_numpy()
        self.feedback = self.log_data[self.response_list].to_numpy()
        self.user_history = self.log_data.groupby('user_id', sort=False).indices
        if not set(self.users).issubset(self.user_meta):
            raise ValueError('Some logged users are missing from user_features.csv')
        self.user_id_vocab = {uid: i + 1 for i, uid in enumerate(self.users)}
        codes, self.items = pd.factorize(self.log_data['item_id'], sort=False)
        self.event_items = codes.astype(np.int32) + 1
        if 'onehot_feat2' not in item_meta_file:
            raise ValueError('Regenerate item_features.csv with the Mix schema 5 converter')
        if not item_meta_file['onehot_feat2'].isin(range(8)).all():
            raise ValueError('Expected item onehot_feat2 codes in 0..7')
        self.selected_item_features = ['item_type', 'onehot_feat2', 'content_type', 'duration', 'onehot_feat0', 'onehot_feat1']
        self.selected_user_features = ['active_degree', 'onehot_feat0', 'onehot_feat1', 'onehot_feat2', 'onehot_feat3', 'onehot_feat4', 'onehot_feat5', 'onehot_feat6', 'onehot_feat7']
        self.user_vocab = get_onehot_vocab(user_meta_file, self.selected_user_features)
        # Split the two public tag namespaces once per distinct pair.
        tags = item_meta_file.pop('tag').astype('category')
        pairs = tags.cat.categories.astype(str)
        if pairs.str.fullmatch(r't1_\d+,t2_\d+').all():
            split = pairs.str.split(',', expand=True)
            for i, name in enumerate(('tag_1', 'tag_2')):
                item_meta_file[name] = split.get_level_values(i).take(tags.cat.codes)
                self.selected_item_features.append(name)
        elif not pairs.str.contains(',').any():
            item_meta_file['tag'] = tags
            self.selected_item_features.append('tag')
        else:
            raise ValueError('Expected Mix tag pairs such as "t1_3,t2_10"')

        # Store one integer per item and field. Index 0 is exclusively padding.
        order = pd.Index(item_meta_file['item_id']).get_indexer(self.items)
        if (order < 0).any():
            raise ValueError('Some logged items are missing from item_features.csv')
        self.item_codes, self.item_tables, self.item_vocab = {}, {}, {}
        for f in self.selected_item_features:
            if f == 'onehot_feat2':
                # Preserve all eight coordinates even for small training subsets.
                codes, values = item_meta_file[f].to_numpy(dtype=np.int32), range(8)
            else:
                codes, values = pd.factorize(item_meta_file[f], sort=False)
            table = np.pad(np.eye(len(values), dtype=np.float32), ((1, 0), (0, 0)))
            self.item_tables[f] = table
            self.item_codes[f] = np.concatenate(([0], codes[order] + 1)).astype(np.int32)
            self.item_vocab[f] = {v: table[i + 1] for i, v in enumerate(values)}
        self.natural_code = next((i for i, v in enumerate(self.item_vocab['item_type'], 1)
                                  if v == 'natural'), -1)
        self.ad_pro_range_vocab = get_onehot_vocab(self.log_data, ['ad_proportion_range'])
        self.ad_pro_dim = len(list(self.ad_pro_range_vocab['ad_proportion_range'].keys()))
        # Detect mismatched CSV order even when feature dimensions happen to agree.
        digest = hashlib.sha256(pd.util.hash_pandas_object(self.items, index=False).to_numpy().tobytes())
        digest.update(pd.util.hash_pandas_object(pd.Index(self.users), index=False).to_numpy().tobytes())
        for vocab in (self.user_vocab, self.item_vocab, self.ad_pro_range_vocab):
            for key, values in vocab.items():
                digest.update(repr((key, list(map(str, values)))).encode())
        # A fresh permutation can change category assignments without changing the vocabulary.
        digest.update(self.item_codes['onehot_feat2'].tobytes())
        self.vocab_hash = digest.hexdigest()
        self.data = self._sequence_holdout(args)
        self.response_neg_sample_rate = self.get_response_weights()
        self.negative_weights = np.asarray(list(self.response_neg_sample_rate.values()), dtype=np.float32)

    def _sequence_holdout(self, args):
        print(f'sequence holdout for users (-1, {args.val_holdout}, {args.test_holdout})')
        if args.val_holdout == 0 and args.test_holdout == 0:
            return {'train': self.log_data.index, 'val': [], 'test': []}
        if args.val_holdout < 0 or args.test_holdout < 0:
            raise ValueError('val_holdout and test_holdout must be non-negative')
        if args.val_holdout + args.test_holdout > 10:
            raise ValueError('The sum of val_holdout and test_holdout cannot exceed 10')
        data = {'train': [], 'val': [], 'test': []}
        train_ratio = (10 - args.val_holdout - args.test_holdout) / 10.0
        val_ratio = args.val_holdout / 10.0
        for u in tqdm(self.users):
            indices = self.user_history[u]
            total_size = len(indices)
            train_end = int(total_size * train_ratio)
            val_end = train_end + int(total_size * val_ratio)
            data['train'].append(indices[:train_end])
            data['val'].append(indices[train_end:val_end])
            data['test'].append(indices[val_end:])
        for k, v in data.items():
            data[k] = np.concatenate(v)
        return data

    def get_response_weights(self):
        ratio = {}
        for f in self.response_list:
            counts = self.log_data[f].iloc[self.data['train']].value_counts()
            ratio[f] = float(counts[1]) / float(counts[0]) if 0 in counts and 1 in counts else 0.2
        return ratio

    def __getitem__(self, idx):
        row_id = self.data[self.phase][idx]
        user_id = self.event_users[row_id]
        iid = int(self.event_items[row_id])
        feedback = self.feedback[row_id]
        record = {'user_id': self.user_id_vocab[user_id], 'item_id': iid}
        record.update(zip(self.response_list, feedback))
        record['loss_weight'] = np.where(feedback == 1, 1., self.negative_weights)
        record.update(self.get_user_meta_data(user_id))
        record.update(self.item_features(iid))
        user_rows = self.user_history[user_id]
        current = bisect_left(user_rows, row_id)
        start = max(0, current - self.max_hist_seq_len)
        H_rowIDs = user_rows[start:current]
        history, hist_length, hist_meta, hist_response = self.get_user_history(H_rowIDs)
        record['history'] = history
        record['history_length'] = hist_length
        for f, v in hist_meta.items():
            record[f'history_{f}'] = v
        for f, v in hist_response.items():
            record[f'history_{f}'] = v
        types = self.item_codes['item_type'][history]
        record['ad_mask'] = ((types != 0) & (types != self.natural_code)).astype(np.int64)
        target_ad_pro = self.context[row_id]
        record['ad_proportion_range'] = self.ad_pro_range_vocab['ad_proportion_range'][target_ad_pro]
        return record

    def get_user_meta_data(self, user_id):
        user_feature_dict = self.user_meta[user_id]
        user_meta_record = {f'uf_{f}': self.user_vocab[f][user_feature_dict[f]] for f in self.selected_user_features}
        return user_meta_record

    def get_item_meta_data(self, item_id):
        return self.item_features(self.items.get_loc(item_id) + 1)

    def item_features(self, ids):
        return {f'if_{f}': self.item_tables[f][self.item_codes[f][ids]]
                for f in self.selected_item_features}

    def get_user_history(self, rows):
        length = len(rows)
        history = np.zeros(self.max_hist_seq_len, dtype=np.int64)
        feedback = np.zeros((self.max_hist_seq_len, self.response_dim), dtype=np.float32)
        if length:
            history[-length:] = self.event_items[rows]
            feedback[-length:] = self.feedback[rows]
        meta = {k: v.reshape(-1) for k, v in self.item_features(history).items()}
        responses = {f: feedback[:, i] for i, f in enumerate(self.response_list)}
        return history, length, meta, responses

    def get_statistics(self):
        stats = {'vocab_hash': self.vocab_hash}
        stats['raw_data_size'] = len(self.log_data)
        stats['data_size'] = [len(self.data['train']), len(self.data['val']), len(self.data['test'])]
        stats['n_user'] = len(self.users)
        stats['n_item'] = len(self.items)
        stats['max_seq_len'] = self.max_hist_seq_len
        stats['user_features'] = self.selected_user_features
        stats['user_feature_dims'] = {f: len(list(v_dict.values())[0]) for f, v_dict in self.user_vocab.items()}
        stats['item_features'] = self.selected_item_features
        stats['item_feature_dims'] = {f: len(list(v_dict.values())[0]) for f, v_dict in self.item_vocab.items()}
        stats['feedback_type'] = self.response_list
        stats['feedback_size'] = self.response_dim
        stats['feedback_negative_sample_rate'] = self.response_neg_sample_rate
        stats['ad_pro_dim'] = self.ad_pro_dim
        return stats
