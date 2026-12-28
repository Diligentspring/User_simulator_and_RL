"""Check the schema 5 item code, padding, history and user namespace."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from reader.MixLeaveReader import MixLeaveReader


class ItemFeatureTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        self.item_file = root / 'items.csv'
        self.args = MixLeaveReader.parse_data_args(ArgumentParser()).parse_args([
            '--train_file', str(root / 'events.csv'), '--data_separator', ',',
            '--item_meta_file', str(self.item_file), '--user_meta_file', str(root / 'users.csv'),
            '--max_hist_seq_len', '3'])
        pd.DataFrame({'user_id': [1], 'active_degree': ['low'],
                      **{f'onehot_feat{i}': [0] for i in range(8)}}).to_csv(self.args.user_meta_file, index=False)
        pd.DataFrame({'user_id': [1] * 10, 'item_id': [2, 3] * 5, 'ad_proportion_range': 0,
                      **{key: [1, 0] * 5 for key in ['is_click', 'long_view', 'short_view',
                          'is_like', 'is_comment', 'is_forward', 'is_follow', 'is_leave']}
                      }).to_csv(self.args.train_file, index=False)
        self.items = pd.DataFrame({'item_id': [3, 2], 'item_type': 'natural', 'content_type': 'photo',
                                   'duration': 'short', 'tag': 't1_1,t2_3', 'onehot_feat0': 0,
                                   'onehot_feat1': 0, 'onehot_feat2': [7, 0]})

    def read(self, items):
        items.to_csv(self.item_file, index=False)
        return MixLeaveReader(self.args)

    def test_independent_codes(self):
        reader = self.read(self.items)
        first, second = reader[0], reader[1]
        np.testing.assert_array_equal(first['if_onehot_feat2'], np.eye(8)[0])
        np.testing.assert_array_equal(second['if_onehot_feat2'], np.eye(8)[7])
        np.testing.assert_array_equal(second['uf_onehot_feat2'], [1])
        history = second['history_if_onehot_feat2'].reshape(3, 8)
        np.testing.assert_array_equal(history[:2], np.zeros((2, 8)))
        np.testing.assert_array_equal(history[-1], first['if_onehot_feat2'])
        switched = self.read(self.items.assign(onehot_feat2=[0, 7]))
        self.assertNotEqual(reader.vocab_hash, switched.vocab_hash)

    def test_invalid_codes(self):
        with self.assertRaisesRegex(ValueError, 'schema 5'):
            self.read(self.items.drop(columns=['onehot_feat2']))
        for invalid in [-1, 8, 0.5, None]:
            with self.subTest(code=invalid), self.assertRaisesRegex(ValueError, 'onehot_feat2'):
                self.read(self.items.assign(onehot_feat2=[invalid, 1]))


if __name__ == '__main__':
    unittest.main()
