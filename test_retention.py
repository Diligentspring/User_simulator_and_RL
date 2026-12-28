"""Regression checks for session alignment, signed labels and model inputs."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
import torch

from build_retention_sessions import labeled_sessions
from model.simulator.UserRetentionModel import UserRetentionModel
from reader.RetentionReader import RetentionReader


class RetentionTest(unittest.TestCase):
    def test_group_order_and_truncation(self):
        # Group 2 starts before group 1 ends. Keep the last two events of each
        # group independently, including the event carrying its outgoing label.
        events = pd.DataFrame({
            'user_id': [7] * 6 + [8] * 2,
            'model_session_index': [1, 2, 1, 1, 2, 3, 1, 2],
            'model_next_gap_ms': [None, None, None, -60000, 120000, None, 0, None],
        })
        result = [(key, rows.tolist()) for key, rows in labeled_sessions(events, 2)]
        self.assertEqual(result, [((7, 1, -1.), [2, 3]), ((7, 2, 2.), [1, 4]), ((8, 1, 0.), [6])])
        events.loc[3, 'model_next_gap_ms'] = None
        with self.assertRaises(ValueError):
            list(labeled_sessions(events, 2))

    def test_current_row_only(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sessions.csv'
            pd.DataFrame({
                'user_id': [1] * 6 + [2] * 5,
                'session_id': list(range(6)) + list(range(5)),
                'session_enc_0': range(11),
                'session_enc_1': range(11, 22),
                'revisit_gap': [-60, 0, 30, 60, 90, 120] + [0] * 5,
            }).to_csv(path, index=False)
            args = Namespace(train_file=path, data_separator=',', n_worker=0, revisit_gap_unit='minutes',
                             val_holdout_per_user=1, test_holdout_per_user=2, loss='mse',
                             output_hidden_dims=[8], dropout_rate=0.1, l2_coef=0., model_path='')
            reader = RetentionReader(args)
            self.assertEqual(reader.get_statistics()['data_size'], [3, 1, 2])
            self.assertEqual(reader[0]['revisit_gap'], -1.)
            for phase, idx, expected in [('train', 0, 0), ('val', 0, 3), ('test', 1, 5)]:
                reader.set_phase(phase)
                self.assertEqual(reader[idx]['sess_encoding'].tolist(), [expected, expected + 11])

            model = UserRetentionModel(args, reader.get_statistics(), 'cpu').eval()
            current = torch.tensor([reader[1]['sess_encoding'].tolist()])
            with torch.no_grad():
                baseline = model({'sess_encoding': current})
                changed = model({'sess_encoding': current, 'revisit_gap': torch.tensor([999.]),
                                 'history_encoding': torch.zeros(1, 2, 2)})
                torch.testing.assert_close(baseline['state'], current)
                torch.testing.assert_close(baseline['preds'], model.outputModule(current))
                torch.testing.assert_close(baseline['preds'], changed['preds'])


if __name__ == '__main__':
    unittest.main()
