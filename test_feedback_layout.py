"""Check the feedback blocks before projection in both history encoders."""
from types import SimpleNamespace
import unittest

import torch

from model.policy.BackboneUserEncoder import BackboneUserEncoder
from model.simulator.ResponseLeaveModel_twotower_tarrein import ResponseLeaveModel_twotower_tarrein


class FeedbackLayoutTest(unittest.TestCase):
    def test_channel_history_blocks(self):
        encoder = SimpleNamespace(feedback_types=['click', 'like'], max_len=3,
                                  feedback_dim=2, feedbackEncoder=torch.nn.Identity())
        histories = {'click': torch.tensor([[1, 2, 3], [7, 8, 9]]),
                     'like': torch.tensor([[4, 5, 6], [10, 11, 12]])}
        expected = torch.tensor([[[1, 2], [3, 4], [5, 6]],
                                 [[7, 8], [9, 10], [11, 12]]])
        feed = {'history_' + name: values for name, values in histories.items()}
        for model, inputs in ((ResponseLeaveModel_twotower_tarrein, feed),
                              (BackboneUserEncoder, histories)):
            with self.subTest(model=model.__name__):
                blocks = model.get_response_embedding(encoder, inputs, 2)
                torch.testing.assert_close(blocks, expected)


if __name__ == '__main__':
    unittest.main()
