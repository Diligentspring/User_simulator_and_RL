"""Regress the gap to the next visit from the just-completed session."""
import torch.nn.functional as F

from model.components import DNN
from model.general import BaseModel


class UserRetentionModel(BaseModel):
    @staticmethod
    def parse_model_args(parser):
        parser = BaseModel.parse_model_args(parser)
        parser.set_defaults(loss='mse')
        parser.add_argument('--output_hidden_dims', type=int, nargs='+', default=[128])
        parser.add_argument('--dropout_rate', type=float, default=0.1)
        return parser

    def _define_params(self, args, reader_stats):
        self.sess_emb_dim = reader_stats['enc_dim']
        self.state_dim = self.sess_emb_dim
        self.output_dim = 1
        self.outputModule = DNN(self.sess_emb_dim, args.output_hidden_dims, self.output_dim,
                                dropout_rate=args.dropout_rate, do_batch_norm=True)

    def get_forward(self, feed_dict):
        # The row contains h_t and g_t. Only h_t is available at prediction time.
        state = feed_dict['sess_encoding'].reshape(-1, self.sess_emb_dim)
        return {'preds': self.outputModule(state), 'state': state,
                'reg': self.get_regularization(self.outputModule)}

    def forward(self, feed_dict, return_prob=False):
        # Regression outputs are in hours, including signed gaps for overlapping groups.
        return self.get_forward(feed_dict)

    def get_loss(self, feed_dict, out_dict):
        if self.loss_type != 'mse':
            raise ValueError('Revisit regression requires --loss mse')
        targets = feed_dict['revisit_gap'].reshape(-1, 1).float()
        out_dict['loss'] = F.mse_loss(out_dict['preds'], targets) + self.l2_coef * out_dict['reg']
        return out_dict
