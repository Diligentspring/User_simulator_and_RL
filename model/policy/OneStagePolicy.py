import torch.nn.functional as F
import torch.nn as nn
import torch
import math
from model.components import DNN
from utils import get_regularization
from model.general import BaseModel
from model.policy.BackboneUserEncoder import BackboneUserEncoder

class OneStagePolicy(BaseModel):

    @staticmethod
    def parse_model_args(parser):
        parser = BackboneUserEncoder.parse_model_args(parser)
        return parser

    def __init__(self, *input_args):
        args, env = input_args
        self.slate_size = env.slate_size
        super().__init__(args, env.reader.get_statistics(), args.device)
        self.display_name = 'OneStagePolicy'
        self.dropout_rate = self.user_encoder.dropout_rate

    def to(self, device):
        new_self = super(OneStagePolicy, self).to(device)
        self.user_encoder.device = device
        self.user_encoder = self.user_encoder.to(device)
        return new_self

    def _define_params(self, args, reader_stats):
        self.user_encoder = BackboneUserEncoder(args, reader_stats)
        self.enc_dim = self.user_encoder.enc_dim
        self.state_dim = self.user_encoder.state_dim
        self.action_dim = self.slate_size
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='none')

    def get_forward(self, feed_dict: dict):
        observation = feed_dict['observation']
        state_dict = self.get_user_state(observation)
        out_dict = self.generate_action(state_dict, feed_dict)
        out_dict['state'] = state_dict['state']
        out_dict['reg'] = state_dict['reg'] + out_dict['reg']
        return out_dict

    def get_user_state(self, observation):
        feed_dict = {}
        feed_dict.update(observation['user_profile'])
        feed_dict.update(observation['user_history'])
        return self.user_encoder.get_forward(feed_dict)

    def get_loss_observation(self):
        return ['loss']

    def generate_action(self, state_dict, feed_dict):
        pass

    def get_loss(self, feed_dict, out_dict):
        pass
