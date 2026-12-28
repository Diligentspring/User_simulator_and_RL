import numpy as np
import torch
from copy import deepcopy
from torch.utils.data import DataLoader
import torch.nn.functional as F
import utils
from env.BaseRLEnvironment import BaseRLEnvironment

class MixResponseLeaveEnvironment_WholeSession_GPU(BaseRLEnvironment):

    @staticmethod
    def _as_bool(value):
        if isinstance(value, str):
            return value.strip().lower() not in {'0', 'false', 'no', 'off', ''}
        return bool(value)

    @staticmethod
    def parse_model_args(parser):
        parser = BaseRLEnvironment.parse_model_args(parser)
        parser.add_argument('--uirm_log_path', type=str, required=True, help='log path for pretrained ResponseLeave user model')
        parser.add_argument('--slate_size', type=int, default=1, help='number of items per recommendation slate (set 1 for next-item ranking)')
        parser.add_argument('--episode_batch_size', type=int, default=32, help='online environment batch size')
        parser.add_argument('--item_correlation', type=float, default=0.0, help='intra-slate correlation penalty (usually 0 when slate_size=1)')
        parser.add_argument('--single_response', action='store_true', help='use click-only reward weights')
        parser.add_argument('--response_reward_config', type=str, default='', help="custom reward weights, e.g. 'is_click:1,long_view:1,short_view:-1,is_like:0.2,is_comment:0.2,is_forward:0.2,is_follow:0.2,is_leave:0'")
        parser.add_argument('--valid_play_reward_bonus', type=float, default=0.0, help='extra reward added per valid-play item. In MixLeave logs, is_click is derived from ordered_valid_play_cnt_list, so the default signal is is_click.')
        parser.add_argument('--valid_play_reward_response', type=str, default='is_click', help='response channel used as the valid-play indicator for reward bonus')
        parser.add_argument('--valid_play_reward_revenue_only', type=int, default=1, help='set 1 to add valid-play bonus only for revenue/non-natural items')
        parser.add_argument('--valid_play_reward_item_feature', type=str, default='item_type', help='item feature used to identify natural vs revenue items')
        parser.add_argument('--valid_play_reward_natural_value', type=str, default='natural', help='feature value treated as natural traffic; all other values are revenue items')
        parser.add_argument('--leave_threshold', type=float, default=0.5, help='threshold for deterministic leave decision when sample_response=False')
        parser.add_argument('--sample_response', action='store_true', help='sample Bernoulli response from predicted probabilities')
        parser.add_argument('--candidate_meta_on_cpu', action='store_true', help='store candidate item meta features on CPU and move selected actions to GPU on demand')
        parser.add_argument('--candidate_encode_chunk_size', type=int, default=20000, help='chunk size for precomputing candidate item encoding')
        return parser

    def __init__(self, args):
        super(MixResponseLeaveEnvironment_WholeSession_GPU, self).__init__(args)
        self.uirm_log_path = args.uirm_log_path
        self.slate_size = args.slate_size
        self.episode_batch_size = args.episode_batch_size
        self.mix_days = getattr(args, 'mix_days', 3)
        self.simulator_calls = 0
        self.rho = args.item_correlation
        self.single_response = args.single_response
        self.leave_threshold = args.leave_threshold
        self.sample_response = args.sample_response
        self.response_reward_config = args.response_reward_config
        self.valid_play_reward_bonus = float(getattr(args, 'valid_play_reward_bonus', 0.0))
        self.valid_play_reward_response = getattr(args, 'valid_play_reward_response', 'is_click')
        self.valid_play_reward_revenue_only = self._as_bool(getattr(args, 'valid_play_reward_revenue_only', 1))
        self.valid_play_reward_item_feature = getattr(args, 'valid_play_reward_item_feature', 'item_type')
        self.valid_play_reward_natural_value = getattr(args, 'valid_play_reward_natural_value', 'natural')
        self.candidate_meta_on_cpu = args.candidate_meta_on_cpu
        reader, _ = self.get_reader(args.uirm_log_path)
        reader.n_worker = getattr(args, 'n_worker', 0)
        self.reader = reader
        print(self.reader.get_statistics())
        print('Load immediate user response model')
        uirm_stats, uirm_model, _ = self.get_user_model(args.uirm_log_path, args.device)
        if uirm_stats != reader.get_statistics():
            raise ValueError('CSV vocabulary or split differs from the checkpoint. Retrain on the same CSV files.')
        self.immediate_response_stats = uirm_stats
        self.immediate_response_model = uirm_model
        self.max_hist_len = uirm_stats['max_seq_len']
        self.response_types = uirm_stats['feedback_type']
        self.response_dim = len(self.response_types)
        self.response_weights = self._build_response_weights(args)
        self.leave_idx = self.response_types.index('is_leave') if 'is_leave' in self.response_types else self.response_dim - 1
        self.valid_play_reward_idx = None
        if self.valid_play_reward_bonus != 0:
            if self.valid_play_reward_response not in self.response_types:
                raise ValueError(f'valid_play_reward_response={self.valid_play_reward_response} not in response_types={self.response_types}')
            self.valid_play_reward_idx = self.response_types.index(self.valid_play_reward_response)
        self.valid_play_natural_feature_vec = None
        if self.valid_play_reward_bonus != 0 and self.valid_play_reward_revenue_only:
            if self.valid_play_reward_item_feature not in reader.item_vocab:
                raise ValueError(f'valid_play_reward_item_feature={self.valid_play_reward_item_feature} not in item_vocab keys={list(reader.item_vocab.keys())}')
            feature_vocab = reader.item_vocab[self.valid_play_reward_item_feature]
            if self.valid_play_reward_natural_value not in feature_vocab:
                raise ValueError(f'valid_play_reward_natural_value={self.valid_play_reward_natural_value} not in item_vocab[{self.valid_play_reward_item_feature}]')
            self.valid_play_natural_feature_vec = torch.tensor(feature_vocab[self.valid_play_reward_natural_value], dtype=torch.float, device=self.device)
        print('Setup candidate item pool')
        self.n_candidate = len(reader.items)
        self.candidate_iids = torch.arange(1, self.n_candidate + 1, device=self.device)
        self.itemid_to_candidate_idx = torch.arange(self.n_candidate + 1, device=self.device) - 1
        # Gather compact codes first. Expanding the entire Mix catalog to one-hot
        # vectors and caching all its embeddings would waste several gigabytes.
        self.meta_device = 'cpu' if self.candidate_meta_on_cpu else self.device
        self.codes = {f: torch.from_numpy(v[1:]).to(self.meta_device) for f, v in reader.item_codes.items()}
        self.tables = {f: torch.from_numpy(v).to(self.meta_device) for f, v in reader.item_tables.items()}
        self.gt_state_dim = self.immediate_response_model.state_dim
        self.action_dim = self.slate_size
        self.observation_space = self.reader.get_statistics()
        self.action_space = self.n_candidate

    def candidate_features(self, indices):
        indices = indices.to(self.meta_device)
        return {f'if_{f}': self.tables[f][codes[indices].long()].to(self.device)
                for f, codes in self.codes.items()}

    def _build_response_weights(self, args):
        if args.single_response:
            response_weights = torch.zeros(self.response_dim, device=args.device)
            if 'is_click' in self.response_types:
                response_weights[self.response_types.index('is_click')] = 1.0
            else:
                response_weights[0] = 1.0
            return response_weights
        default_map = {'is_click': 1.0, 'long_view': 1.0, 'short_view': -1.0, 'is_like': 0.5, 'is_comment': 0.5, 'is_forward': 0.5, 'is_follow': 0.5, 'is_leave': 0.0}
        if len(args.response_reward_config.strip()) > 0:
            for kv in args.response_reward_config.split(','):
                kv = kv.strip()
                if not kv:
                    continue
                key, val = kv.split(':')
                default_map[key.strip()] = float(val.strip())
        weights = [float(default_map.get(f, 1.0)) for f in self.response_types]
        return torch.tensor(weights, dtype=torch.float, device=args.device)

    def get_revenue_item_mask(self, action):
        action = torch.clamp(action.to(torch.long).to(self.device), min=0, max=self.n_candidate - 1)
        meta_key = f'if_{self.valid_play_reward_item_feature}'
        item_feature = self.candidate_features(action)[meta_key]
        natural_vec = self.valid_play_natural_feature_vec.view(*[1] * (item_feature.dim() - 1), -1)
        is_natural = torch.sum(torch.abs(item_feature.float() - natural_vec), dim=-1) < 1e-06
        return (~is_natural).float()

    def compute_response_reward(self, response, action=None, valid_play_mask=None):
        point_reward = response * self.response_weights.view(1, 1, -1)
        combined_reward = torch.sum(point_reward, dim=2)
        if self.valid_play_reward_bonus != 0:
            valid_play = response[:, :, self.valid_play_reward_idx].float()
            if self.valid_play_reward_revenue_only:
                if valid_play_mask is None:
                    if action is None:
                        raise ValueError('action is required when valid_play_reward_revenue_only=1')
                    valid_play_mask = self.get_revenue_item_mask(action)
                valid_play = valid_play * valid_play_mask.to(response.device).float()
            combined_reward = combined_reward + self.valid_play_reward_bonus * valid_play
        return torch.mean(combined_reward, dim=1)

    def get_candidate_info(self, feed_dict):
        indices = feed_dict['indices'] if 'indices' in feed_dict else self.candidate_iids - 1
        return {'item_id': self.candidate_iids[indices], **self.candidate_features(indices)}

    def get_observation_from_batch(self, sample_batch):
        sample_batch = utils.wrap_batch(sample_batch, device=self.device)
        profile = {'user_id': sample_batch['user_id']}
        for k, v in sample_batch.items():
            if 'uf_' in k:
                profile[k] = v
        if 'ad_proportion_range' in sample_batch:
            profile['ad_proportion_range'] = sample_batch['ad_proportion_range'].to(torch.float)
        history = {'history': sample_batch['history']}
        for k, v in sample_batch.items():
            if 'history_' in k:
                history[k] = v
        return {'user_profile': profile, 'user_history': history}

    def reset(self, params=None):
        BS = (params or {}).get('batch_size', self.episode_batch_size)
        self.episode_batch_size = BS
        self.reader.set_phase('train')
        if len(self.reader) < BS:
            raise ValueError('TRANSITION_BS exceeds the number of training examples')
        self.batch_iter = self.get_new_iterator(BS)
        sample_info = next(self.batch_iter)
        self.sample_batch = self.get_observation_from_batch(sample_info)
        self.current_observation = self.sample_batch
        self.current_step = torch.zeros(BS, device=self.device)
        self.nonorganic_count = torch.zeros_like(self.current_step)
        # Upper edges in dataset/public_schema.py, in public code order.
        edges = {
            3: [.0357, .375, .5, .429, .314, .241, .471, .571, 1., .15],
            21: [.05, .333, .517, .438, .25, .386, .167, .486, .586, 1.],
        }[self.mix_days]
        vocab = self.reader.ad_pro_range_vocab['ad_proportion_range']
        order = sorted(range(len(edges)), key=edges.__getitem__)
        self.context_edges = torch.tensor([edges[i] for i in order[:-1]], device=self.device)
        self.context_table = torch.stack([
            torch.as_tensor(vocab.get(i, [0.] * len(vocab)), dtype=torch.float32, device=self.device)
            for i in order
        ])
        self.current_sample_head_in_batch = BS
        self.current_temper = torch.ones(BS).to(self.device) * self.initial_temper
        self.current_sum_reward = torch.zeros(BS).to(self.device)
        self.env_history = {'step': [0.0], 'leave': [], 'temper': [], 'coverage': [], 'ILD': [], 'leave_prob': []}
        return deepcopy(self.current_observation)

    def step(self, step_dict):
        with torch.no_grad():
            action = step_dict['action'].to(torch.long)
            action = torch.clamp(action, min=0, max=self.n_candidate - 1)
            # Each rollout starts a fresh session with the sampled prior history.
            # Include the chosen item in the current prefix, never its logged alternative.
            codes = self.codes['item_type'][action.to(self.meta_device)]
            self.nonorganic_count += (codes != self.reader.natural_code).sum(dim=1).to(self.device)
            share = self.nonorganic_count / ((self.current_step + 1) * self.slate_size)
            self.current_observation['user_profile']['ad_proportion_range'] = self.context_table[
                torch.bucketize(share, self.context_edges)
            ]
            response_dict = self.get_response(step_dict)
            response = response_dict['immediate_response']
            done_mask = self.get_leave_signal(None, None, response_dict)
            done_mask |= self.current_step + 1 >= self.max_step_per_episode
            response_dict['done'] = done_mask
            update_info = self.update_observation(None, action, response, done_mask, update_current=True)
            self.current_step = self.current_step + 1
            n_leave = int(done_mask.sum().item())
            self.env_history['leave'].append(n_leave)
            self.env_history['temper'].append(torch.mean(self.current_temper).item())
            self.env_history['coverage'].append(response_dict['coverage'])
            self.env_history['ILD'].append(response_dict['ILD'])
            self.env_history['leave_prob'].append(torch.mean(response_dict['leave_prob']).item())
            if n_leave > 0:
                final_steps = self.current_step[done_mask].detach().cpu().numpy()
                for fst in final_steps:
                    self.env_history['step'].append(fst)
                if self.current_sample_head_in_batch + n_leave < self.episode_batch_size:
                    head = self.current_sample_head_in_batch
                    tail = self.current_sample_head_in_batch + n_leave
                    for obs_key in ['user_profile', 'user_history']:
                        for k, v in self.sample_batch[obs_key].items():
                            self.current_observation[obs_key][k][done_mask] = v[head:tail]
                    self.current_sample_head_in_batch += n_leave
                else:
                    sample_info = self.sample_new_batch_from_reader()
                    self.sample_batch = self.get_observation_from_batch(sample_info)
                    for obs_key in ['user_profile', 'user_history']:
                        for k, v in self.sample_batch[obs_key].items():
                            self.current_observation[obs_key][k][done_mask] = v[:n_leave]
                    self.current_sample_head_in_batch = n_leave
                self.nonorganic_count[done_mask] = 0
                self.current_step[done_mask] *= 0
                self.current_temper[done_mask] *= 0
                self.current_temper[done_mask] += self.initial_temper
            else:
                self.env_history['step'].append(self.env_history['step'][-1])
        return (deepcopy(self.current_observation), response_dict, update_info)

    def get_response(self, step_dict):
        action = step_dict['action'].to(torch.long)
        action = torch.clamp(action, min=0, max=self.n_candidate - 1)
        coverage = len(torch.unique(action))
        B = action.shape[0]
        batch = {'item_id': self.candidate_iids[action]}
        batch.update(self.current_observation['user_profile'])
        batch.update(self.current_observation['user_history'])
        batch.update(self.candidate_features(action))
        if 'ad_proportion_range' not in batch:
            ad_pro_dim = int(self.reader.get_statistics().get('ad_pro_dim', 0))
            if ad_pro_dim > 0:
                batch['ad_proportion_range'] = torch.zeros(B, ad_pro_dim, dtype=torch.float, device=self.device)
        out_dict = self.immediate_response_model(batch)
        self.simulator_calls += 1
        prob = out_dict['probs']
        corr_factor = prob.new_zeros((B, self.slate_size))
        if self.slate_size > 1:
            meta = {k[3:]: v for k, v in batch.items() if k.startswith('if_')}
            item_enc, _ = self.immediate_response_model.get_item_encoding(batch['item_id'], meta, B)
            corr_factor = self.get_intra_slate_similarity(F.normalize(item_enc, dim=-1))
        point_scores = prob - corr_factor.view(B, self.slate_size, 1) * self.rho
        point_scores[point_scores < 0] = 0
        point_scores[point_scores > 1] = 1
        if self.sample_response:
            response = torch.bernoulli(point_scores).detach()
        else:
            response = point_scores.detach()
        leave_prob = point_scores[:, :, self.leave_idx]
        response_dict = {'immediate_response': response, 'user_state': out_dict['state'], 'coverage': coverage, 'ILD': 1 - torch.mean(corr_factor).item(), 'leave_prob': leave_prob}
        if self.valid_play_reward_bonus != 0:
            response_dict['valid_play_reward_bonus'] = self.valid_play_reward_bonus
            valid_play_signal = response[:, :, self.valid_play_reward_idx]
            if self.valid_play_reward_revenue_only:
                revenue_item_mask = self.get_revenue_item_mask(action)
                response_dict['revenue_item_mask'] = revenue_item_mask.detach()
                valid_play_signal = valid_play_signal * revenue_item_mask
            response_dict['valid_play_signal'] = valid_play_signal.detach()
        return response_dict

    def get_leave_signal(self, user_state, action, response_dict):
        leave_prob = response_dict['leave_prob']
        response = response_dict['immediate_response']
        if self.sample_response:
            leave_mask = response[:, :, self.leave_idx] > 0.5
            done_mask = torch.any(leave_mask, dim=1)
        else:
            done_mask = torch.mean(leave_prob, dim=1) > self.leave_threshold
        return done_mask

    def get_intra_slate_similarity(self, action_item_encoding):
        B, L, d = action_item_encoding.shape
        pair_similarity = torch.mean(action_item_encoding.view(B, L, 1, d) * action_item_encoding.view(B, 1, L, d), dim=-1)
        point_similarity = torch.mean(pair_similarity, dim=-1)
        return point_similarity

    def update_observation(self, user_state, action, response, done_mask, update_current=True):
        action = action.to(torch.long)
        action = torch.clamp(action, min=0, max=self.n_candidate - 1)
        action_dev = action.to(self.device)
        B = action.shape[0]
        rec_list = self.candidate_iids[action_dev]
        old_history = self.current_observation['user_history']
        max_H = self.max_hist_len
        L = old_history['history_length'][:B] + self.slate_size
        L[L > max_H] = max_H
        new_history = {'history': torch.cat((old_history['history'][:B], rec_list), dim=1)[:, -max_H:], 'history_length': L}
        for k, meta_features in self.candidate_features(action_dev).items():
            previous_meta = old_history[f'history_{k}'][:B].view(B, max_H, -1)
            new_history[f'history_{k}'] = torch.cat((previous_meta, meta_features), dim=1)[:, -max_H:, :].view(B, -1)
        for i, R in enumerate(self.immediate_response_model.feedback_types):
            k = f'history_{R}'
            new_history[k] = torch.cat((old_history[k][:B], response[:, :, i]), dim=1)[:, -max_H:]
        if update_current:
            for k, v in new_history.items():
                self.current_observation['user_history'][k][:B] = v
        return {'slate': rec_list, 'updated_observation': {'user_profile': {k: v[:B].clone() for k, v in self.current_observation['user_profile'].items()}, 'user_history': {k: v.clone() for k, v in new_history.items()}}}

    def sample_new_batch_from_reader(self):
        try:
            return next(self.batch_iter)
        except StopIteration:
            self.batch_iter = self.get_new_iterator(self.episode_batch_size)
            return next(self.batch_iter)

    def get_ground_truth_user_state(self, profile, history):
        B = profile['user_id'].shape[0]
        batch_data = {}
        batch_data.update(profile)
        batch_data.update(history)
        gt_state_dict = self.immediate_response_model.encode_state(batch_data, B)
        return gt_state_dict['state'].view(B, 1, self.gt_state_dim)

    def stop(self):
        self.batch_iter = None

    def get_new_iterator(self, B):
        sampler = torch.utils.data.RandomSampler(self.reader, replacement=True)
        return iter(DataLoader(self.reader, batch_size=B, sampler=sampler, drop_last=True,
                               num_workers=self.reader.n_worker))

    def create_observation_buffer(self, buffer_size):
        observation = {'user_profile': {'user_id': torch.zeros(buffer_size).to(torch.long).to(self.device)}, 'user_history': {'history': torch.zeros(buffer_size, self.max_hist_len).to(torch.long).to(self.device), 'history_length': torch.zeros(buffer_size).to(torch.long).to(self.device)}}
        for f, f_dim in self.observation_space['user_feature_dims'].items():
            observation['user_profile'][f'uf_{f}'] = torch.zeros(buffer_size, f_dim).to(torch.float).to(self.device)
        ad_pro_dim = int(self.observation_space.get('ad_pro_dim', 0))
        if ad_pro_dim > 0:
            observation['user_profile']['ad_proportion_range'] = torch.zeros(buffer_size, ad_pro_dim).to(torch.float).to(self.device)
        for f, f_dim in self.observation_space['item_feature_dims'].items():
            observation['user_history'][f'history_if_{f}'] = torch.zeros(buffer_size, f_dim * self.max_hist_len).to(torch.float).to(self.device)
        for f in self.observation_space['feedback_type']:
            observation['user_history'][f'history_{f}'] = torch.zeros(buffer_size, self.max_hist_len).to(torch.float).to(self.device)
        return observation

    def get_report(self, smoothness=10):
        return {k: np.mean(v[-smoothness:]) for k, v in self.env_history.items() if len(v) > 0}
