import torch
import numpy as np
from model.policy.OneStagePolicy import OneStagePolicy
from model.components import DNN
from model.score_func import *

class OneStageHyperPolicy_with_DotScore(OneStagePolicy):

    @staticmethod
    def parse_model_args(parser):
        parser = OneStagePolicy.parse_model_args(parser)
        parser.add_argument('--policy_action_hidden', type=int, nargs='+', default=[128], help='hidden dim of the action net')
        parser.add_argument('--policy_noise_var', type=float, default=0.1, help='hyper action exploration variance')
        parser.add_argument('--policy_noise_clip', type=float, default=1.0, help='hyper action clip bound')
        parser.add_argument('--policy_do_effect_action_explore', action='store_true', help='do exploration on effect action')
        parser.add_argument('--policy_score_chunk_size', type=int, default=0, help='score candidates in chunks to reduce peak GPU memory; 0 disables chunking')
        parser.add_argument('--policy_store_all_scores', action='store_true', help='store full candidate score vector when chunking (higher memory)')
        return parser

    def __init__(self, *input_args):
        args, env = input_args
        self.noise_var = args.policy_noise_var
        self.noise_clip = args.policy_noise_clip
        self.do_effect_action_explore = args.policy_do_effect_action_explore
        self.score_chunk_size = args.policy_score_chunk_size
        self.store_all_scores = args.policy_store_all_scores
        super().__init__(args, env)
        self.hyper_action_dim = self.enc_dim + 1
        self.action_dim = self.hyper_action_dim
        self.effect_action_dim = self.slate_size
        self.hyper_action_layer = DNN(self.state_dim, args.policy_action_hidden, self.hyper_action_dim, dropout_rate=self.dropout_rate, do_batch_norm=True)

    def generate_action(self, state_dict, feed_dict):
        user_state = state_dict['state']
        candidates = feed_dict['candidates']
        epsilon = feed_dict['epsilon']
        do_explore = feed_dict['do_explore']
        batch_wise = feed_dict['batch_wise']
        B = user_state.shape[0]
        do_uniform = np.random.random() < epsilon
        hyper_action_raw = self.hyper_action_layer(user_state).view(B, self.action_dim)
        if do_explore:
            if do_uniform:
                hyper_action = torch.clamp(torch.rand_like(hyper_action_raw) * self.noise_var, -self.noise_clip, self.noise_clip)
            else:
                hyper_action = hyper_action_raw + torch.clamp(torch.rand_like(hyper_action_raw) * self.noise_var, -self.noise_clip, self.noise_clip)
        else:
            hyper_action = hyper_action_raw
        candidate_meta = {k[3:]: v for k, v in candidates.items() if k.startswith('if_')}
        use_precomputed_enc = not batch_wise and 'item_enc' in candidates and (candidates['item_enc'].shape[-1] == self.enc_dim)
        n_candidate = candidates['item_id'].shape[1] if batch_wise else candidates['item_id'].shape[0]
        use_chunk = not batch_wise and self.score_chunk_size > 0 and (n_candidate > self.score_chunk_size)
        if use_chunk:
            best_scores = None
            best_indices = None
            score_chunks = [] if self.store_all_scores else None
            reg = 0
            n_chunk = 0
            for start in range(0, n_candidate, self.score_chunk_size):
                end = min(start + self.score_chunk_size, n_candidate)
                if use_precomputed_enc:
                    chunk_item_enc = candidates['item_enc'][start:end].view(1, -1, self.enc_dim)
                    chunk_reg = 0
                else:
                    chunk_item_id = candidates['item_id'][start:end].to(user_state.device)
                    chunk_meta = {k: v[start:end].to(user_state.device) for k, v in candidate_meta.items()}
                    chunk_item_enc, chunk_reg = self.user_encoder.get_item_encoding(chunk_item_id, chunk_meta, 1)
                chunk_scores = self.get_score(hyper_action, chunk_item_enc, self.enc_dim)
                if score_chunks is not None:
                    score_chunks.append(chunk_scores)
                local_k = min(self.slate_size, chunk_scores.shape[1])
                local_scores, local_indices = torch.topk(chunk_scores, k=local_k, dim=1)
                local_indices = local_indices + start
                if best_scores is None:
                    best_scores = local_scores
                    best_indices = local_indices
                else:
                    merged_scores = torch.cat([best_scores, local_scores], dim=1)
                    merged_indices = torch.cat([best_indices, local_indices], dim=1)
                    top_scores, top_pos = torch.topk(merged_scores, k=min(self.slate_size, merged_scores.shape[1]), dim=1)
                    top_indices = torch.gather(merged_indices, 1, top_pos)
                    best_scores = top_scores
                    best_indices = top_indices
                reg = reg + chunk_reg
                n_chunk += 1
            reg = reg / max(n_chunk, 1)
            indices = best_indices
            action_scores = best_scores
            if score_chunks is not None:
                scores = torch.cat(score_chunks, dim=1)
            else:
                scores = None
        else:
            if use_precomputed_enc:
                candidate_item_enc = candidates['item_enc'].view(1, -1, self.enc_dim)
                reg = 0
            else:
                candidate_item_id = candidates['item_id'].to(user_state.device)
                candidate_meta = {k: v.to(user_state.device) for k, v in candidate_meta.items()}
                candidate_item_enc, reg = self.user_encoder.get_item_encoding(candidate_item_id, candidate_meta, B if batch_wise else 1)
            scores = self.get_score(hyper_action, candidate_item_enc, self.enc_dim)
        if self.do_effect_action_explore and do_explore and (scores is not None):
            probs = torch.ones_like(scores) if do_uniform else scores.softmax(dim=1)
            indices = torch.multinomial(probs, self.slate_size, replacement=False)
            action_scores = torch.gather(scores, 1, indices)
            action = (torch.gather(candidates['item_id'], 1, indices) if batch_wise
                      else candidates['item_id'][indices]).detach()
        else:
            if not use_chunk:
                _, indices = torch.topk(scores, k=self.slate_size, dim=1)
                action_scores = torch.gather(scores, 1, indices)
            indices = indices.to(torch.long).clamp(min=0, max=n_candidate - 1)
            if batch_wise:
                action = torch.gather(candidates['item_id'], 1, indices).detach()
            else:
                action = candidates['item_id'][indices].detach()
        reg = reg + self.get_regularization(self.hyper_action_layer)
        out_dict = {'preds': action_scores, 'action': hyper_action, 'indices': indices, 'hyper_action': hyper_action, 'effect_action': action, 'all_preds': scores, 'reg': reg}
        return out_dict

    def get_score(self, hyper_action, candidate_item_enc, item_dim):
        scores = linear_scorer(hyper_action, candidate_item_enc, item_dim)
        return scores

    def forward(self, feed_dict: dict, return_prob=True):
        out_dict = self.get_forward(feed_dict)
        if return_prob:
            if out_dict['all_preds'] is not None:
                out_dict['all_probs'] = torch.softmax(out_dict['all_preds'], dim=1)
                out_dict['probs'] = torch.gather(out_dict['all_probs'], 1, out_dict['indices'])
            else:
                out_dict['probs'] = torch.softmax(out_dict['preds'], dim=1)
        return out_dict
