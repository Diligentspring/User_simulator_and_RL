import argparse
import copy
import json
import os
from argparse import Namespace
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import utils
from env import MixResponseLeaveEnvironment_WholeSession_GPU
from model.policy.OneStageHyperPolicy_with_DotScore import OneStageHyperPolicy_with_DotScore

def parse_hidden_dims(dim_str):
    tokens = dim_str.replace(',', ' ').replace(';', ' ').replace('\t', ' ').strip().split()
    return [int(x) for x in tokens if len(x.strip()) > 0]

class QNetwork(nn.Module):

    def __init__(self, state_dim, action_dim, hidden_dims):
        super().__init__()
        dims = [state_dim + action_dim] + hidden_dims + [1]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.net(x).view(-1)

def build_env_args(args):
    return Namespace(device=args.device, max_step_per_episode=args.max_step_per_episode, initial_temper=args.initial_temper, uirm_log_path=args.uirm_log_path, slate_size=1, episode_batch_size=args.transition_batch_size, item_correlation=0.0, single_response=False, response_reward_config=args.response_reward_config, valid_play_reward_bonus=args.valid_play_reward_bonus, valid_play_reward_response=args.valid_play_reward_response, valid_play_reward_revenue_only=args.valid_play_reward_revenue_only, valid_play_reward_item_feature=args.valid_play_reward_item_feature, valid_play_reward_natural_value=args.valid_play_reward_natural_value, leave_threshold=args.leave_threshold, sample_response=args.rl_mode == 'simulator', mix_days=args.mix_days, n_worker=args.n_worker, candidate_meta_on_cpu=args.candidate_meta_on_cpu, candidate_encode_chunk_size=args.candidate_encode_chunk_size)

def subset_observation(observation, idx):
    return {'user_profile': {k: v[idx] for k, v in observation['user_profile'].items()}, 'user_history': {k: v[idx] for k, v in observation['user_history'].items()}}

def get_phase_loader(reader, phase, args, shuffle):
    reader.set_phase(phase)
    return DataLoader(reader, batch_size=args.transition_batch_size, shuffle=shuffle, pin_memory=args.device != "cpu", num_workers=args.n_worker)

def build_transition_from_batch(batch_data, env, args):
    wrapped = utils.wrap_batch(batch_data, device=args.device)
    B = wrapped['item_id'].shape[0]
    observation_all = env.get_observation_from_batch(batch_data)
    raw_item_id = wrapped['item_id'].long()
    max_id = env.itemid_to_candidate_idx.shape[0] - 1
    valid = (raw_item_id >= 0) & (raw_item_id <= max_id)
    mapped = env.itemid_to_candidate_idx[raw_item_id.clamp(min=0, max=max_id)]
    valid = valid & (mapped >= 0)
    if not valid.all():
        raise ValueError('Logged item ID outside the current catalog')
    idx = torch.nonzero(valid, as_tuple=False).view(-1)
    action_idx = mapped[idx]
    response = torch.stack([wrapped[f].float() for f in env.response_types], dim=-1).view(B, 1, env.response_dim)
    response = response[idx]
    done = response[:, :, env.leave_idx].view(-1) > 0.5
    reward = env.compute_response_reward(response, action=action_idx.view(-1, 1))
    observation = subset_observation(observation_all, idx)
    old_obs = env.current_observation
    env.current_observation = observation
    update_info = env.update_observation(None, action_idx.view(-1, 1), response, done, update_current=False)
    env.current_observation = old_obs
    next_observation = update_info['updated_observation']
    return {'observation': observation, 'next_observation': next_observation,
            'action_idx': action_idx, 'reward': reward, 'done': done}


@torch.no_grad()
def simulator_step(observation, state_dict, env, actor, args):
    # A shared uniform shortlist bounds the cost for multi-million-item catalogs.
    if args.candidate_pool_size >= env.n_candidate:
        pool = torch.arange(env.n_candidate, device=args.device)
    else:
        pool = torch.randint(env.n_candidate, (args.candidate_pool_size,), device=args.device).unique()
    candidates = env.get_candidate_info({'indices': pool})
    output = actor.generate_action(state_dict, {
        'candidates': candidates, 'do_explore': True, 'epsilon': 0.1,
        'batch_wise': False, 'is_train': True,
    })
    action = pool[output['indices']]
    next_obs, response, _ = env.step({'action': action})
    reward = env.compute_response_reward(response['immediate_response'], action=action)
    return {'observation': observation, 'next_observation': next_obs,
            'action_idx': action.flatten(), 'hyper_action': output['hyper_action'],
            'reward': reward, 'done': response['done']}


def logged_action_to_hyper_action(action_idx, env, actor):
    B = action_idx.shape[0]
    model_device = next(actor.parameters()).device
    action_idx_dev = action_idx.to(model_device)
    item_ids = env.candidate_iids[action_idx_dev]
    item_meta = {k[3:]: v for k, v in env.candidate_features(action_idx_dev).items()}
    with torch.no_grad():
        item_enc, _ = actor.user_encoder.get_item_encoding(item_ids, item_meta, B)
    item_enc = item_enc.view(B, actor.enc_dim).detach()
    bias = torch.zeros(B, 1, device=model_device)
    return torch.cat([item_enc, bias], dim=-1)

def soft_update(src, tgt, tau):
    for p, tp in zip(src.parameters(), tgt.parameters()):
        tp.data.copy_(tau * p.data + (1.0 - tau) * tp.data)

def actor_action_from_state(actor, state):
    return actor.hyper_action_layer(state).view(-1, actor.action_dim)

@torch.no_grad()
def compute_val_loss(reader, env, actor_t, critic_bundle, args, rl_algo):
    loader = get_phase_loader(reader, 'val', args, shuffle=False)
    total_loss = 0.0
    n_val = 0
    algo = rl_algo.upper()
    for batch_data in tqdm(loader, desc='Logged validation'):
        trans = build_transition_from_batch(batch_data, env, args)
        action_idx = trans['action_idx']
        reward = trans['reward']
        done = trans['done']
        n_val += int(action_idx.shape[0])
        state = actor_t.get_user_state(trans['observation'])['state']
        next_state = actor_t.get_user_state(trans['next_observation'])['state']
        behavior_action = logged_action_to_hyper_action(action_idx, env, actor_t)
        if algo == 'TD3':
            q1_t = critic_bundle['q1_t']
            q2_t = critic_bundle['q2_t']
            next_hyper_action = actor_action_from_state(actor_t, next_state)
            target = reward + args.gamma * (~done).float() * torch.min(q1_t(next_state, next_hyper_action), q2_t(next_state, next_hyper_action))
            pred = 0.5 * (q1_t(state, behavior_action) + q2_t(state, behavior_action))
        elif algo == 'DDPG':
            q_t = critic_bundle['q_t']
            next_hyper_action = actor_action_from_state(actor_t, next_state)
            target = reward + args.gamma * (~done).float() * q_t(next_state, next_hyper_action)
            pred = q_t(state, behavior_action)
        else:
            raise ValueError(f'Unsupported rl_agent_class={rl_algo}')
        total_loss += F.mse_loss(pred, target, reduction='sum').item()
    mean_loss = total_loss / n_val if n_val else float('inf')
    return (mean_loss, n_val)

def train(args):
    rl_algo = args.rl_agent_class.upper()
    if rl_algo not in ['TD3', 'DDPG']:
        raise ValueError(f'Unsupported rl_agent_class={args.rl_agent_class}')
    if args.td3_actor_loss_mode not in ['legacy', 'td3bc_adaptive']:
        raise ValueError(f"Unsupported td3_actor_loss_mode={args.td3_actor_loss_mode}, expect one of ['legacy', 'td3bc_adaptive']")
    if rl_algo == 'TD3' and args.td3_actor_loss_mode == 'td3bc_adaptive' and (args.bc_coef > 0):
        print('[WARN] td3_actor_loss_mode=td3bc_adaptive ignores bc_coef; TD3+BC actor objective is -lambda*Q + BC.')
    if args.ddpg_actor_loss_mode not in ['legacy', 'ddpgbc_adaptive']:
        raise ValueError(f"Unsupported ddpg_actor_loss_mode={args.ddpg_actor_loss_mode}, expect one of ['legacy', 'ddpgbc_adaptive']")
    if rl_algo == 'DDPG' and args.ddpg_actor_loss_mode == 'ddpgbc_adaptive' and (args.bc_coef > 0):
        print('[WARN] ddpg_actor_loss_mode=ddpgbc_adaptive ignores bc_coef; DDPG+BC actor objective is -lambda*Q + BC.')
    env = MixResponseLeaveEnvironment_WholeSession_GPU(build_env_args(args))
    reader = env.reader
    print(f'Training {rl_algo} in {args.rl_mode} mode on {args.device}')
    env.current_observation = None
    actor = OneStageHyperPolicy_with_DotScore(args, env).to(args.device)
    actor_t = copy.deepcopy(actor).to(args.device)
    state_dim = actor.state_dim
    action_dim = actor.action_dim
    critic_hidden_dims = parse_hidden_dims(args.critic_hidden_dims)
    critic_bundle = {}
    optim_bundle = {}
    if rl_algo == 'TD3':
        q1 = QNetwork(state_dim, action_dim, critic_hidden_dims).to(args.device)
        q2 = QNetwork(state_dim, action_dim, critic_hidden_dims).to(args.device)
        q1_t = QNetwork(state_dim, action_dim, critic_hidden_dims).to(args.device)
        q2_t = QNetwork(state_dim, action_dim, critic_hidden_dims).to(args.device)
        q1_t.load_state_dict(q1.state_dict())
        q2_t.load_state_dict(q2.state_dict())
        critic_bundle.update({'q1': q1, 'q2': q2, 'q1_t': q1_t, 'q2_t': q2_t})
    elif rl_algo == 'DDPG':
        q = QNetwork(state_dim, action_dim, critic_hidden_dims).to(args.device)
        q_t = QNetwork(state_dim, action_dim, critic_hidden_dims).to(args.device)
        q_t.load_state_dict(q.state_dict())
        critic_bundle.update({'q': q, 'q_t': q_t})
    actor_optim = torch.optim.Adam(actor.parameters(), lr=args.actor_lr, weight_decay=args.actor_weight_decay)
    optim_bundle['actor'] = actor_optim
    if rl_algo == 'TD3':
        optim_bundle['q1'] = torch.optim.Adam(critic_bundle['q1'].parameters(), lr=args.critic_lr, weight_decay=args.critic_weight_decay)
        optim_bundle['q2'] = torch.optim.Adam(critic_bundle['q2'].parameters(), lr=args.critic_lr, weight_decay=args.critic_weight_decay)
    elif rl_algo == 'DDPG':
        optim_bundle['q'] = torch.optim.Adam(critic_bundle['q'].parameters(), lr=args.critic_lr, weight_decay=args.critic_weight_decay)
    best_val = float('inf')
    best_step = -1
    global_step = 0
    n_train_transition = None
    n_val_transition = None
    n_epoch_with_valid_val = 0
    n_epoch_with_finite_val = 0
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    snapshot_paths = []
    if args.save_intermediate_snapshots:
        init_snap_path = f'{args.save_path}_iter0_actor'
        torch.save(actor.state_dict(), init_snap_path)
        snapshot_paths.append(init_snap_path)
        print(f'Saved RL {rl_algo} init actor snapshot -> {init_snap_path}')
    run_config = {'rl_mode': args.rl_mode, 'mix_days': args.mix_days, 'sim_steps': args.sim_steps,
                  'candidate_pool_size': args.candidate_pool_size, 'validation_source': 'logged',
                  'vocab_hash': reader.vocab_hash}
    for epoch in range(args.epochs):
        actor.train()
        actor_t.eval()
        for m in critic_bundle.values():
            m.train()
        if args.rl_mode == 'simulator':
            observation = env.reset()
            train_loader = range(args.sim_steps)
        else:
            train_loader = get_phase_loader(reader, 'train', args, shuffle=True)
        epoch_seen = 0
        pbar = tqdm(train_loader, desc=f'RL {rl_algo} Epoch {epoch + 1}/{args.epochs}')
        for batch_data in pbar:
            if args.rl_mode == 'simulator':
                # Keep the same dropout realization for choosing and learning the action.
                state_dict = actor.get_user_state(observation)
                state_actor = state_dict['state']
                trans = simulator_step(observation, state_dict, env, actor, args)
                observation = trans['next_observation']
            else:
                trans = build_transition_from_batch(batch_data, env, args)
            global_step += 1
            action_idx = trans['action_idx']
            reward = trans['reward']
            done = trans['done']
            B = action_idx.shape[0]
            epoch_seen += int(B)
            if args.rl_mode == 'logged':
                state_actor = actor.get_user_state(trans['observation'])['state']
            state = state_actor.detach()
            if args.rl_mode == 'simulator':
                behavior_action = trans['hyper_action']
            else:
                behavior_action = logged_action_to_hyper_action(action_idx, env, actor)
            with torch.no_grad():
                next_state = actor_t.get_user_state(trans['next_observation'])['state']
            q1_loss_value = 0.0
            q2_loss_value = 0.0
            critic_loss_value = 0.0
            actor_loss_value = 0.0
            bc_loss_value = 0.0
            td3bc_lambda_value = 0.0
            ddpgbc_lambda_value = 0.0
            if rl_algo == 'TD3':
                q1 = critic_bundle['q1']
                q2 = critic_bundle['q2']
                q1_t = critic_bundle['q1_t']
                q2_t = critic_bundle['q2_t']
                q1_optim = optim_bundle['q1']
                q2_optim = optim_bundle['q2']
                with torch.no_grad():
                    noise = (torch.randn((B, action_dim), device=args.device) * args.policy_noise).clamp(-args.noise_clip, args.noise_clip)
                    next_hyper_action = actor_action_from_state(actor_t, next_state) + noise
                    target_q = reward + args.gamma * (~done).float() * torch.min(q1_t(next_state, next_hyper_action), q2_t(next_state, next_hyper_action))
                q1_pred = q1(state, behavior_action)
                q2_pred = q2(state, behavior_action)
                q1_loss = F.mse_loss(q1_pred, target_q)
                q2_loss = F.mse_loss(q2_pred, target_q)
                q1_optim.zero_grad()
                q1_loss.backward()
                nn.utils.clip_grad_norm_(q1.parameters(), args.grad_clip)
                q1_optim.step()
                q2_optim.zero_grad()
                q2_loss.backward()
                nn.utils.clip_grad_norm_(q2.parameters(), args.grad_clip)
                q2_optim.step()
                q1_loss_value = float(q1_loss.item())
                q2_loss_value = float(q2_loss.item())
                if global_step % args.policy_delay == 0:
                    pi_hyper_action = actor_action_from_state(actor, state_actor)
                    q_pi = q1(state_actor, pi_hyper_action)
                    if args.td3_actor_loss_mode == 'td3bc_adaptive':
                        bc_loss = F.mse_loss(pi_hyper_action, behavior_action)
                        q_abs_mean = torch.mean(torch.abs(q_pi.detach()))
                        td3bc_lambda = args.td3bc_alpha / (q_abs_mean + args.td3bc_eps)
                        actor_loss = -td3bc_lambda * q_pi.mean() + bc_loss
                        bc_loss_value = float(bc_loss.item())
                        td3bc_lambda_value = float(td3bc_lambda.item())
                    else:
                        actor_loss = -q_pi.mean()
                        if args.bc_coef > 0:
                            bc_loss = F.mse_loss(pi_hyper_action, behavior_action)
                            actor_loss = actor_loss + args.bc_coef * bc_loss
                            bc_loss_value = float(bc_loss.item())
                    actor_optim.zero_grad()
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), args.grad_clip)
                    actor_optim.step()
                    actor_loss_value = float(actor_loss.item())
                    soft_update(q1, q1_t, args.tau)
                    soft_update(q2, q2_t, args.tau)
                    soft_update(actor, actor_t, args.tau)
            elif rl_algo == 'DDPG':
                q = critic_bundle['q']
                q_t = critic_bundle['q_t']
                q_optim = optim_bundle['q']
                with torch.no_grad():
                    next_hyper_action = actor_action_from_state(actor_t, next_state)
                    target_q = reward + args.gamma * (~done).float() * q_t(next_state, next_hyper_action)
                q_pred = q(state, behavior_action)
                q_loss = F.mse_loss(q_pred, target_q)
                q_optim.zero_grad()
                q_loss.backward()
                nn.utils.clip_grad_norm_(q.parameters(), args.grad_clip)
                q_optim.step()
                critic_loss_value = float(q_loss.item())
                pi_hyper_action = actor_action_from_state(actor, state_actor)
                q_pi = q(state_actor, pi_hyper_action)
                if args.ddpg_actor_loss_mode == 'ddpgbc_adaptive':
                    bc_loss = F.mse_loss(pi_hyper_action, behavior_action)
                    q_abs_mean = torch.mean(torch.abs(q_pi.detach()))
                    ddpgbc_lambda = args.ddpgbc_alpha / (q_abs_mean + args.ddpgbc_eps)
                    actor_loss = -ddpgbc_lambda * q_pi.mean() + bc_loss
                    bc_loss_value = float(bc_loss.item())
                    ddpgbc_lambda_value = float(ddpgbc_lambda.item())
                else:
                    actor_loss = -q_pi.mean()
                    if args.bc_coef > 0:
                        bc_loss = F.mse_loss(pi_hyper_action, behavior_action)
                        actor_loss = actor_loss + args.bc_coef * bc_loss
                        bc_loss_value = float(bc_loss.item())
                actor_optim.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), args.grad_clip)
                actor_optim.step()
                actor_loss_value = float(actor_loss.item())
                soft_update(q, q_t, args.tau)
                soft_update(actor, actor_t, args.tau)
            else:
                raise ValueError(f'Unsupported rl_agent_class={rl_algo}')
            postfix = {}
            if rl_algo == 'TD3':
                postfix = {'q1': q1_loss_value, 'q2': q2_loss_value, 'actor': actor_loss_value, 'bc': bc_loss_value}
                if args.td3_actor_loss_mode == 'td3bc_adaptive':
                    postfix['lam'] = td3bc_lambda_value
            elif rl_algo == 'DDPG':
                postfix = {'q': critic_loss_value, 'actor': actor_loss_value, 'bc': bc_loss_value}
                if rl_algo == 'DDPG' and args.ddpg_actor_loss_mode == 'ddpgbc_adaptive':
                    postfix['lam'] = ddpgbc_lambda_value
            if not all(np.isfinite(v) for v in postfix.values()):
                raise FloatingPointError(f'Non-finite RL loss at update {global_step}')
            pbar.set_postfix(**postfix)
        if not epoch_seen:
            raise RuntimeError('No training transitions')
        if n_train_transition is None:
            n_train_transition = epoch_seen
        actor.eval()
        actor_t.eval()
        for m in critic_bundle.values():
            m.eval()
        mean_val, val_seen = compute_val_loss(reader=reader, env=env, actor_t=actor_t, critic_bundle=critic_bundle, args=args, rl_algo=rl_algo)
        if n_val_transition is None:
            n_val_transition = val_seen
        if val_seen > 0:
            n_epoch_with_valid_val += 1
        else:
            print(f'[WARN][Epoch {epoch + 1}] no valid val transition (likely item-id mapping mismatch between val split and env candidate pool)')
        if not np.isfinite(mean_val):
            raise FloatingPointError('Missing or non-finite validation TD loss')
        n_epoch_with_finite_val += 1
        print(f'[Epoch {epoch + 1}] val_loss={mean_val:.6f}')
        if args.save_intermediate_snapshots and args.snapshot_interval > 0:
            if (epoch + 1) % args.snapshot_interval == 0:
                snap_path = f'{args.save_path}_iter{global_step}_actor'
                torch.save(actor.state_dict(), snap_path)
                snapshot_paths.append(snap_path)
                print(f'Saved RL {rl_algo} actor snapshot -> {snap_path}')
        ckpt = {'rl_agent_class': rl_algo, 'actor_class': 'OneStageHyperPolicy_with_DotScore', 'actor_state_dict': actor.state_dict(), 'actor_target_state_dict': actor_t.state_dict(), 'actor_optimizer_state_dict': actor_optim.state_dict(), 'state_dim': int(state_dim), 'action_dim': int(action_dim), 'n_action': env.n_candidate, 'critic_hidden_dims': critic_hidden_dims, 'policy_action_hidden': [int(x) for x in args.policy_action_hidden], 'state_user_latent_dim': int(args.state_user_latent_dim), 'state_item_latent_dim': int(args.state_item_latent_dim), 'state_transformer_enc_dim': int(args.state_transformer_enc_dim), 'state_transformer_n_head': int(args.state_transformer_n_head), 'state_transformer_d_forward': int(args.state_transformer_d_forward), 'state_transformer_n_layer': int(args.state_transformer_n_layer), 'state_dropout_rate': float(args.state_dropout_rate), 'uirm_log_path': args.uirm_log_path, 'response_reward_config': args.response_reward_config, 'valid_play_reward_bonus': float(args.valid_play_reward_bonus), 'valid_play_reward_response': args.valid_play_reward_response, 'valid_play_reward_revenue_only': int(args.valid_play_reward_revenue_only), 'valid_play_reward_item_feature': args.valid_play_reward_item_feature, 'valid_play_reward_natural_value': args.valid_play_reward_natural_value, 'candidate_meta_on_cpu': bool(args.candidate_meta_on_cpu), 'candidate_encode_chunk_size': int(args.candidate_encode_chunk_size), 'best_val_td': float(best_val if np.isfinite(best_val) else np.nan), 'best_step': int(best_step), 'epoch': int(epoch + 1), 'global_step': int(global_step)}
        if rl_algo == 'TD3':
            ckpt.update({'q1_state_dict': critic_bundle['q1'].state_dict(), 'q2_state_dict': critic_bundle['q2'].state_dict(), 'q1_target_state_dict': critic_bundle['q1_t'].state_dict(), 'q2_target_state_dict': critic_bundle['q2_t'].state_dict(), 'q1_optimizer_state_dict': optim_bundle['q1'].state_dict(), 'q2_optimizer_state_dict': optim_bundle['q2'].state_dict(), 'policy_delay': int(args.policy_delay), 'policy_noise': float(args.policy_noise), 'noise_clip': float(args.noise_clip), 'td3_actor_loss_mode': args.td3_actor_loss_mode, 'td3bc_alpha': float(args.td3bc_alpha), 'td3bc_eps': float(args.td3bc_eps)})
        elif rl_algo == 'DDPG':
            ckpt.update({'q_state_dict': critic_bundle['q'].state_dict(), 'q_target_state_dict': critic_bundle['q_t'].state_dict(), 'q_optimizer_state_dict': optim_bundle['q'].state_dict()})
            if rl_algo == 'DDPG':
                ckpt.update({'ddpg_actor_loss_mode': args.ddpg_actor_loss_mode, 'ddpgbc_alpha': float(args.ddpgbc_alpha), 'ddpgbc_eps': float(args.ddpgbc_eps)})
        ckpt.update(run_config)
        if mean_val < best_val:
            best_val = mean_val
            best_step = global_step
            ckpt['best_val_td'] = float(best_val)
            ckpt['best_step'] = int(best_step)
            torch.save(ckpt, args.save_path + '.checkpoint')
            if args.save_best_actor:
                torch.save(actor.state_dict(), args.save_path + '_best_actor')
            print(f'Saved best RL {rl_algo} checkpoint -> {args.save_path}.checkpoint')
        torch.save(ckpt, args.save_path + '.last.checkpoint')
    if args.save_final_actor:
        torch.save(actor.state_dict(), args.save_path + '_actor')
        print(f'Saved final RL {rl_algo} actor -> {args.save_path}_actor')
    summary = {'rl_agent_class': rl_algo, 'best_val_td': float(best_val) if np.isfinite(best_val) else float('nan'), 'best_val_metric': float(best_val) if np.isfinite(best_val) else float('nan'), 'best_step': int(best_step), 'save_path': args.save_path + '.checkpoint', 'final_actor_path': args.save_path + '_actor', 'best_actor_path': args.save_path + '_best_actor', 'response_reward_config': args.response_reward_config, 'valid_play_reward_bonus': float(args.valid_play_reward_bonus), 'valid_play_reward_response': args.valid_play_reward_response, 'valid_play_reward_revenue_only': int(args.valid_play_reward_revenue_only), 'valid_play_reward_item_feature': args.valid_play_reward_item_feature, 'valid_play_reward_natural_value': args.valid_play_reward_natural_value, 'n_snapshot': int(len(snapshot_paths)), 'snapshot_prefix': args.save_path + '_iter*_actor', 'n_train_transition': int(0 if n_train_transition is None else n_train_transition), 'n_val_transition': int(0 if n_val_transition is None else n_val_transition), 'n_epoch_with_valid_val': int(n_epoch_with_valid_val), 'n_epoch_with_finite_val': int(n_epoch_with_finite_val)}
    if rl_algo == 'TD3':
        summary['td3_actor_loss_mode'] = args.td3_actor_loss_mode
        summary['td3bc_alpha'] = float(args.td3bc_alpha)
        summary['td3bc_eps'] = float(args.td3bc_eps)
    if rl_algo == 'DDPG':
        summary['ddpg_actor_loss_mode'] = args.ddpg_actor_loss_mode
        summary['ddpgbc_alpha'] = float(args.ddpgbc_alpha)
        summary['ddpgbc_eps'] = float(args.ddpgbc_eps)
    summary.update(run_config, global_step=global_step, simulator_calls=env.simulator_calls)
    with open(args.save_path + '.summary.json', 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--uirm_log_path', type=str, required=True)
    parser.add_argument('--save_path', type=str, required=True)
    parser.add_argument('--cuda', type=int, default=0)
    parser.add_argument('--n_worker', type=int, default=0)
    parser.add_argument('--rl_agent_class', type=str, default='TD3', choices=['TD3', 'DDPG'], help='RL algorithm trained with the user simulator environment')
    parser.add_argument('--max_step_per_episode', type=int, default=20)
    parser.add_argument('--initial_temper', type=float, default=20.0)
    parser.add_argument('--response_reward_config', type=str, default='is_click:1,long_view:1,short_view:-1,is_like:0.5,is_comment:0.5,is_forward:0.5,is_follow:0.5,is_leave:0')
    parser.add_argument('--valid_play_reward_bonus', type=float, default=0.0)
    parser.add_argument('--valid_play_reward_response', type=str, default='is_click')
    parser.add_argument('--valid_play_reward_revenue_only', type=int, default=1)
    parser.add_argument('--valid_play_reward_item_feature', type=str, default='item_type')
    parser.add_argument('--valid_play_reward_natural_value', type=str, default='natural')
    parser.add_argument('--leave_threshold', type=float, default=0.5)
    parser.add_argument('--transition_batch_size', type=int, default=256)
    parser.add_argument('--candidate_meta_on_cpu', action='store_true')
    parser.add_argument('--candidate_encode_chunk_size', type=int, default=2000)
    parser = OneStageHyperPolicy_with_DotScore.parse_model_args(parser)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--save_intermediate_snapshots', action='store_true')
    parser.add_argument('--snapshot_interval', type=int, default=1)
    parser.add_argument('--save_best_actor', action='store_true')
    parser.add_argument('--save_final_actor', action='store_true')
    parser.add_argument('--actor_lr', type=float, default=0.0001)
    parser.add_argument('--critic_lr', type=float, default=0.001)
    parser.add_argument('--actor_weight_decay', type=float, default=1e-06)
    parser.add_argument('--critic_weight_decay', type=float, default=1e-06)
    parser.add_argument('--gamma', type=float, default=0.95)
    parser.add_argument('--tau', type=float, default=0.01)
    parser.add_argument('--policy_delay', type=int, default=2)
    parser.add_argument('--policy_noise', type=float, default=0.2)
    parser.add_argument('--noise_clip', type=float, default=0.5)
    parser.add_argument('--td3_actor_loss_mode', type=str, default='legacy', choices=['legacy', 'td3bc_adaptive'], help='TD3 actor objective: legacy uses -Q(+bc_coef*BC), td3bc_adaptive uses -lambda*Q+BC with lambda=alpha/|Q|')
    parser.add_argument('--td3bc_alpha', type=float, default=2.5, help='alpha in TD3+BC adaptive lambda=alpha/(|Q|+eps)')
    parser.add_argument('--td3bc_eps', type=float, default=1e-06, help='numerical epsilon for TD3+BC adaptive lambda')
    parser.add_argument('--ddpg_actor_loss_mode', type=str, default='legacy', choices=['legacy', 'ddpgbc_adaptive'], help='DDPG actor objective: legacy uses -Q(+bc_coef*BC), ddpgbc_adaptive uses -lambda*Q+BC with lambda=alpha/|Q|')
    parser.add_argument('--ddpgbc_alpha', type=float, default=2.5, help='alpha in DDPG+BC adaptive lambda=alpha/(|Q|+eps)')
    parser.add_argument('--ddpgbc_eps', type=float, default=1e-06, help='numerical epsilon for DDPG+BC adaptive lambda')
    parser.add_argument('--bc_coef', type=float, default=0.0)
    parser.add_argument('--grad_clip', type=float, default=5.0)
    parser.add_argument('--critic_hidden_dims', type=str, default='256,64')
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--rl_mode', choices=['simulator', 'logged'], default='simulator')
    parser.add_argument('--sim_steps', type=int, default=1000)
    parser.add_argument('--candidate_pool_size', type=int, default=256)
    parser.add_argument('--mix_days', choices=[3, 21], type=int, default=3)
    args = parser.parse_args()
    if min(args.epochs, args.transition_batch_size, args.policy_delay, args.max_step_per_episode,
           args.candidate_pool_size, args.sim_steps) < 1:
        parser.error('Epochs, batch size, policy delay, candidate count and step counts must be positive')
    if args.rl_mode == 'simulator' and (args.bc_coef or args.td3_actor_loss_mode != 'legacy' or args.ddpg_actor_loss_mode != 'legacy'):
        parser.error('Behavior cloning requires --rl_mode logged')
    if args.rl_mode == 'simulator' and args.rl_agent_class == 'TD3' and args.sim_steps * args.epochs < args.policy_delay:
        parser.error('Increase SIM_STEPS so TD3 can perform an actor update')
    if args.cuda >= 0 and not torch.cuda.is_available():
        parser.error('CUDA unavailable. Set CUDA=-1 to use CPU.')
    if args.cuda >= 0:
        torch.cuda.set_device(args.cuda)
        args.device = f'cuda:{args.cuda}'
    else:
        args.device = 'cpu'
    utils.set_random_seed(args.seed)
    train(args)
if __name__ == '__main__':
    main()
