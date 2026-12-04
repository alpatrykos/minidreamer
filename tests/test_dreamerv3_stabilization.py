"""Stabilization checks, including an independent pinned pre-change implementation."""
import copy
import socket
import subprocess
import sys
import types

import pytest
import torch
from torch import nn

import test_exploration as legacy
import test_discrete_rssm as discrete
from minidreamer.config import load_config
from minidreamer.models.norms import symlog, symexp, twohot_encode, make_norm, make_activation
from minidreamer.models.actor_critic import ValueCritic, DreamerActorCritic
from minidreamer.models.world_model import WorldModel
from minidreamer.models.exploration import LatentDisagreementEnsemble
from minidreamer.remote import runpod

CONFIG = 'configs/dreamer/fourrooms_dreamer_exp5b2_dreamerv3.yaml'
BASE = 'configs/dreamer/fourrooms_dreamer_exp5_discrete_rssm.yaml'


@pytest.fixture
def config():
    cfg = legacy.config.__wrapped__()
    cfg['model'].update(stoch_type='categorical', stoch_categories=32, stoch_classes=32)
    cfg['training']['kl_balance'] = .8
    for section in ('model', 'actor_critic', 'exploration'):
        cfg[section].update(mlp_norm='rmsnorm', mlp_activation='silu')
    cfg['actor_critic'].update(critic_type='twohot', critic_num_bins=255, critic_symlog_low=-20., critic_symlog_high=20.)
    return cfg


def test_inverse_and_clamping():
    x = torch.tensor([0., .5, -.5, 10., -10., 1e6, -1e6])
    torch.testing.assert_close(symexp(symlog(x)), x)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        y = symexp(torch.tensor([-1e30, 0, 1e30], dtype=dtype))
        assert torch.isfinite(y).all() and y[1] == 0


@pytest.mark.parametrize('bins', [torch.linspace(-20, 20, 255), torch.tensor([-3., -1., 0., 2., 4.])])
def test_twohot(bins):
    x = torch.cat([symexp(bins[[0, -1]]), torch.tensor([-1e30, -.5, 0., .5, 1e30])])
    p = twohot_encode(x, bins)
    assert torch.equal(p.sum(-1), torch.ones_like(x))
    assert ((p > 0).sum(-1) <= 2).all()
    torch.testing.assert_close((p * bins).sum(-1), symlog(x).clamp(bins[0], bins[-1]), atol=2e-6, rtol=1e-6)
    assert p[0, 0] == p[1, -1] == p[2, 0] == p[-1, -1] == 1


@pytest.mark.parametrize('bins', [torch.tensor([0.]), torch.tensor([1., 0.]), torch.tensor([0., 0.]), torch.tensor([[0., 1.]]), torch.tensor([0., float('nan')])])
def test_invalid_bins(bins):
    with pytest.raises(ValueError):
        twohot_encode(torch.tensor(0.), bins)


@pytest.mark.parametrize('target', [.8, 2.5])
def test_critic_learning_and_ema(target):
    torch.manual_seed(7)
    ac = DreamerActorCritic(8, 3, hidden_dim=16, critic_type='twohot', mlp_norm='rmsnorm', mlp_activation='silu')
    x = torch.ones(4, 8)
    assert torch.equal(ac.critic(x), torch.zeros(4))
    optimizer = torch.optim.SGD(ac.critic.parameters(), lr=.1)
    last = 0.
    for _ in range(10):
        loss = ac.critic.compute_loss(x, torch.full((4,), target), torch.ones(4))
        optimizer.zero_grad()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in ac.critic.parameters())
        optimizer.step()
        value = ac.critic(x).mean().item()
        assert last < value < target
        last = value
    before = copy.deepcopy(ac.target_critic.state_dict())
    ac.update_target(.5)
    for key, tensor in ac.target_critic.state_dict().items():
        torch.testing.assert_close(tensor, (before[key] + ac.critic.state_dict()[key]) * .5)
    assert torch.equal(ac.target_critic.bins, ac.critic.bins)
    # Decoding must be symexp(E[b]), not E[symexp(b)].
    with torch.no_grad():
        ac.critic.net[-1].bias.copy_(torch.linspace(-1, 1, 255))
    logits = ac.critic.predict_logits(x)
    expected = symexp((logits.softmax(-1) * ac.critic.bins).sum(-1))
    torch.testing.assert_close(ac.critic(x), expected)


def test_norm_propagation(config):
    wm, ac, ensemble = legacy.models(config)
    for module in (wm.rssm.input_net, wm.rssm.prior_net, wm.rssm.posterior_net,
                   wm.reward_head, wm.done_head, ac.actor, ac.critic, *ensemble.heads):
        assert any(isinstance(m, nn.RMSNorm) for m in module.modules())
        assert any(isinstance(m, nn.SiLU) for m in module.modules())
    for module in (wm.encoder, wm.decoder):
        assert not any(isinstance(m, (nn.RMSNorm, nn.SiLU)) for m in module.modules())


@pytest.mark.parametrize('name', ['bad', None, True, 1, []])
def test_invalid_blocks(name):
    with pytest.raises(ValueError): make_norm(name, 8)
    with pytest.raises(ValueError): make_activation(name)


@pytest.mark.parametrize('dim', [0, -1, True, 1.5])
def test_invalid_norm_dimension(dim):
    with pytest.raises(ValueError): make_norm('none', dim)


@pytest.mark.parametrize('key,value', [('critic_type', 'bad'), ('critic_type', True), ('critic_num_bins', 1), ('critic_num_bins', True), ('critic_num_bins', 2.5), ('critic_symlog_low', True), ('critic_symlog_high', True), ('critic_symlog_low', 20), ('critic_symlog_high', -20), ('critic_symlog_high', float('inf')), ('critic_symlog_low', float('nan')), ('mlp_norm', 'bad'), ('mlp_activation', False)])
def test_invalid_config(config, key, value):
    config['actor_critic'][key] = value
    with pytest.raises(ValueError): DreamerActorCritic.from_config(config, 7)


def test_yaml_numeric_strings(config):
    config['actor_critic'].update(critic_num_bins='255', critic_symlog_low='-2e1', critic_symlog_high='2e1')
    ac = DreamerActorCritic.from_config(config, 7)
    assert ac.critic.bins.shape == (255,)
    assert ac.critic.bins[0] == -20 and ac.critic.bins[-1] == 20


def test_online_resume(config, tmp_path, monkeypatch):
    discrete.test_categorical_online_resume(config, tmp_path, monkeypatch)
    payload = torch.load(tmp_path / 'run/checkpoints/dreamer_latest.pt', weights_only=True)
    for key in ('actor_critic_state', 'explorer_actor_critic_state'):
        assert torch.equal(payload[key]['critic.bins'], torch.linspace(-20, 20, 255))
        assert payload[key]['critic.net.1.weight'].shape == (16,)


@pytest.mark.parametrize('warmup,expected', [(0, 3), (2, 2), (100, 0)])
def test_four_way_isolation(config, monkeypatch, warmup, expected):
    legacy.test_dual_four_way_isolation_and_cadence(config, monkeypatch, warmup, expected)


def test_checkpoint(config, tmp_path, monkeypatch):
    legacy.test_dual_checkpoint_roundtrip(config, tmp_path, 'dual', monkeypatch)


def test_config_parity_and_offline_dry_run(tmp_path, monkeypatch):
    cfg, base = load_config(CONFIG), load_config(BASE)
    cfg['project']['name'] = base['project']['name']
    for section in ('model', 'actor_critic', 'exploration'):
        cfg[section].pop('mlp_norm'); cfg[section].pop('mlp_activation')
    for key in ('critic_type', 'critic_num_bins', 'critic_symlog_low', 'critic_symlog_high'):
        cfg['actor_critic'].pop(key)
    assert cfg == base
    def blocked(*a, **k): raise AssertionError('Network attempted')
    monkeypatch.setattr(socket, 'socket', blocked)
    monkeypatch.setattr(runpod, 'RunPodClient', blocked)
    args = runpod.build_arg_parser().parse_args(['--remote-config', 'configs/remote/runpod_dreamer.yaml',
        '--config', CONFIG, '--seeds', '0,1,2', '--output-dir', str(tmp_path),
        '--run-name', 'exp5b2-3seed-dry', '--dry-run'])
    assert len(runpod.run_remote_training(args)['jobs']) == 3


@pytest.mark.parametrize('explicit_defaults', [False, True])
@pytest.mark.parametrize('stoch_type', ['gaussian', 'categorical'])
def test_pinned_legacy_bit_exact(stoch_type, explicit_defaults, monkeypatch):
    """Compare against actual main d51b5ed code, including RNG and gradients."""
    cfg = legacy.config.__wrapped__()
    cfg['model'].update(stoch_type=stoch_type, stoch_categories=4, stoch_classes=4)
    def evaluate(classes):
        torch.manual_seed(123)
        wm, ac, ensemble = [c.from_config(cfg, 7) for c in classes]
        state = [copy.deepcopy(m.state_dict()) for m in (wm, ac, ensemble)]
        init_rng = torch.get_rng_state().clone()
        out = ac.imagine_rollout(wm, wm.initial_state(3), explorer=ensemble, intrinsic_weight=.02)
        (out['actor_loss'] + out['critic_loss']).backward()
        features = torch.randn(3, wm.feature_dim)
        actions = torch.zeros(3, dtype=torch.long)
        loss = ensemble(features, actions).square().sum()
        loss.backward()
        obs = torch.rand(2, 3, 3, 64, 64)
        prediction = wm.observe_sequence(obs, torch.zeros(2, 2, dtype=torch.long))
        wm_loss = prediction.reward_pred.square().sum() + prediction.reconstructions.square().mean()
        wm_loss.backward()
        gradients = [[p.grad.clone() if p.grad is not None else None for p in m.parameters()] for m in (wm, ac, ensemble)]
        return state, init_rng, out, loss, wm_loss, gradients, torch.get_rng_state()
    if explicit_defaults:
        for section in ('model', 'actor_critic', 'exploration'):
            cfg[section].update(mlp_norm='none', mlp_activation='elu')
        cfg['actor_critic']['critic_type'] = 'mse'
    current = evaluate((WorldModel, DreamerActorCritic, LatentDisagreementEnsemble))
    for section in ('model', 'actor_critic', 'exploration'):
        cfg[section].pop('mlp_norm', None)
        cfg[section].pop('mlp_activation', None)
    cfg['actor_critic'].pop('critic_type', None)
    with monkeypatch.context() as patch:
        for name in ('rssm', 'heads', 'world_model', 'actor_critic', 'exploration'):
            full = 'minidreamer.models.' + name
            source = subprocess.check_output(['git', 'show', 'd51b5edeacca9f6b7a681190e290ebb61aa1393a:src/minidreamer/models/' + name + '.py'], text=True)
            module = types.ModuleType(full)
            patch.setitem(sys.modules, full, module)
            exec(compile(source, full, 'exec'), module.__dict__)
        reference = evaluate((sys.modules['minidreamer.models.world_model'].WorldModel,
                              sys.modules['minidreamer.models.actor_critic'].DreamerActorCritic,
                              sys.modules['minidreamer.models.exploration'].LatentDisagreementEnsemble))
    legacy.assert_nested_equal(current, reference)


def test_weighted_loss_formulas():
    features = torch.randn(3, 8)
    targets = torch.tensor([.8, 2.5, -1.])
    weights = torch.tensor([1., .3, 0.])
    for mode in ('mse', 'twohot'):
        critic = ValueCritic(8, hidden_dim=16, critic_type=mode)
        if mode == 'mse':
            expected = (weights * (critic(features) - targets).pow(2)).sum() / weights.sum().clamp_min(1.)
        else:
            ce = -(twohot_encode(targets, critic.bins) * critic.predict_logits(features).float().log_softmax(-1)).sum(-1)
            expected = (weights * ce).sum() / weights.sum().clamp_min(1.)
        assert torch.equal(critic.compute_loss(features, targets, weights), expected)
        assert critic.compute_loss(features, targets, torch.zeros_like(weights)) == 0


def test_layernorm():
    norm = make_norm('layernorm', 8)
    assert isinstance(norm, nn.LayerNorm) and norm.eps == 1e-4
