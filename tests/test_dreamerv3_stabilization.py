"""Self-contained stabilization math, legacy compatibility and integration checks."""
import copy
import socket
from pathlib import Path

import pytest
import torch
from torch import nn

import test_exploration as legacy
import test_discrete_rssm as discrete
from minidreamer.config import load_config
from minidreamer.models.norms import symlog, symexp, twohot_encode, make_norm, make_activation
from minidreamer.models.actor_critic import ValueCritic, DreamerActorCritic
from minidreamer.remote import runpod

ROOT = Path(__file__).resolve().parents[1]
CONFIG = str(ROOT / 'configs/dreamer/fourrooms_dreamer_exp5b2_dreamerv3.yaml')
BASE = str(ROOT / 'configs/dreamer/fourrooms_dreamer_exp5_discrete_rssm.yaml')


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
    # The launcher intentionally snapshots its CWD; only this integration needs the source root.
    monkeypatch.chdir(ROOT)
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
    args = runpod.build_arg_parser().parse_args(['--remote-config', str(ROOT / 'configs/remote/runpod_dreamer.yaml'),
        '--config', CONFIG, '--seeds', '0,1,2', '--output-dir', str(tmp_path),
        '--run-name', 'exp5b2-3seed-dry', '--dry-run'])
    assert len(runpod.run_remote_training(args)['jobs']) == 3


@pytest.mark.parametrize('stoch_type', ['gaussian', 'categorical'])
def test_legacy_defaults_bit_exact(stoch_type):
    """Omitted and explicit legacy defaults agree without requiring git history."""
    cfg = legacy.config.__wrapped__()
    cfg['model'].update(stoch_type=stoch_type, stoch_categories=4, stoch_classes=4)
    def evaluate():
        torch.manual_seed(123)
        wm, ac, ensemble = legacy.models(cfg)
        for model in (wm, ac, ensemble):
            assert not any(isinstance(m, (nn.RMSNorm, nn.LayerNorm)) for m in model.modules())
        for net in (wm.reward_head.net, wm.done_head.net, ac.actor.net, ac.critic.net,
                    ac.target_critic.net, *ensemble.heads):
            assert list(net._modules) == ['0', '1', '2', '3', '4']
            assert [type(m) for m in net] == [nn.Linear, nn.ELU, nn.Linear, nn.ELU, nn.Linear]
        assert [type(m) for m in wm.rssm.input_net] == [nn.Linear, nn.ELU]
        for net in (wm.rssm.prior_net, wm.rssm.posterior_net):
            assert [type(m) for m in net] == [nn.Linear, nn.ELU, nn.Linear]
        for critic in (ac.critic, ac.target_critic):
            assert 'bins' not in dict(critic.named_buffers())
            assert critic.net[-1].out_features == 1
            assert torch.count_nonzero(critic.net[-1].weight) > 0
        state = [copy.deepcopy(m.state_dict()) for m in (wm, ac, ensemble)]
        init_rng = torch.get_rng_state().clone()
        out = ac.imagine_rollout(wm, wm.initial_state(3), explorer=ensemble, intrinsic_weight=.02)
        expected = 0.5 * (out['alive_weights'] * (out['critic_values'] - out['lambda_returns']) ** 2).mean()
        assert torch.equal(out['critic_loss'], expected)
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
    omitted = evaluate()
    for section in ('model', 'actor_critic', 'exploration'):
        cfg[section].update(mlp_norm='none', mlp_activation='elu')
    cfg['actor_critic']['critic_type'] = 'mse'
    explicit = evaluate()
    legacy.assert_nested_equal(omitted, explicit)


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


@pytest.mark.parametrize('transform', [symlog, symexp])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_transform_derivative_at_zero(transform, dtype):
    x = torch.tensor([0., -0.], dtype=dtype, requires_grad=True)
    y = transform(x)
    torch.testing.assert_close(y, torch.zeros_like(x))
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x), rtol=0, atol=0)


@pytest.mark.parametrize('transform', [symlog, symexp])
def test_transform_derivative_on_both_sides(transform):
    x = torch.tensor([-2., -.5, .5, 2.], requires_grad=True)
    transform(x).sum().backward()
    magnitude = x.detach().abs()
    expected = (1 + magnitude).reciprocal() if transform is symlog else magnitude.exp()
    torch.testing.assert_close(x.grad, expected)


@pytest.mark.parametrize('bound', [None, '20', True, [], 0, -1, float('nan'), float('inf')])
def test_symexp_invalid_bound(bound):
    with pytest.raises(ValueError):
        symexp(torch.tensor(0.), max_abs=bound)


@pytest.mark.parametrize('dtype', [torch.int64, torch.bool, torch.complex64, 'float32'])
def test_symexp_invalid_output_dtype(dtype):
    with pytest.raises(ValueError):
        symexp(torch.tensor(0.), dtype=dtype)


def test_symexp_default_integer_dtype():
    with pytest.raises(ValueError):
        symexp(torch.tensor(0))


@pytest.mark.parametrize('sign', [-1, 1])
def test_half_critic_extreme_logits(sign):
    critic = ValueCritic(8, hidden_dim=16, critic_type='twohot').half()
    with torch.no_grad():
        critic.net[-1].bias.fill_(-100.)
        critic.net[-1].bias[0 if sign < 0 else -1] = 100.
    values = critic(torch.ones(2, 8, dtype=torch.float16))
    assert values.dtype == torch.float16 and torch.isfinite(values).all()
    assert torch.equal(values, torch.full_like(values, sign * torch.finfo(torch.float16).max))
    wide = symexp(torch.tensor([-20., 20.]), dtype=torch.float64)
    assert wide.dtype == torch.float64 and torch.isfinite(wide).all()


@pytest.mark.parametrize('mode', ['mse', 'twohot'])
def test_loss_detaches_targets(mode):
    critic = ValueCritic(8, hidden_dim=16, critic_type=mode)
    targets = torch.ones(3, requires_grad=True)
    critic.compute_loss(torch.ones(3, 8), targets, torch.ones(3)).backward()
    assert targets.grad is None
    assert any(p.grad is not None for p in critic.parameters())


def test_twohot_rollout_single_critic_forward(config):
    wm, ac, _ = legacy.models(config)
    # Exercise nonuniform predictions and nonzero hidden gradients.
    with torch.no_grad():
        ac.critic.net[-1].weight.normal_(std=.01)
    calls = []
    handle = ac.critic.net.register_forward_hook(lambda *args: calls.append(True))
    try:
        out = ac.imagine_rollout(wm, wm.initial_state(3))
    finally:
        handle.remove()
    assert len(calls) == 1
    features, targets, weights = out['features'][:-1], out['lambda_returns'], out['alive_weights']
    assert torch.equal(out['critic_values'], ac.critic(features))
    expected_loss = ac.critic.compute_loss(features, targets, weights)
    assert torch.equal(out['critic_loss'], expected_loss)
    params = tuple(ac.critic.parameters())
    actual_grad = torch.autograd.grad(out['critic_loss'], params)
    expected_grad = torch.autograd.grad(expected_loss, params)
    for actual, expected in zip(actual_grad, expected_grad):
        assert torch.equal(actual, expected)
    assert not out['critic_values'].requires_grad
