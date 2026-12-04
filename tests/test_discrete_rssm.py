import copy
import json
import socket

import pytest
import torch

import test_exploration as legacy
from minidreamer.config import load_config
from minidreamer.models.rssm import RSSM, RSSMState
from minidreamer.models.world_model import WorldModel
from minidreamer.models.actor_critic import DreamerActorCritic, extract_start_states
from minidreamer.models.exploration import LatentDisagreementEnsemble
from minidreamer.planning.cem import DiscreteCEMPlanner
from minidreamer.remote import runpod
from minidreamer.serialization import load_dreamer_checkpoint, save_dreamer_checkpoint

CONFIG = 'configs/dreamer/fourrooms_dreamer_exp5_discrete_rssm.yaml'


@pytest.fixture
def config():
    cfg = legacy.config.__wrapped__()
    cfg['model'].update(stoch_type='categorical', stoch_categories=32, stoch_classes=32, unimix_ratio=.01)
    cfg['training']['kl_balance'] = .8
    return cfg


def test_shape_propagation():
    cfg = load_config(CONFIG)
    wm = WorldModel.from_config(cfg, 7)
    ac = DreamerActorCritic.from_config(cfg, 7)
    ensemble = LatentDisagreementEnsemble.from_config(cfg, 7)
    assert wm.feature_dim == wm.rssm.feature_dim == ac.feature_dim == 1280
    state = wm.initial_state(2)
    assert state.logits.shape == (2, 32, 32) and state.mean is state.std is None
    assert not state.stoch.any()
    state, _ = wm.rssm.observe(state, None, torch.zeros(2, 256))
    assert wm.decoder(state.features()).shape == (2, 3, 64, 64)
    assert ensemble(state.features(), torch.zeros(2, dtype=torch.long)).shape[-1] == 256
    planner = DiscreteCEMPlanner(wm, 7, horizon=2, candidates=4, elites=2, iterations=1)
    assert 0 <= planner.plan(state[:1]).action < 7
    states = extract_start_states([state, state, state], torch.tensor([[1., 0.], [1., 1.]]), max_states=2)
    assert states.logits.shape == (2, 32, 32)
    assert states.to('cpu').repeat(2).logits.shape == (4, 32, 32)


@pytest.mark.parametrize('sample', [True, False])
def test_one_hot_and_analytic_gradient(sample):
    rssm = RSSM(3, stoch_type='categorical', stoch_categories=3, stoch_classes=5)
    logits = torch.randn(4, 3, 5, requires_grad=True)
    out = rssm.sample_categorical(logits, sample).reshape_as(logits)
    assert torch.all((out == 0) | (out == 1))
    assert torch.equal(out.sum(-1), torch.ones(4, 3))
    if sample:
        weight = torch.randn_like(logits)
        grad, = torch.autograd.grad((out * weight).sum(), logits)
        soft = logits.detach().softmax(-1)
        analytic = .99 * soft * (weight - (soft * weight).sum(-1, keepdim=True))
        torch.testing.assert_close(grad, analytic)
        assert grad.abs().sum() > 0
    else:
        assert torch.equal(out.argmax(-1), logits.argmax(-1))


@pytest.mark.parametrize('unimix', [0., .01])
def test_extreme_logits(unimix):
    rssm = RSSM(3, stoch_type='categorical', unimix_ratio=unimix)
    logits = torch.tensor([100., -100.] * 16).repeat(2, 32, 1).requires_grad_()
    q, p = rssm.categorical_probs(logits), rssm.categorical_probs(-logits)
    assert q.min() >= unimix / 32
    kl = rssm.kl_categorical(q, p)
    assert kl.shape == (2,) and torch.isfinite(kl).all()
    kl.sum().backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize('mode', ['categorical', 'gaussian'])
def test_balancing_isolation_and_per_step_clamp(config, mode):
    config['model']['stoch_type'] = mode
    config['training']['free_nats'] = 0.
    wm = WorldModel.from_config(config, 7)
    # Independent recurrent inputs isolate the distribution branches, including encoder.
    obs = torch.rand(2, 1, 3, 64, 64)
    embed = wm.encode(obs)[:, 0]
    state, prior = wm.rssm.observe(wm.initial_state(2), None, embed)
    from minidreamer.models.world_model import WorldModelOutputs
    if mode == 'categorical':
        args = dict(prior_mean=None, prior_std=None, post_mean=None, post_std=None,
                    prior_logits=prior[0][:, None], post_logits=state.logits[:, None])
    else:
        args = dict(prior_mean=prior[0][:, None], prior_std=prior[1][:, None],
                    post_mean=state.mean[:, None], post_std=state.std[:, None])
    outputs = WorldModelOutputs(states=[state], reward_pred=torch.zeros(2, 1),
                               done_logits=torch.zeros(2, 1), reconstructions=None, **args)
    batch = dict(rewards=torch.zeros(2, 1), done=torch.zeros(2, 1), mask=torch.ones(2, 1))
    losses = wm.compute_losses_from_outputs(outputs, batch, config)
    groups = [list(wm.rssm.prior_net.parameters()), list(wm.rssm.posterior_net.parameters()), list(wm.encoder.parameters())]
    for key, expected in [('kl_dyn', [True, False, False]), ('kl_rep', [False, True, True])]:
        wm.zero_grad(set_to_none=True)
        losses[key].backward(retain_graph=True)
        assert [any(p.grad is not None and p.grad.abs().sum() > 0 for p in group) for group in groups] == expected
    # Make the two batch steps straddle the free-bits threshold.
    if mode == 'categorical':
        outputs.prior_logits = outputs.post_logits.detach().clone()
        outputs.prior_logits[1, :, :, 0] += 10
        raw = wm.rssm.kl_categorical(wm.rssm.categorical_probs(outputs.post_logits), wm.rssm.categorical_probs(outputs.prior_logits))
    else:
        outputs.prior_mean = outputs.post_mean.detach().clone()
        outputs.prior_std = outputs.post_std.detach().clone()
        outputs.prior_mean[1] += 10
        raw = wm.rssm.kl_divergence(outputs.post_mean, outputs.post_std, outputs.prior_mean, outputs.prior_std)
    config['training']['free_nats'] = 1.
    losses = wm.compute_losses_from_outputs(outputs, batch, config)
    torch.testing.assert_close(losses['kl_loss'], raw.clamp_min(1).mean())
    assert not torch.isclose(losses['kl_loss'], raw.mean().clamp_min(1))


@pytest.mark.parametrize('field,value', [
    ('stoch_type', 'bad'), ('stoch_type', True), ('stoch_categories', 0),
    ('stoch_categories', True), ('stoch_categories', 3.5), ('stoch_classes', 1),
    ('stoch_classes', False), ('stoch_classes', '32'), ('unimix_ratio', True),
    ('unimix_ratio', -0.1), ('unimix_ratio', 1.), ('unimix_ratio', float('nan')),
    ('unimix_ratio', float('inf')), ('kl_balance', -.1), ('kl_balance', 1.1),
    ('kl_balance', True), ('kl_balance', float('nan'))])
def test_validation(config, field, value):
    config['training' if field == 'kl_balance' else 'model'][field] = value
    with pytest.raises(ValueError):
        WorldModel.from_config(config, 7)


def test_yaml_numeric_strings(config):
    import yaml
    config['model']['unimix_ratio'] = yaml.safe_load('1e-2')
    config['training']['kl_balance'] = '8e-1'
    assert WorldModel.from_config(config, 7).rssm.unimix_ratio == .01


@pytest.mark.parametrize('mode', ['categorical', 'gaussian'])
def test_recurrent_gradient_isolation(config, mode):
    config['model']['stoch_type'] = mode
    config['training']['free_nats'] = 0.
    wm = WorldModel.from_config(config, 7)
    batch = dict(obs=torch.rand(2, 4, 3, 64, 64), actions=torch.zeros(2, 3, dtype=torch.long),
                 rewards=torch.zeros(2, 3), done=torch.zeros(2, 3), mask=torch.ones(2, 3))
    out = wm.observe_sequence(batch['obs'], batch['actions'])
    losses = wm.compute_losses_from_outputs(out, batch, config)
    torch.testing.assert_close(losses['kl_dyn'], losses['kl_raw'])
    for key, active, inactive in [('kl_dyn', wm.rssm.prior_net, wm.rssm.posterior_net),
                                   ('kl_rep', wm.rssm.posterior_net, wm.rssm.prior_net)]:
        wm.zero_grad(set_to_none=True)
        losses[key].backward(retain_graph=True)
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in active.parameters())
        assert all(p.grad is None or not p.grad.any() for p in inactive.parameters())
        if key == 'kl_dyn':
            assert all(p.grad is None or not p.grad.any() for p in wm.encoder.parameters())
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in wm.rssm.gru.parameters())


def test_config_parity_and_blocked_dry_run(tmp_path, monkeypatch):
    baseline = load_config('configs/dreamer/fourrooms_dreamer_exp4b_decoupled.yaml')
    cfg = load_config(CONFIG)
    assert cfg['training']['beta_kl'] == cfg['training']['free_nats'] == 1.
    cfg['project']['name'] = baseline['project']['name']
    for key in ('stoch_type', 'stoch_categories', 'stoch_classes', 'unimix_ratio'):
        cfg['model'].pop(key)
    assert cfg['training'].pop('kl_balance') == .8
    assert cfg == baseline
    def blocked(*a, **k):
        raise AssertionError('Network attempted')
    monkeypatch.setattr(socket, 'socket', blocked)
    monkeypatch.setattr(runpod, 'RunPodClient', blocked)
    args = runpod.build_arg_parser().parse_args(['--remote-config', 'configs/remote/runpod_dreamer.yaml',
        '--config', CONFIG, '--seeds', '0,1,2', '--dry-run', '--output-dir', str(tmp_path)])
    result = runpod.run_remote_training(args)
    assert len(result['jobs']) == 3


def test_categorical_online_resume(config, tmp_path, monkeypatch):
    legacy.test_online_smoke_warmup_and_resume(config, tmp_path, monkeypatch, True)
    checkpoint = tmp_path / 'run/checkpoints/dreamer_latest.pt'
    payload = torch.load(checkpoint, weights_only=True)
    exploration = {}
    restored = legacy.train_dreamer.load_dreamer_training_state(
        checkpoint, payload['config'], 7, torch.device('cpu'), exploration_state=exploration)
    assert len(restored) == 7
    for obj, key in zip(restored[1:6], ('model_state', 'actor_critic_state', 'wm_optimizer_state',
                                      'actor_optimizer_state', 'critic_optimizer_state')):
        legacy.assert_nested_equal(obj.state_dict(), payload[key])
    for name in ('explorer', 'explorer_optimizer', 'explorer_actor_critic',
                 'explorer_actor_optimizer', 'explorer_critic_optimizer'):
        legacy.assert_nested_equal(exploration[name].state_dict(), payload[name + '_state'])
    rows = [json.loads(line) for line in (tmp_path / 'run/metrics/train_metrics.jsonl').read_text().splitlines()]
    for row in rows:
        for key in ('wm_kl_raw', 'wm_kl_dyn', 'wm_kl_rep', 'wm_post_entropy'):
            assert torch.isfinite(torch.tensor(row[key]))
        assert row['wm_post_entropy'] > 50


def test_categorical_exact_checkpoint(config, tmp_path, monkeypatch):
    legacy.test_dual_checkpoint_roundtrip(config, tmp_path, 'dual', monkeypatch)


def test_categorical_evaluation_and_diagnostics(config):
    from test_diagnostics import _make_synthetic_replay
    from minidreamer.diagnostics import evaluate_world_model_diagnostics
    from minidreamer.evaluation import evaluate_world_model
    config['planner'] = {'discount': .99}
    wm = WorldModel.from_config(config, 7)
    replay = _make_synthetic_replay()
    metrics = evaluate_world_model(config, wm, replay)
    assert metrics['kl_loss'] >= 0
    report = evaluate_world_model_diagnostics(wm, replay, config=config, splits=('val', 'test'))
    for split in report['splits'].values():
        assert 0 <= split['kl']['active_stoch_dims'] <= 32
        assert split['kl']['raw_kl'] >= 0
        assert split['open_loop']['h5']['recon_mse'] >= 0


def test_gaussian_legacy_checkpoint_parity(config, tmp_path):
    for key in ('stoch_type', 'stoch_categories', 'stoch_classes', 'unimix_ratio'):
        config['model'].pop(key)
    config['training'].pop('kl_balance')
    torch.manual_seed(42)
    wm = WorldModel.from_config(config, 7)
    ac = DreamerActorCritic.from_config(config, 7)
    explicit = copy.deepcopy(config)
    explicit['model']['stoch_type'] = 'gaussian'
    torch.manual_seed(42)
    other = WorldModel.from_config(explicit, 7)
    legacy.assert_nested_equal(wm.state_dict(), other.state_dict())
    path = tmp_path / 'legacy.pt'
    save_dreamer_checkpoint(path, wm, ac, config)
    restored, restored_ac, _, _ = load_dreamer_checkpoint(path, 7)
    legacy.assert_nested_equal(wm.state_dict(), restored.state_dict())
    legacy.assert_nested_equal(ac.state_dict(), restored_ac.state_dict())
    obs, actions = torch.rand(2, 4, 3, 64, 64), torch.zeros(2, 3, dtype=torch.long)
    torch.manual_seed(123)
    before = wm.observe_sequence(obs, actions)
    torch.manual_seed(123)
    after = restored.observe_sequence(obs, actions)
    assert torch.equal(before.reward_pred, after.reward_pred)
    assert torch.equal(before.post_mean, after.post_mean)
