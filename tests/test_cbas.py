from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import pytest
import torch

from baseline.cbas.config import parse_args, matched_cbas
from baseline.cbas.policy_adapter import ARSearchDistribution, UniformPrior
from baseline.cbas.surrogate import GaussianEnsemble, ensemble_moments
from baseline.cbas.optimization import fit_search, target_weights
from baseline.cbas.adapter import run


def test_uniform_initialization_joint_likelihood_and_mixed_sampling():
    search = ARSearchDistribution((2, 3, 2), hidden=4, uniform=True)
    space = torch.cartesian_prod(torch.arange(2), torch.arange(3), torch.arange(2))
    logs = search.log_prob(space)
    torch.testing.assert_close(logs, torch.full_like(logs, -math.log(12)))
    torch.testing.assert_close(logs.exp().sum(), logs.new_tensor(1.))
    X = search.sample(torch.Size([3, 20]))
    assert X.shape == (3, 20, 3)
    assert (X>=0).all() and (X<torch.tensor([2, 3, 2])).all()
    assert search.log_prob(X).shape == (3, 20)


def test_weights_cancel_behavior_and_threshold_is_monotone():
    mean = torch.tensor([-1., 0., 2.], requires_grad=True)
    variance = torch.ones(3)
    logp = torch.tensor([-.3, -3., -2.], requires_grad=True)
    weights, tau, pi = target_weights(logp, logp, mean, variance, -math.inf, .9)
    torch.testing.assert_close(weights, pi/pi.sum())
    assert not weights.requires_grad
    _, later, _ = target_weights(logp, logp, mean-10, variance, tau, .9)
    assert later == tau


def test_density_ratio_recovers_exact_uniform_prior_target():
    behavior = torch.tensor([.7, .2, .1], dtype=torch.float64)
    prior = torch.full((3,), 1/3, dtype=torch.float64)
    mean = torch.tensor([-2., 0., 1.], dtype=torch.float64)
    weights, tau, pi = target_weights(prior.log(), behavior.log(), mean, torch.ones(3), -math.inf, .5)
    exact = prior*pi
    # Exact quadrature includes the probability of drawing each panel atom.
    recovered = behavior*weights
    torch.testing.assert_close(recovered/recovered.sum(), exact/exact.sum())
    assert weights.sum().item() == pytest.approx(1.)
    assert tau == 0.
    with pytest.raises(FloatingPointError):
        target_weights(prior.log()*math.inf, behavior.log(), mean, torch.ones(3), -math.inf, .5)


def test_frozen_prior_and_finite_weighted_nll_gradient():
    search = ARSearchDistribution((2, 3), hidden=4)
    prior = deepcopy(search).eval().requires_grad_(False)
    before = {k:v.clone() for k,v in prior.state_dict().items()}
    X = search.sample(torch.Size([8]))
    weights = torch.arange(1, 9, dtype=torch.float64)
    weights /= weights.sum()
    loss = fit_search(search, X, weights, steps=3)
    assert math.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in search.parameters())
    assert any(not torch.equal(v, search.state_dict()[k]) for k,v in before.items())
    for k,v in before.items():
        torch.testing.assert_close(prior.state_dict()[k], v, rtol=0, atol=0)
    assert all(p.grad is None for p in prior.parameters())


def test_ensemble_moment_matching():
    mean, variance = ensemble_moments(torch.tensor([[1., 2.], [3., 6.]]), torch.tensor([[2., 3.], [4., 5.]]))
    torch.testing.assert_close(mean, torch.tensor([2., 4.]))
    torch.testing.assert_close(variance, torch.tensor([4., 8.]))


def test_budget_smaller_than_warmup_skips_all_training(tmp_path, monkeypatch):
    args = parse_args(['--problem','labs','--n','8','--budget','3',
                       '--prior','learned','--out',str(tmp_path/'run')])
    def unexpected(*args, **kwargs):
        pytest.fail('No remaining FE: should not fit prior or surrogate')
    monkeypatch.setattr('baseline.cbas.adapter.fit_prior', unexpected)
    monkeypatch.setattr(GaussianEnsemble, 'fit', unexpected)
    assert run(args)['objective_evaluations']==3


@pytest.mark.parametrize('prior', ['uniform', 'learned'])
def test_round_order_and_fe_budget_no_panel_evaluations(tmp_path, monkeypatch, prior):
    import baseline.cbas.adapter as adapter

    class Objective:
        alphabet_size = 2
        instance_id = 'test'
        instance_metadata = {}
        calls = []

        def evaluate(self, X):
            self.calls.append(len(X))
            return X.float().sum(1)

    objective = Objective()
    monkeypatch.setattr(adapter, 'make_benchmark', lambda _:objective)
    fit = GaussianEnsemble.fit
    histories = []
    normalizations = []

    def capture(self, X, fitness, *args):
        histories.append((len(X), sum(objective.calls)))
        normalizations.append((self.center.item(), self.scale.item()))
        return fit(self, X, fitness, *args)

    monkeypatch.setattr(GaussianEnsemble, 'fit', capture)
    args = parse_args(['--n','3','--budget','13','--initial-samples','5','--batch-size','3',
                       '--oracle-members','1','--oracle-steps','2','--search-steps','2','--candidate-samples','7',
                       '--hidden','4','--prior',prior,'--prior-steps','2','--out',str(tmp_path/'run')])
    result = run(args)
    assert objective.calls == [5, 3, 3, 2]
    assert histories == [(5, 5), (8, 8), (11, 11)]
    assert len(set(normalizations)) == 1
    assert result['fe'] == result['objective_evaluations'] == 13
    rows = list(csv.DictReader((tmp_path/'run/cbas.csv').open()))
    assert len(rows)==3 and all(int(r['candidate_draws'])==7 for r in rows)
    assert [float(r['threshold_normalized']) for r in rows] == sorted(float(r['threshold_normalized']) for r in rows)
    config = json.loads((tmp_path/'run/config.json').read_text())
    assert config['optimizer_loss']=='importance-weighted-nll'
    assert config['baseline_family']=='cbas'
    assert all(int(row['prior_steps'])==(2 if prior=='learned' else 0) for row in rows)


@pytest.mark.parametrize('problem,n,k,instance', [('qubo',128,5,1), ('nk3',128,4,1), ('nasbench101',26,5,0)])
def test_real_benchmark_cpu_smoke(tmp_path, problem, n, k, instance):
    if problem=='nasbench101':
        from benchmarks.nasbench101 import DEFAULT_INDEX
        if not DEFAULT_INDEX.exists():
            pytest.skip('NAS-Bench-101 dataset is unavailable')
    args = parse_args(['--problem',problem,'--n',str(n),'--epistasis',str(k),'--instance',str(instance),
                       '--budget','7','--initial-samples','3','--batch-size','3',
                       '--oracle-steps','1','--search-steps','1','--candidate-samples','4',
                       '--out',str(tmp_path/'run')])
    assert run(args)['objective_evaluations']==7


def test_plot_accepts_only_the_main_cbas_configuration(tmp_path):
    import plot
    config = dict(vars(parse_args([])), baseline_family='cbas', score_direction='max')
    assert matched_cbas(config)
    assert plot.panel_method(config, 'qubo')=='CbAS'
    assert plot.panel_method({**config,'oracle_members':1}, 'qubo') is None
    assert plot.panel_method({**config,'prior':'learned'}, 'qubo') is None
    d = tmp_path/'run'
    d.mkdir()
    (d/'config.json').write_text(json.dumps(config))
    (d/'metrics.csv').write_text('fe,best\n10000,900\n')
    assert len(plot.read_runs([tmp_path], metric_columns=('fe','best')))==1
    for problem, panel in [('nk','nk128k4'), ('nk3','nk3128'), ('labs','labs128'), ('nasbench101','nasbench101')]:
        c = {**config, 'problem':problem, 'epistasis':4, 'n':26 if problem=='nasbench101' else 128}
        assert plot.panel_method(c, panel)=='CbAS'
    assert plot.coloring_baseline_method({**config, 'problem':'graph-coloring'})=='CbAS'


def test_main_plot_selects_full_cbas_setting_and_skips_single_member(tmp_path, monkeypatch):
    import pandas as pd
    import plot
    base = dict(vars(parse_args([])), baseline_family='cbas', score_direction='max')
    runs = [dict(config={**base, 'instance':str(i), 'seed':s, 'oracle_members':members},
                 path=Path(f'{i}-{s}-{members}'), metrics=pd.DataFrame({'fe':[10000], 'best':[900]}))
            for i in range(1,6) for s in range(10) for members in (1,5)]
    monkeypatch.setattr(plot, 'read_runs', lambda *a, **kw:[r for r in runs if kw['config_filter'](r['config'])])
    def draw(selected, table, x, y, out, prefix, *args, **kwargs):
        assert len(selected)==50
        assert all(r['config']['oracle_members']==5 for r in selected)
        for ext in ('png','pdf'):
            (out/f'{prefix}-{y}-vs-{x}.{ext}').touch()
        return True
    monkeypatch.setattr(plot, 'curves', draw)
    plot.plot_requested([], tmp_path, problem='qubo', n=128, k=5)
    manifest = json.loads((tmp_path/'qubo-n128-k5-baseline-manifest.json').read_text())
    assert set(manifest['methods'])=={'CbAS'}
