import itertools
import json
from types import SimpleNamespace

import pytest
import torch

from main import Config, parser
from benchmarks import DiscreteBenchmark, make_benchmark
from baseline.metrics import BaselineLog
from baseline.nevergrad_cli import parse_args
from utils.run_naming import problem_label


@pytest.mark.parametrize('name', ['leadingones', 'jump'])
def test_exhaustive_against_nevergrad(name):
    from nevergrad.functions.corefuncs import DiscreteFunction

    n = 8
    X = torch.tensor(list(itertools.product(range(2), repeat=n)))
    loss = DiscreteFunction(name, 2)
    offset = n if name == 'leadingones' else n-n//4
    expected = torch.tensor([offset-loss(row.numpy()) for row in X], dtype=torch.float32)
    benchmark = DiscreteBenchmark(name, n)
    torch.testing.assert_close(benchmark.evaluate(X), expected)
    assert expected.max() == n
    assert (expected == n).sum() == 1


def test_jump_boundaries_and_leading_prefix():
    n = 128
    target = torch.arange(n) % 2
    X = target.repeat(5, 1)
    for row, matches in zip(X, (0, 96, 97, 127, 128)):
        row[matches:] = 1-row[matches:]
    torch.testing.assert_close(DiscreteBenchmark('jump', n).evaluate(X),
                               torch.tensor([0., 96., -1., -31., 128.]))
    X[1] = target
    X[1, 3] = 1-target[3]
    assert DiscreteBenchmark('leadingones', n).evaluate(X[1:2]).item() == 3


@pytest.mark.parametrize('name', ['leadingones', 'jump'])
def test_cli_factory_validation_and_naming(name):
    config = Config(**vars(parser().parse_args(['--problem',name,'--n','8'])))
    benchmark = make_benchmark(config)
    assert benchmark.dimension == 8 and config.instance_source == 'analytic'
    assert config.instance == '0'
    assert parse_args(['--problem',name]).instance == 0
    assert f'{name}8-alternating' in problem_label(name, 8, 5, 'analytic', 0, 1)
    for changes in ({'instance':'1'}, {'instance_path':'unused'}):
        with pytest.raises(ValueError, match='analytic instance'):
            Config(problem=name, **changes).validate()
    with pytest.raises(SystemExit):
        parse_args(['--problem',name,'--instances','2'])
    for X in (torch.zeros(2,7), torch.full((2,8),2), torch.full((2,8),.5)):
        with pytest.raises(ValueError, match='Invalid solution'):
            benchmark.evaluate(X)
    assert benchmark.evaluate(torch.empty((0,8))).shape == (0,)


def test_optimum_first_hit_counts_oracle_calls(tmp_path):
    benchmark = DiscreteBenchmark('leadingones', 8)
    config = SimpleNamespace(out=str(tmp_path/'log'),problem='leadingones',n=8,epistasis=5,
        instance=0,seed=0,algorithm='RLSOnePlusOne',budget=4,log_every=1)
    log = BaselineLog(config,'nevergrad',instance_id=benchmark.instance_id,
        instance_source='analytic',instance_metadata=benchmark.instance_metadata)
    try:
        log.record([0., 8., 2.])
        log.record([8.])
        result = log.finish()
        assert result['first_optimum_fe'] == 2 and result['optimum_reached']
        assert json.loads((log.out/'summary.json').read_text())['optimal_fitness'] == 8
    finally:
        log.close()
