"""Baseline sign, FE accounting, and shared terminal/file logs."""
import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from baseline.nevergrad_cli import parse_args
from baseline.runner import run
from benchmarks import make_benchmark
from main import Config


def test_mimic_nas_heterogeneous_actions_across_population_updates():
    from baseline.runner import make_eda
    from benchmarks.nasbench101 import NASBench101

    sizes = np.asarray(NASBench101.action_sizes)
    np.testing.assert_array_equal(sizes, [2]*21+[3]*5)
    state = np.random.get_state()
    try:
        np.random.seed(0)
        optimizer = make_eda('MIMIC',sizes)
        for _ in range(3):
            population = np.asarray([optimizer.sampling() for _ in range(optimizer.lam)])
            encoded = population.argmax(axis=2)
            assert np.all((encoded >= 0) & (encoded < sizes))
            assert np.all(population.sum(axis=2) == 1)
            optimizer.update(population,-encoded.sum(axis=1).astype(float))
    finally:
        np.random.set_state(state)


@pytest.mark.parametrize('family',['nevergrad','eda'])
def test_max_sign_exact_budget_and_terminal_mirror(tmp_path,monkeypatch,capsys,family):
    solutions = [np.zeros(128,dtype=int),np.ones(128,dtype=int)]
    observed = []
    class Optimizer:
        lam = 2
        def __init__(self,**kwargs): self.index = 0
        def ask(self):
            value = SimpleNamespace(value=solutions[self.index%2].copy())
            self.index += 1
            return value
        def tell(self,candidate,loss): observed.append((candidate.value.copy(),loss))
        def sampling(self):
            value = np.eye(2)[solutions[self.index%2]]
            self.index += 1
            return value
        def update(self,population,losses):
            observed.extend(zip(population.argmax(2),losses))
    if family=='nevergrad':
        ng = pytest.importorskip('nevergrad')
        monkeypatch.setitem(ng.optimizers.registry,'ICONSignTest',Optimizer)
    else:
        monkeypatch.setattr('baseline.runner.make_eda',lambda *args:Optimizer())
    config = parse_args(['--algorithm','ICONSignTest','--problem','nk','--n','128',
        '--epistasis','5','--instance','1','--budget','5','--log-every','3','--out',str(tmp_path/'run')])
    result, = run(config,family)
    text = capsys.readouterr().out
    assert text==(tmp_path/'run'/'metrics.txt').read_text()
    lines = text.splitlines()
    assert lines[0].startswith('CONFIG ') and lines[-1].startswith('DONE fe=5 best=')
    with (tmp_path/'run'/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row['fe']) for row in rows]==([1,2,3,4,5] if family=='nevergrad' else [2,4,5])
    benchmark = make_benchmark(Config(problem='nk',n=128,epistasis=5,instance='1'))
    values = benchmark.evaluate(torch.as_tensor(np.array(solutions)))
    assert result['best']==pytest.approx(values.max().item())
    assert result['best']>0 and result['objective_evaluations']==5
    assert int(rows[-1]['unique_solutions']) == 2
    assert int(rows[-1]['duplicates']) == 3
    assert float(rows[-1]['duplicate_rate']) == pytest.approx(.6)
    assert float(rows[-1]['unique_solution_ratio']) == pytest.approx(.4)
    for solution,loss in observed:
        assert loss==pytest.approx(-benchmark.evaluate(torch.as_tensor(solution)[None]).item())
    assert len(observed)==(5 if family=='nevergrad' else 4)
    assert all(float(a['best'])<=float(b['best']) for a,b in zip(rows,rows[1:]))
    assert json.loads((tmp_path/'run'/'config.json').read_text())['score_direction']=='max'
    from plot import read_runs
    assert len(read_runs([tmp_path/'run']))==1


@pytest.mark.parametrize('problem',['qubo','nk'])
def test_shared_fitness_matches_negative_upstream_loss(problem):
    root = Path(__file__).resolve().parents[1]
    source = root/'baseline/RL-EDA/source_code'
    relative = 'utils/walsh_expansion.py' if problem=='qubo' else 'environment/nk.py'
    spec = importlib.util.spec_from_file_location('baseline_sign_oracle',source/relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    benchmark = make_benchmark(Config(problem=problem,n=128,epistasis=5,instance='1'))
    if problem=='qubo':
        upstream = module.WalshExpansion()
        upstream.load(str(root/'problems/QUBO/puboi_evo_n_128_t_5_i_1.json'))
    else:
        upstream = module.problem_NKlandscape(str(root/'problems/nk/128/5/nk_128_5_1.txt'))
    x = np.random.default_rng(4).integers(2,size=(8,128))
    expected = [-upstream.eval(2*row-1 if problem=='qubo' else row) for row in x]
    np.testing.assert_allclose(benchmark.evaluate(torch.as_tensor(x)).numpy(),expected,rtol=1e-6,atol=1e-6)


def test_nevergrad_logging_interval_preserves_search(tmp_path,capsys):
    pytest.importorskip('nevergrad')
    records = []
    for interval in (1,7):
        out = tmp_path/str(interval)
        args = parse_args(['--algorithm','CMAL3','--problem','nk','--n','128','--epistasis','5',
                           '--instance','1','--budget','11','--log-every',str(interval),'--out',str(out)])
        run(args)
        with (out/'metrics.csv').open() as stream:
            records.append([(row['fe'],row['best'],row['mean_reward']) for row in csv.DictReader(stream)])
        assert capsys.readouterr().out==(out/'metrics.txt').read_text()
    assert records[0]==records[1]


def test_baseline_hamming_uses_updated_incumbent_and_retains_ties(tmp_path):
    from baseline.metrics import BaselineLog
    args=parse_args(['--algorithm','CMAL3','--problem','labs','--n','3',
                     '--instance','0','--budget','4','--out',str(tmp_path/'hamming')])
    logger=BaselineLog(args,'nevergrad',instance_id='toy',instance_source='analytic',instance_metadata={})
    try:
        logger.record([1,2],dict(fe=2,objective_evaluations=2,unique_solutions=2,
                                duplicates=0,duplicate_rate=0),[[0,0,0],[1,1,0]])
        assert logger.last['population_best_hamming_mean']==1
        logger.record([2,1],dict(fe=4,objective_evaluations=4,unique_solutions=4,
                                duplicates=0,duplicate_rate=0),[[0,0,1],[1,1,1]])
        assert logger.last['population_best_hamming_mean']==2
        assert logger.best_solution==(1,1,0)
    finally:
        logger.close()
