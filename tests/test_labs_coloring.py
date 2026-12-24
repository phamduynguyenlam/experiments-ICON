import itertools
import json
import subprocess
import sys

import pytest
import torch

from main import Config
from benchmarks import LABS, GraphColoring, make_benchmark
from utils.icon_utils import make_policy


@pytest.mark.parametrize('n',[2,3,8,64,128])
def test_labs_matches_direct_autocorrelation(n):
    X = (torch.tensor(list(itertools.product((0,1),repeat=n))) if n<=8 else
         torch.randint(2,(30,n)))
    spins = X.double()*2-1
    energy = sum((spins[:,:n-k]*spins[:,k:]).sum(1).square() for k in range(1,n))
    actual = LABS(n).evaluate(X)
    torch.testing.assert_close(actual,n*n/(2*energy),atol=1e-12,rtol=0)
    torch.testing.assert_close(actual,LABS(n).evaluate(1-X))
    torch.testing.assert_close(actual,LABS(n).evaluate(X.flip(1)))
    assert LABS(n).evaluate(torch.empty((0,n))).shape==(0,)
    with pytest.raises(ValueError):
        LABS(n).evaluate(torch.full((1,n),2))


def test_coloring_and_color_permutation(tmp_path):
    path=tmp_path/'triangle.col'
    path.write_text('c triangle\np edge 3 3\ne 1 2\ne 2 3\ne 3 1\n')
    b=GraphColoring(path,3,n=3)
    X=torch.tensor(list(itertools.product(range(3),repeat=3)))
    expected=-torch.tensor([sum(row[i]==row[j] for i,j in ((0,1),(1,2),(2,0))) for row in X],dtype=torch.double)
    torch.testing.assert_close(b.evaluate(X),expected)
    torch.testing.assert_close(b.evaluate((X+1)%3),expected)
    assert b.evaluate(torch.empty(0,3)).shape==(0,)
    config=Config(problem='graph-coloring',n=3,colors=3,instance_path=str(path)).validate()
    policy=make_policy(config,make_benchmark(config).alphabet_size)
    assert policy.action_sizes==(3,3,3)
    assert torch.isfinite(policy.log_prob(X,torch.empty(len(X),0))).all()
    assert 'colors' not in Config().to_dict()
    with pytest.raises(ValueError): GraphColoring(path,3,n=4)
    with pytest.raises(ValueError): b.evaluate(torch.tensor([[0,1,3]]))


@pytest.mark.parametrize('text',[
    'p edge 3 2\ne 1 2\n',
    'p edge 3 2\ne 1 2\ne 2 1\n',
    'p edge 3 1\ne 1 1\n',
    'p edge 3 1\ne 1 4\n',
    'p edge 3 1\ne 1 2 4\n',
    'p edge 3 0\nn 1 2\n',
])
def test_malformed_dimacs_rejected(tmp_path,text):
    path=tmp_path/'bad.col';path.write_text(text)
    with pytest.raises(ValueError): GraphColoring(path,3)


@pytest.mark.parametrize('problem,n,colors',[('labs',6,4),('graph-coloring',11,4)])
def test_cpu_icon_and_baselines(tmp_path,problem,n,colors):
    for family in ('icon','nevergrad','eda'):
        out=tmp_path/family
        budget = 101 if family=='eda' and problem=='graph-coloring' else 35
        args=['--problem',problem,'--n',str(n),'--budget',str(budget),'--out',str(out),'--seed','0']
        if problem=='graph-coloring': args+=['--colors',str(colors)]
        if family=='icon':
            script='main.py'
            args+=['--batch-size','10','--ppo-epochs','2','--hidden','4','--layers','1',
                   '--classifier-steps','2','--classifier-warmup-fe','10','--teacher-candidates','16',
                   '--teacher-prior','mutation','--device','cpu','--threads','1','--no-teacher-audit']
        else:
            script=('baseline/main_nevergrad.py' if family=='nevergrad' else
                    'baseline/RL-EDA/source_code/main_baseline_edas.py')
            args+=['--algorithm','RLSOnePlusOne' if family=='nevergrad' else
                   'MIMIC' if problem=='graph-coloring' else 'PBIL']
        result=subprocess.run([sys.executable,'-B',script,*args],capture_output=True,text=True)
        assert result.returncode==0,result.stdout[-1000:]+result.stderr[-3000:]
        summary=json.loads((out/'summary.json').read_text())
        assert summary['fe']==budget
        if problem=='graph-coloring': assert summary['best']<=0


def test_labs_and_coloring_validation():
    assert Config(problem='labs',n=64).validate().instance_source=='analytic'
    with pytest.raises(ValueError): Config(problem='labs',n=1).validate()
    with pytest.raises(ValueError): Config(problem='labs',instance='1').validate()
    with pytest.raises(ValueError): Config(problem='graph-coloring',colors=257).validate()
    with pytest.raises(ValueError): Config(problem='qubo',colors=3).validate()
