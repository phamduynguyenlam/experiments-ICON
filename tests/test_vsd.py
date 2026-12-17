import csv
import json
import numpy as np
import pytest
import torch

pytest.importorskip('botorch')
pytest.importorskip('polyleven')
from baseline.vsd.policy_adapter import ICONSearchDistribution
from baseline.vsd.adapter import run
from baseline.vsd.config import parse_args


def test_policy_joint_likelihood_and_gradient():
    policy=ICONSearchDistribution(3,hidden=4,layers=1,action_sizes=(2,2,3))
    samples=policy.sample(torch.Size([20]))
    assert samples.shape==(20,3)
    assert (samples<torch.tensor([2,2,3])).all()
    space=torch.cartesian_prod(torch.arange(2),torch.arange(2),torch.arange(3))
    total=policy.log_prob(space).exp().sum()
    torch.testing.assert_close(total,torch.ones_like(total))
    (-policy.log_prob(samples).mean()).backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in policy.parameters())


def test_vsd_exact_fe_partial_batch_and_no_oracle_training(tmp_path,monkeypatch,capsys):
    class Objective:
        alphabet_size=2
        instance_id='test'
        instance_metadata={}
        calls=[]
        def evaluate(self,X):
            self.calls.append(len(X))
            return X.float().sum(-1)
    objective=Objective()
    monkeypatch.setattr('baseline.vsd.adapter.make_benchmark',lambda config:objective)
    args=parse_args(['--n','4','--budget','17','--initial-samples','10','--batch-size','5',
                     '--prior-steps','2','--cpe-steps','2','--search-steps','2',
                     '--gradient-samples','4','--out',str(tmp_path/'run')])
    result=run(args)
    assert objective.calls==[10,5,2]
    assert result['fe']==result['objective_evaluations']==17
    assert capsys.readouterr().out==(tmp_path/'run/metrics.txt').read_text()
    rows=list(csv.DictReader((tmp_path/'run/vsd.csv').open()))
    assert len(rows)==2 and all(int(row['search_steps'])==2 for row in rows)
    config=json.loads((tmp_path/'run/config.json').read_text())
    assert config['prior']=='learned-frozen-initial-data'
