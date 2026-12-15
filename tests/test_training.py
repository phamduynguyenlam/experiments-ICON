"""Conditional-transfer training, budget accounting and artifact tools."""
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
import torch

from benchmarks import QUBO
from environment.runner import train
from main import Config, parser
from utils.logging_utils import EvaluationCounter


@pytest.mark.parametrize('problem',['qubo','nk'])
def test_training_without_checkpoint(tmp_path,problem):
    config = Config(problem=problem,n=4,epistasis=1,
                    hidden=5,layers=1,embedding_dim=2,budget=7,batch_size=3,
                    ppo_epochs=2,device='cpu',out=str(tmp_path/'run'))
    summary = train(config)
    assert summary['fe']==summary['objective_evaluations']==7
    assert summary['generator_updates']==6
    assert not (tmp_path/'run/checkpoint.pt').exists()
    assert (tmp_path/'run/summary.json').is_file()
    with pytest.raises(FileExistsError):
        train(config)


def test_determinism(tmp_path):
    config = Config(n=4,hidden=5,layers=1,embedding_dim=2,budget=7,batch_size=3,
                    ppo_epochs=2,device='cpu',seed=8,out=str(tmp_path/'a'))
    a = train(config)
    b = train(replace(config,out=str(tmp_path/'b')))
    assert a['best_solution']==b['best_solution']
    a_csv,b_csv = (pd.read_csv(tmp_path/f'{name}/metrics.csv') for name in ('a','b'))
    times = [key for key in a_csv if key=='elapsed' or key.endswith('_seconds')]
    pd.testing.assert_frame_equal(a_csv.drop(columns=times),b_csv.drop(columns=times))


def test_caching_repeats_and_budget():
    for cache in [False,True]:
        counter = EvaluationCounter(QUBO.generated(4),7,cache)
        counter.evaluate(torch.zeros(4,4,dtype=torch.long))
        counter.evaluate(torch.zeros(3,4,dtype=torch.long))
        assert counter.queries==7 and counter.duplicates==6
        assert counter.evaluations==(1 if cache else 7)
        with pytest.raises(ValueError):
            counter.evaluate(torch.zeros(1,4,dtype=torch.long))


@pytest.mark.parametrize('changes',[{'ppo_epochs':0},
                                   {'problem':'nk','n':2,'epistasis':2},{'budget':0}])
def test_invalid_configuration(changes):
    with pytest.raises(ValueError):
        Config(**changes).validate()


@pytest.mark.parametrize('flag', [
    '--objective','--policy-arch','--replay-variant','--fresh-latent',
    '--ratio-reference','--kl-reference','--latent-pairing','--posterior-mh-steps',
    '--trajectory-training','--diffusion-steps','--prior-mode','--instance-source',
    '--graph-mode','--gamma-mode','--posterior-perm-moves','--diag-every',
    '--optimizer','--cache','--mode','--lookahead-bestof','--latent-dim',
    '--cross-training','--latent-refresh-every','--sequential-latent','--kernel-mode',
])
def test_removed_cli_flags(flag,capsys):
    with pytest.raises(SystemExit):
        parser().parse_args([flag,'1'])
    assert f'unrecognized arguments: {flag}' in capsys.readouterr().err






def test_plotting_cli(tmp_path):
    for selection in ('top','diverse'):
        train(Config(n=4,hidden=5,layers=1,embedding_dim=2,budget=7,batch_size=3,
                     ppo_epochs=2,device='cpu',replay_selection=selection,out=str(tmp_path/selection)))
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable,str(root/'plot.py'),str(tmp_path),'--out',str(tmp_path/'figures'),
                             '--bootstrap-samples','20'],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
    assert len(list((tmp_path/'figures').glob('*.pdf')))>=2
