from dataclasses import replace
import json

import pandas as pd
import pytest
import torch

from main import Config, parser
from conditional_transfer.strategy import ConditionalICON
from plot import read_runs, panel_method, algorithm_name, ABLATION_GROUPS, PLOT_COLORS
from utils.run_naming import run_directory_name


@pytest.mark.parametrize('variant,mode',[('icon','reference'),('icon-g','global')])
def test_official_and_legacy_aliases_preserve_updates_and_rng(variant,mode):
    options=dict(n=6,hidden=4,layers=1,teacher_prior='mutation',teacher_mutation_eps=.075,
        ppo_epochs=2,batch_size=4,budget=13,classifier_steps=1,classifier_hidden=4,
        classifier_batch_size=8,classifier_warmup_fe=4,teacher_candidates=8,teacher_audit=False)
    configs=[Config(algorithm=variant,**options).validate(),
             Config(algorithm='classifier-ct-nll',teacher_conditioning=mode,**options).validate()]
    results=[]
    for config in configs:
        torch.manual_seed(7)
        strategy=ConditionalICON(config,2,'cpu')
        for size in (4,4,4,1):
            X=strategy.sample_solutions(size)
            metrics=strategy.updateDistribution(X,(X*torch.arange(1,7)).sum(1).float())
        results.append(([p.detach().clone() for p in strategy.policy.parameters()],torch.get_rng_state(),metrics))
        assert metrics['generator_updates']==8
        assert config.algorithm==variant and config.teacher_conditioning==mode
        assert run_directory_name(config).startswith(variant+'-')
        assert 'icon-icon-' not in run_directory_name(config)
    for first,second in zip(results[0][0],results[1][0]):
        assert torch.equal(first,second)
    assert torch.equal(results[0][1],results[1][1])
    assert results[0][2]==results[1][2]


def test_cli_defaults_conflicts_and_deprecated_mode():
    assert Config(**vars(parser().parse_args([]))).algorithm=='icon'
    assert Config(**vars(parser().parse_args(['--algorithm','icon-c']))).algorithm=='icon'
    assert Config(**vars(parser().parse_args(['--algorithm','icon-g']))).teacher_conditioning=='global'
    with pytest.raises(ValueError,match='conflict'):
        Config(algorithm='icon',teacher_conditioning='global')
    with pytest.raises(ValueError,match='deprecated'):
        Config(algorithm='classifier-ct-nll',teacher_conditioning='marginal')
    with pytest.raises(SystemExit):
        parser().parse_args(['--teacher-conditioning','marginal'])
    assert 'marginal' not in ABLATION_GROUPS


def test_historical_log_mapping_and_exclusion_preserves_files(tmp_path):
    paths=[]
    for mode in ('reference','global','marginal'):
        folder=tmp_path/mode;folder.mkdir()
        config=dict(algorithm='classifier-ct-nll',teacher_conditioning=mode,
            architecture_id='continuous-ar-v1',schema_version=2,problem='qubo',n=128,epistasis=5,
            budget=10000,instance='1',seed=0,teacher_proposal='mutation',teacher_mutation_epsilon=.075,
            margin_mode='positive',objective_id='classifier-ct-nll-v2')
        path=folder/'config.json';path.write_text(json.dumps(config));paths.append(path)
        pd.DataFrame({'fe':[10,10000],'best':[500,900]}).to_csv(folder/'metrics.csv',index=False)
    snapshots=[p.read_bytes() for p in paths]
    runs=read_runs([tmp_path])
    assert {r['path'].name for r in runs}=={'reference','global'}
    assert {panel_method(r['config'],'qubo') for r in runs}=={'ICON',None}
    assert {algorithm_name(r['config']) for r in runs}=={'ICON','ICON-G'}
    assert [p.read_bytes() for p in paths]==snapshots
    assert PLOT_COLORS['ICON']=='#1465b3' and PLOT_COLORS['ICON-G']=='#0086c9'
