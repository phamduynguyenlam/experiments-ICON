"""The active training path writes lightweight logs only."""
import pytest

from environment.runner import train
from main import Config, parser


def test_training_writes_logs_without_checkpoint(tmp_path):
    config = Config(n=4,epistasis=1,hidden=4,layers=1,budget=9,batch_size=4,
                    ppo_epochs=1,out=str(tmp_path/'run'),device='cpu')
    summary = train(config)
    assert summary['fe'] == 9
    for name in ('metrics.txt','metrics.csv','config.json','summary.json'):
        assert (tmp_path/'run'/name).is_file()
    assert not list((tmp_path/'run').glob('checkpoint*'))
    assert 'save_every' not in config.to_dict()


@pytest.mark.parametrize('flag',['--save-every','--resume'])
def test_checkpoint_flags_are_removed(flag,capsys):
    with pytest.raises(SystemExit):
        parser().parse_args([flag,'1'])
    assert f'unrecognized arguments: {flag}' in capsys.readouterr().err
