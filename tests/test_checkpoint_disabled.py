import pytest

from environment.runner import train
from main import Config, parser


@pytest.mark.parametrize('save_every',[0,2])
def test_checkpoint_opt_in_preserves_training_logs(tmp_path,monkeypatch,save_every):
    import environment.continuous_runner as runner
    original = runner.save_checkpoint
    steps = []
    def record(path, payload):
        steps.append(payload['step'])
        original(path,payload)
    monkeypatch.setattr(runner,'save_checkpoint',record)
    config=Config(n=4,epistasis=1,hidden=4,layers=1,budget=9,batch_size=4,
                  ppo_epochs=1,save_every=save_every,out=str(tmp_path/'run'),device='cpu')
    summary=train(config)
    assert summary['fe']==9
    assert steps==([] if not save_every else [2,3])
    assert (tmp_path/'run'/'checkpoint.pt').exists()==bool(save_every)
    assert not (tmp_path/'run'/'checkpoint.tmp').exists()
    for name in ('metrics.txt','metrics.csv','config.json','summary.json'):
        assert (tmp_path/'run'/name).is_file()


def test_default_and_validation():
    assert Config().save_every==parser().parse_args([]).save_every==0
    with pytest.raises(ValueError,match='save-every'):
        Config(save_every=-1).validate()
