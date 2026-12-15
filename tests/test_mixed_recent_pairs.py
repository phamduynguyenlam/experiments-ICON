import csv
import torch

from conditional_transfer.classifier import PairwiseClassifierTeacher, validation_key
from environment.runner import train
from main import Config


def config(**kwargs):
    return Config(**dict(dict(n=8,epistasis=1,classifier_hidden=8,classifier_batch_size=8,
        classifier_pair_sampling='mixed-recent',classifier_recent_window=16,classifier_warmup_fe=0,
        hidden=4,ppo_epochs=1,classifier_steps=1,teacher_audit=False,device='cpu'),**kwargs)).validate()


def test_exact_quota_window_split_and_resume():
    cfg=config(classifier_recent_window=128)
    teacher=PairwiseClassifierTeacher(cfg,(2,)*8,'cpu')
    x=((torch.arange(256)[:,None]>>torch.arange(8))&1).long()
    teacher.observe(x,x.sum(-1).float())
    assert len(teacher.recent_observations)==128
    assert list(teacher.recent_observations)[0][0]==bytes(x[-128].tolist())
    restored=PairwiseClassifierTeacher(cfg,(2,)*8,'cpu')
    restored.load_state_dict(teacher.state_dict())
    for training in (True,False):
        split=teacher.training if training else teacher.validation
        batch=teacher._mixed_pair_batch(split,torch.Generator().manual_seed(4))
        assert batch is not None
        a,b,fa,fb=batch
        assert ((a[:4]!=b[:4]).sum(-1)>=7).all()
        assert ((a[4:]!=b[4:]).sum(-1)>0).all()
        for row in torch.cat((a,b)):
            assert validation_key(bytes(row.tolist()))!=training
        for row in torch.cat((a[4:],b[4:])):
            assert bytes(row.tolist()) in {key for key,_ in teacher.recent_observations}
        other=restored._mixed_pair_batch(restored.training if training else restored.validation,
                                         torch.Generator().manual_seed(4))
        for left,right in zip(batch,other): torch.testing.assert_close(left,right)


def test_no_eligible_component_skips_instead_of_substituting():
    teacher=PairwiseClassifierTeacher(config(),(2,)*8,'cpu')
    teacher.observe(torch.zeros(10,8,dtype=torch.long),torch.zeros(10))
    assert teacher._mixed_pair_batch(teacher.training,torch.Generator()) is None


def test_smoke_resume_and_logging(tmp_path):
    from utils.checkpoints import load_checkpoint
    cfg=config(save_every=100,budget=40,batch_size=10,out=str(tmp_path/'smoke'))
    assert train(cfg)['fe']==40
    _,payload=load_checkpoint(tmp_path/'smoke'/'checkpoint.pt')
    assert len(payload['classifier_teacher']['recent_observations'])==16
    with (tmp_path/'smoke'/'metrics.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    for row in rows:
        if row['transfer_classifier_far_train_pairs']:
            assert row['transfer_classifier_far_train_pairs']==row['transfer_classifier_recent_train_pairs']
