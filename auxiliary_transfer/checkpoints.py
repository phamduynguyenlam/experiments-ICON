"""Load only auxiliary method checkpoints; base ICON loader stays unchanged."""
from conditional_transfer.classifier import PairwiseClassifierTeacher
from utils.checkpoints import SCHEMA_VERSION
from utils.logging_utils import load_checkpoint_data
from utils.icon_utils import ARCHITECTURE,make_policy
from .config import AuxiliaryTransferConfig,METHOD,OBJECTIVE_ID


def load_checkpoint(path,device='cpu'):
    payload=load_checkpoint_data(path,device)
    if payload.get('schema_version')!=SCHEMA_VERSION or payload.get('architecture_id')!=ARCHITECTURE:
        raise ValueError('Unsupported auxiliary checkpoint schema or policy architecture')
    if payload.get('algorithm')!=METHOD or payload.get('objective_id')!=OBJECTIVE_ID:
        raise ValueError('Not a compatible auxiliary-ct-nll H2 checkpoint')
    for key in ('aux_policy','aux_optimizer','aux_dual','aux_initialized',
                'aux_attempted','aux_accepted','aux_rejected','classifier_updates_total'):
        if key not in payload:
            raise ValueError(f'Auxiliary checkpoint is missing {key}')
    try:
        settings=dict(payload['config'])
        if settings.pop('method',METHOD)!=METHOD:
            raise ValueError('Checkpoint method mismatch')
        config=AuxiliaryTransferConfig(**settings).validate()
    except (KeyError,TypeError) as error:
        raise ValueError(f'Invalid auxiliary checkpoint configuration: {error}') from error
    policy=make_policy(config,payload['benchmark'].alphabet_size,device)
    policy.load_state_dict(payload['policy'])
    classifier=PairwiseClassifierTeacher(config,policy.action_sizes or
                                          (policy.alphabet_size,)*config.n,device)
    classifier.load_state_dict(payload['classifier_teacher'])
    if classifier.past_fe!=payload['counter'].evaluations:
        raise ValueError('Classifier history does not match checkpoint FE')
    payload['resolved_config']=config
    return policy,payload
