"""Configuration for the independent auxiliary p and primary q policies."""
from dataclasses import dataclass, fields
import math

from main_olco import Config, parser as olco_parser

METHOD = 'auxiliary-ct-nll'
OBJECTIVE_ID = 'auxiliary-ct-nll-h2-constrained-v1'

# Legacy fields inherited only so the shared runner/classifier can be reused.
# They have no effect on this method and are absent from its CLI and run hash.
UNUSED_FIELDS = frozenset(('latent_refresh_every','replay_latent_sampling',
    'fresh_ppo_coef','replay_pool_size','replay_capacity','replay_topk','replay_selection',
    'replay_temperature','replay_coef','transfer_teacher_normalization',
    'transfer_density_lambda','transfer_density_bandwidth','transfer_margin_schedule',
    'transfer_margin_retain','transfer_margin_anchor_fraction','transfer_margin_rise',
    'transfer_margin_warmup_fe','margin_negative_start_fe','transfer_samples',
    'classifier_rank_window','classifier_rank_rho','classifier_rank_kappa',
    'classifier_distance_step_fraction','classifier_distance_max_fraction',
    'classifier_distance_fe_fraction','classifier_distance_stall_fe',
    'classifier_distance_panel_quantile','teacher_perturb_candidates',
    'teacher_best_neighbors','teacher_prior','teacher_proposal',
    'kernel_mode','kernel_train','kernel_rank','kernel_candidates',
    'kernel_distance','kernel_steps','kernel_lr','kernel_batch_size','kernel_q_rows',
    'kernel_ppo_rows','kernel_skip_ppo','teacher_uniform_prob','teacher_warmup_actor',
    'sequential_teacher','sequential_kl_samples','teacher_prior_temperature',
    'sequential_latent','acquisition_warmup_update','acquisition_nll_beta',
    'acquisition_nll_reference_size','dedup_block_size','dedup_max_blocks'))


@dataclass
class AuxiliaryTransferConfig(Config):
    algorithm: str = 'sequential-ct-nll'  # Internal compatibility key only.
    teacher_audit: bool = False
    teacher_score_power: float = 10.
    sequential_nll_epochs: int = 50
    aux_steps: int = 20
    aux_lr: float = .0001
    aux_samples: int = 256
    aux_refresh_every: int = 5
    aux_anchors: int = 10
    aux_kl_samples: int = 10
    aux_kl_coef: float = 1.
    aux_h2_coef: float = 1.
    aux_quality_quantile: float = .6
    aux_dual_init: float = 1.
    aux_dual_lr: float = .1
    aux_dual_max: float = 100.
    aux_validation_samples: int = 256
    aux_min_is_ess_fraction: float = .25
    aux_max_prefix_kl: float = .002

    def validate(self):
        super().validate()
        defaults=AuxiliaryTransferConfig()
        for name in UNUSED_FIELDS:
            if getattr(self,name)!=getattr(defaults,name):
                raise ValueError(f'{name.replace("_","-")} is not used by {METHOD}')
        if self.algorithm != 'sequential-ct-nll':
            raise ValueError('The auxiliary add-on does not allow --algorithm')
        if self.problem not in ('qubo','nk','nk3','nasbench101'):
            raise ValueError(f'{METHOD} supports QUBO, NK, NK3 and NAS-Bench-101')
        required = dict(latent_dim=0,generation_order='natural',cross_training='none',
            classifier_type='pairwise',classifier_min_distance=0,classifier_distance_mode='label',
            classifier_distance_schedule='fixed',classifier_distance_panel_quantile=0.,
            teacher_prior='behavior',teacher_proposal='behavior',teacher_score_transform='exponential',
            teacher_prob_floor=0.,teacher_audit=False,dedup_evaluations='off',kernel_mode='off',
            sequential_teacher='classifier',teacher_perturb_candidates=0,teacher_best_neighbors=False,
            classifier_signal='fitness',teacher_prior_temperature=1.,sequential_latent='anchor',
            margin_mode='positive')
        for name, expected in required.items():
            if getattr(self,name)!=expected:
                raise ValueError(f'{name.replace("_","-")} must be {expected!r} for {METHOD}')
        if self.transfer_samples!=2:
            raise ValueError('transfer-samples is unused: q trains on the full weighted panel')
        for name in ('aux_steps','aux_samples','aux_refresh_every','aux_anchors','aux_kl_samples',
                     'aux_validation_samples','sequential_nll_epochs'):
            value=getattr(self,name)
            if type(value) is not int or value<1:
                raise ValueError(f'{name.replace("_","-")} must be a positive integer')
        for name in ('aux_lr','aux_kl_coef','aux_h2_coef','aux_dual_init','aux_dual_lr','aux_dual_max',
                     'aux_quality_quantile','aux_min_is_ess_fraction','aux_max_prefix_kl'):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
                raise ValueError(f'{name.replace("_","-")} must be finite')
        if self.aux_lr<=0 or self.aux_kl_coef<0 or self.aux_h2_coef<0 or self.aux_dual_init<0 \
                or self.aux_dual_lr<0 or self.aux_dual_max<=0 or self.aux_dual_init>self.aux_dual_max \
                or not 0<=self.aux_quality_quantile<=1 or not 0<self.aux_min_is_ess_fraction<=1 \
                or self.aux_max_prefix_kl<0:
            raise ValueError('Invalid auxiliary learning, dual, quantile, ESS or KL settings')
        return self

    def to_dict(self):
        # Keep the base Config serializer unchanged for all existing algorithms.
        settings=super().to_dict()
        settings.update({field.name:getattr(self,field.name) for field in fields(AuxiliaryTransferConfig)
                         if field.name.startswith('aux_')})
        settings['method']=METHOD
        for name in UNUSED_FIELDS:
            settings.pop(name,None)
        return settings


AUX_NAMES=tuple(field.name for field in fields(AuxiliaryTransferConfig)
                if field.name not in {f.name for f in fields(Config)} and field.name.startswith('aux_'))


def parser():
    cli=olco_parser()
    cli.description='Auxiliary p-q conditional transfer with quality-constrained collision entropy.'
    cli.set_defaults(algorithm='sequential-ct-nll',teacher_audit=False,teacher_score_power=10.,
                     sequential_nll_epochs=50)
    for action in cli._actions:
        if action.dest in ('algorithm',*UNUSED_FIELDS):
            for option in action.option_strings:
                cli._option_string_actions.pop(option,None)
    cli._actions[:]=[action for action in cli._actions if action.dest not in ('algorithm',*UNUSED_FIELDS)]
    for group in cli._action_groups:
        group._group_actions[:]=[action for action in group._group_actions
                                  if action.dest not in ('algorithm',*UNUSED_FIELDS)]
    for field in fields(AuxiliaryTransferConfig):
        if field.name in AUX_NAMES:
            cli.add_argument('--'+field.name.replace('_','-'),type=type(field.default),
                             default=field.default)
    return cli
