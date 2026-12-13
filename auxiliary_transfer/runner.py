"""Shared FE runner with auxiliary p-q strategy and separate run metadata."""
import hashlib

from environment.continuous_runner import train_continuous
from utils.run_naming import experiment_name,problem_label
from .config import METHOD,OBJECTIVE_ID
from .strategy import AuxiliaryConditionalICON


AUX_FIELDS=('aux_status','aux_initialized','aux_steps_attempted','aux_steps_accepted',
    'aux_steps_rejected','aux_refreshes','aux_stop_reason','aux_loss_h2','aux_loss_quality',
    'aux_prefix_kl','aux_grad_norm','aux_kappa','aux_dual_before','aux_dual_after',
    'aux_dual_at_cap','aux_utility_pilot_min','aux_utility_pilot_mean','aux_utility_pilot_max',
    'aux_utility_validation_mean','aux_quality_violation','aux_quality_is','aux_log_collision_train',
    'aux_log_collision_holdout','aux_h2_holdout','aux_log_effective_support',
    'aux_is_ess_fraction','aux_is_mass_estimate','aux_collision_ess_fraction',
    'aux_log_ratio_min','aux_log_ratio_max','aux_max_collision_weight',
    'aux_panel_unique_fraction','aux_validation_archive_hit_rate',
    'aux_validation_duplicate_pair_rate','q_teacher_nll_before','q_teacher_nll_after',
    'q_prefix_kl','q_grad_norm','q_updates','aux_updates','classifier_updates',
    'total_actor_updates','q_updates_total','aux_updates_total','classifier_updates_total',
    'total_actor_updates_total','additional_oracle_calls','aux_steps_attempted_total',
    'aux_steps_accepted_total','aux_steps_rejected_total')


def metadata(config):
    return dict(algorithm=METHOD,objective=METHOD,objective_id=OBJECTIVE_ID,
        method=METHOD,internal_reference_algorithm='sequential-ct-nll',
        q_actor='teacher-weighted-nll-plus-forward-prefix-kl',
        p_actor='importance-sampled-quality-constrained-H2',
        teacher_prior='learned-auxiliary-policy',teacher_proposal='same-frozen-auxiliary-policy',
        anchors='separate-unevaluated-q-behavior-samples',q_ppo='warmup-only',
        h2_density='joint-marginal-natural-order-no-latent',evaluation_dedup='off',
        additional_oracle_calls=0,ratio_scope='none',
        kl_scope='q-on-evaluated-prefixes-p-on-round-frozen-prefixes',
        kl_direction='behavior||live',kl_reduction='mean-variables-mean-batch',
        nll_reduction='weighted-joint-loglikelihood-divided-by-dimension',
        training_phases='warmup-ppo-or-p-h2-quality-kl-then-q-weighted-nll-kl',
        fresh_actor='warmup-only',teacher_target='p-after-times-exp-beta-classifier-probability',
        teacher_panel='fresh-p-after-independent-of-p-training-proposals',
        teacher_source='learned-auxiliary-policy',teacher_proposal_snapshot='post-p-update',
        teacher_endpoint_sampling='full-weighted-panel-per-q-step',
        nll_phase_kl='q-behavior-on-evaluated-prefixes',
        effective_reward='classifier-utility-in-p-and-teacher;rank-in-warmup-ppo',
        sequential_nll_epochs_role='q-main-only',ppo_epochs_role='q-warmup-only',
        aux_h2_estimator='logmeanexp(2 log p_live - log p_proposal)',
        aux_quality_estimator='mean(exp(log p_live-log p_proposal)*classifier-utility)',
        aux_h2_divided_by_dimension=True,aux_kl_prefix_mean=True)


def run_directory_name(config,started_at=None):
    problem=problem_label(config.problem,config.n,config.epistasis,config.instance_source,
                          config.instance,config.seed)
    settings={k:v for k,v in config.to_dict().items() if k not in
              ('out','device','log_every','save_every','threads','seed')}
    tag=hashlib.sha256(repr(settings).encode()).hexdigest()[:6]
    return experiment_name(f'{METHOD}-{tag}',problem,started_at)


def train(config,resume=None):
    config.validate()
    extra=metadata(config)
    def factory(settings,alphabet_size,device):
        strategy=AuxiliaryConditionalICON(settings,alphabet_size,device)
        q_count=strategy.policy.parameter_counts()['total']
        p_count=strategy.aux_policy.parameter_counts()['total']
        extra.update(q_parameter_count=q_count,p_parameter_count=p_count,
                     actor_parameter_count=q_count+p_count)
        return strategy
    return train_continuous(config,resume,strategy_factory=factory,
                            extra_columns=AUX_FIELDS,extra_metadata=extra,run_name=run_directory_name)
