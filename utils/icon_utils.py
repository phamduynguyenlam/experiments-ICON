"""Create the same packed per-variable autoregressive policy for both actors."""
from .continuous_policy import ContinuousARPolicy

ARCHITECTURE = 'continuous-ar-v1'


def make_policy(config, alphabet_size, device='cpu'):
    sizes = None
    if config.problem=='nasbench101':
        from benchmarks.nasbench101 import ACTION_SIZES
        sizes = ACTION_SIZES
    elif config.problem=='nk3':
        sizes = (alphabet_size,)*config.n
    elif alphabet_size!=2:
        raise ValueError('This benchmark requires binary actions')
    return ContinuousARPolicy(config.n,config.hidden,config.layers,
        config.embedding_dim,uniform_mix=config.ppo_uniform_mix,action_sizes=sizes).to(device)



def policy_metadata(policy, config):
    replay = config.algorithm=='replay-ct-nll'
    hybrid = config.algorithm in ('classifier-ct-nll','sequential-ct-nll')
    result = dict(architecture_id=ARCHITECTURE,policy_arch='continuous-ar',
        algorithm=config.algorithm,objective=config.algorithm,
        objective_id=config.algorithm+('-v3' if config.algorithm=='sequential-ct-nll' else '-v2'),
        parameter_count=policy.parameter_counts()['total'],action_sizes=policy.action_sizes,
        ratio_scope='per-variable' if replay or hybrid else 'none',kl_direction='behavior||live',
        kl_reduction='mean-variables-mean-batch' if replay or hybrid else 'sum-variables-mean-batch',
        nll_reduction='mean-variables-mean-endpoints' if replay or hybrid else 'sum-variables-mean-endpoints',
        improvement_convention='>',
        effective_reward=config.reward if replay or hybrid else 'classifier-teacher',
        effective_baseline='none',
        warmup_kl_reduction='mean-variables-mean-batch' if not replay and config.teacher_warmup_actor=='fresh-ppo' else None,
        order='fixed-natural',fresh_ppo_scope='all-rounds-including-warmup')
    if hybrid:
        result.update(teacher_target='behavior-times-exp-beta-classifier',
                      teacher_panel='frozen-behavior-per-population',
                      teacher_endpoint_sampling='with-replacement-each-adam-step',
                      fresh_actor='per-variable-ppo',
                      kl_scope='once-on-fresh-generation-prefixes')
    if config.algorithm in ('acquisition-ppo','acquisition-nll'):
        ppo = config.algorithm=='acquisition-ppo'
        # v1 of acquisition-ppo was a different, removed design; v2 is evaluated teacher acquisition.
        result.update(objective_id='acquisition-ppo-v2' if ppo else 'acquisition-nll-v2',
            ratio_scope='per-variable' if ppo else 'none',kl_reduction='mean-variables-mean-batch',
            nll_reduction=None if ppo else 'rank-weighted-sum-endpoints-mean-variables',
            effective_reward=('rank-of-evaluated-teacher-endpoints' if ppo else 'elite-archive-fitness-percentile'),warmup_kl_reduction=None,
            training_phases='acquire-evaluate-update',
            anchors='unevaluated-behavior-samples-not-in-any-loss',
            teacher_target='behavior-times-classifier-score-transform',
            teacher_panel='shared-frozen-behavior-panel-per-round',
            teacher_endpoint_sampling='one-per-anchor-fixed-for-the-round',
            teacher_fallback='independent-behavior-sample',
            acquisition_warmup=f'uniform-panel-selection-{config.acquisition_warmup_update}-generator-update',
            kl_scope='forward-prefix-kl-behavior-on-evaluated-endpoints',
            actor=('teacher-guided-off-policy-clipped-surrogate-per-variable-ratio' if ppo
                   else 'exponential-elite-archive-percentile-weighted-joint-nll'))
    if config.algorithm in ('acquisition-ppo','acquisition-nll') and config.teacher_prior=='mutation':
        result.update(teacher_target='mutation-prior-times-classifier-score-transform',
            teacher_panel='frozen-mutation-panel-from-unevaluated-behavior-anchors',
            acquisition_prior='mutation',acquisition_warmup_source='behavior',
            acquisition_policy_reference='frozen-policy-for-per-variable-ratio-and-prefix-KL')
    if config.algorithm in ('acquisition-ppo','acquisition-nll') and config.teacher_prior=='uniform':
        result.update(anchors='unevaluated-product-uniform-samples-not-in-any-loss',
            teacher_target='uniform-times-classifier-score-transform',
            teacher_panel='shared-product-uniform-panel-per-round',
            teacher_fallback='independent-product-uniform-sample',
            acquisition_prior='uniform',acquisition_warmup_source='product-uniform',
            acquisition_policy_reference='frozen-policy-for-ratio-and-KL-only')
    if config.classifier_type in ('history-max','history-mean'):
        statistic = 'max' if config.classifier_type=='history-max' else 'mean'
        result.update(classifier_target=f'P(f(candidate)>= {statistic}(past-history-fitness))',
                      classifier_threshold_scope='past-history-frozen-per-round',
                      classifier_anchor_conditioned=False,
                      improvement_label=f'f(candidate)>={statistic}(past-history-fitness)')
    if config.classifier_type=='batch-mean':
        result.update(classifier_target='P(f(candidate)>mean(current-evaluated-batch-fitness))',
                      classifier_threshold_scope='current-evaluated-batch-frozen-per-round',
                      classifier_anchor_conditioned=False,
                      improvement_label='f(candidate)>mean(current-evaluated-batch-fitness)')
    if config.classifier_min_distance:
        result.update(improvement_label=f'f(x\')>f(x)+tau and hamming(x\',x)>={config.classifier_min_distance}',
                      classifier_distance_feature='normalized-hamming-input-to-pair-head')
    if config.classifier_distance_schedule=='adaptive':
        n = config.n
        result.update(improvement_label="f(x')>f(x)+tau and hamming(x',x)>=D_t",
            classifier_distance_feature='normalized-hamming-and-D_t/n-inputs-to-pair-head',
            classifier_distance_rule=(f'D_t=min(round({config.classifier_distance_max_fraction}*{n}),'
                f'floor({config.classifier_distance_fe_fraction}*{n}*FE/budget)'
                f'+stall_level*round({config.classifier_distance_step_fraction}*{n})); stall_level+=1 every '
                f'{config.classifier_distance_stall_fe} FE without best improvement, reset to 0 on improvement'))
    if config.classifier_distance_schedule=='stall-increment':
        result.update(classifier_distance_feature='normalized-hamming-and-D_t/n-inputs-to-pair-head',
            classifier_distance_rule=(f'D_t=min(n,{config.classifier_min_distance}+raises); raises+=1 after '
                f'{config.classifier_distance_stall_rounds} consecutive rounds without a new best; '
                'the stall counter resets on improvement and D_t remains at its current value'))
    if config.classifier_distance_panel_quantile:
        result.update(classifier_distance_cap=(f'D=min(scheduled D, floor(q{config.classifier_distance_panel_quantile:g} '
                                               "of hamming(panel candidate, anchor) on the latest panel))"),
                      classifier_distance_feature='normalized-hamming-and-D/n-inputs-to-pair-head')
    if config.classifier_distance_mode=='train-filter':
        result.update(improvement_label="f(x')>f(x)+tau",
                      classifier_training_filter=("hamming(x',x)>=D_t" if
                          config.classifier_distance_schedule=='stall-increment' else
                          f"hamming(x',x)>={config.classifier_min_distance}"),
                      classifier_validation_filter='same as training',
                      classifier_distance_mode='train-filter')
    if config.classifier_pair_sampling=='mixed-recent':
        result.update(classifier_pair_sampling='half-distant-history-half-nonidentical-recent',
                      classifier_recent_window=config.classifier_recent_window,
                      classifier_training_filter=f'50% history hamming>={config.classifier_min_distance}; '
                                                 '50% recent evaluations hamming>0',
                      classifier_validation_filter='same mixture within held-out solution-key split')
    if config.teacher_best_neighbors:
        result.update(teacher_best_neighbors='unevaluated-1-flip-neighbours-of-best-appended-to-panel')
    if config.teacher_perturb_candidates:
        result.update(teacher_perturbation=(f'{config.teacher_perturb_candidates} copies of uniformly chosen top-10 '
                                            'elites with max(1,D) random bit flips appended to panel'
                                            +(' once stall_level>0' if config.classifier_distance_schedule=='adaptive'
                                              else '')))
    if config.teacher_best_neighbors or config.teacher_perturb_candidates:
        result.update(teacher_extra_candidate_weight='classifier-score-only, self-normalized with the behavior draws')
        if config.problem=='nasbench101':
            if config.teacher_best_neighbors:
                result['teacher_best_neighbors'] = 'unevaluated-hamming-1-categorical-neighbours-of-best-appended-to-panel'
            if config.teacher_perturb_candidates:
                result['teacher_perturbation'] = result['teacher_perturbation'].replace(
                    'random bit flips','distinct random variable changes to uniformly chosen alternative categories')
    if config.dedup_evaluations!='off':
        result.update(evaluation_dedup=('acquisition-panel-masked-then-behavior-rejection'
                                        if config.algorithm in ('acquisition-ppo','acquisition-nll')
                                        else 'behavior-rejection')+'-against-archive-and-batch')
    if config.dedup_evaluations=='reuse':
        result.update(dedup_reuse='archived-proposals-join-update-with-stored-fitness-no-fe')
    if config.algorithm=='sequential-ct-nll':
        result.update(training_phases='ppo-then-nll',teacher_source=config.sequential_teacher,
                      teacher_proposal_snapshot='post-ppo',
                      nll_phase_kl='frozen-post-ppo-sampled-prefixes',
                      teacher_target=('post-ppo-times-classifier-score' if config.sequential_teacher=='classifier'
                                      else 'post-ppo-restricted-to-known-improving-fitness'))
        if config.teacher_prior_temperature!=1:
            tau = f'{config.teacher_prior_temperature:g}'
            result.update(teacher_target=(f'(post-ppo-times-classifier-score)^{tau}'
                                          if config.sequential_teacher=='classifier'
                                          else f'post-ppo^{tau}-restricted-to-known-improving-fitness'),
                          teacher_weight=f'score^{tau}*post-ppo^({tau}-1), self-normalized per anchor')
    if config.teacher_proposal=='mutation':
        result.update(teacher_target='evaluated-anchor-mutation-mixture-times-classifier-score',
            teacher_panel='fixed-size-coordinate-mutation-panel-of-current-evaluated-batch',
            teacher_proposal_snapshot='current-evaluated-batch-before-classifier-observe',
            teacher_mutation_epsilon=config.teacher_mutation_eps,
            teacher_mutation_coordinate='redraw-uniform-valid-action-with-probability-epsilon',
            teacher_weight='classifier-score-transform-self-normalized-per-anchor')
        if config.teacher_mutation_scope=='own-anchor':
            result.update(teacher_target='per-anchor-coordinate-mutation-times-classifier-score',
                teacher_panel='balanced-candidate-subsets-owned-by-current-evaluated-anchors',
                teacher_weight='classifier-score-transform-normalized-over-own-anchor-candidates')
    if config.teacher_conditioning=='marginal':
        result.update(teacher_conditioning='marginal',
            teacher_target='prior-times-exp-beta-mean-pairwise-probability',
            teacher_reference='current-fresh-generation-batch-with-draw-multiplicity',
            teacher_reference_count=config.batch_size,
            teacher_weight='exp-beta-mean-probability-with-prior-proposal-correction',
            teacher_score_diagnostic='teacher_selected_score_mean-is-raw-per-reference-probability')
    if config.teacher_conditioning=='global':
        result.update(teacher_conditioning='global',
            teacher_target='prior-times-mean-exp-beta-pairwise-probability',
            teacher_reference='current-fresh-generation-batch-with-draw-multiplicity',
            teacher_normalization='global-reference-candidate-softmax',
            teacher_weight='candidate-marginal-of-global-exp-beta-probability',
            teacher_endpoint_sampling='B-times-K-iid-draws-from-candidate-marginal-per-update',
            teacher_score_diagnostic='teacher_selected_score_mean-is-raw-probability-averaged-over-uniform-references',
            teacher_objective_interpretation='no-log-target-ablation-not-exact-joint-PPO-NLL-optimization')
    return result
