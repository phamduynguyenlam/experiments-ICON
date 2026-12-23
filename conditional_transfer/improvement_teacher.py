"""Frozen-panel importance sampling for the sampled-endpoint teacher."""
from dataclasses import dataclass
import math
from time import perf_counter

import torch
from torch.nn import functional as F

from .classifier import far_enough, solution_keys
from .classifier_panel import _uniform_solutions


def joint_log_probs(policy, solutions, latent=None):
    if latent is None:
        latent = next(policy.parameters()).new_empty(len(solutions),0)
    return policy.log_prob(solutions,latent)


def panel_latents(policy, size):
    """Empty context rows for the unconditional policy API."""
    reference = next(policy.parameters())
    return reference.new_empty(size,0)


def log_teacher_score(logits, transform, beta, floor):
    log_probability = F.logsigmoid(logits.double())
    if floor==1:
        log_probability = torch.zeros_like(log_probability)
    elif floor:
        log_probability = torch.logaddexp(log_probability+math.log1p(-floor),
                                          log_probability.new_tensor(math.log(floor)))
    if transform=='exponential':
        return beta*log_probability.exp()
    return (beta if transform=='power' else 1.)*log_probability


def whole_solution_mixture(log_behavior, log_uniform, epsilon):
    return torch.logaddexp(log_behavior+math.log1p(-epsilon),
                           log_behavior.new_tensor(log_uniform+math.log(epsilon)))


def tempered_prior_log_mass(log_score, log_proposal, temperature):
    """Log importance mass of the target (q_s * s)^tau under proposal q_s.

    log w = tau * log s + (tau - 1) * log q_s, the closed-form solution of
    min_q KL(q || q_s) - E_q[log s] - alpha * H(q) with tau = 1 / (1 + alpha).
    """
    return temperature*log_score+(temperature-1.)*log_proposal


def target_kl(weights, support_size=None):
    """Self-normalized estimate of KL(p || proposal) per anchor, averaged: sum_m w log(M w)."""
    if not len(weights):
        return None
    size = weights.shape[1] if support_size is None else support_size[:,None]
    terms = torch.where(weights>0,weights*(weights*size).log(),weights.new_zeros(()))
    return terms.sum(1).mean().item()


def mutation_pool(anchors, action_sizes, count, epsilon, generator, *, scope='shared'):
    """Draw from the uniform mixture of independent coordinate mutations of evaluated anchors.

    A selected coordinate is redrawn uniformly over its valid actions, so it may keep its
    original value. Repeated source anchors and repeated candidate encodings are retained.
    """
    if not len(anchors):
        raise ValueError('Mutation teacher needs at least one evaluated anchor')
    device = anchors.device
    if scope=='own-anchor':
        if count<len(anchors):
            raise ValueError('own-anchor mutation needs at least one candidate per anchor')
        # Balanced ownership keeps the total panel size unchanged and guarantees every row support.
        source_rows = torch.arange(count,device=device)%len(anchors)
        source_rows = source_rows[torch.randperm(count,device=device,generator=generator)]
    elif scope=='shared':
        source_rows = torch.randint(len(anchors),(count,),device=device,generator=generator)
    else:
        raise ValueError('Unknown mutation scope')
    bases = anchors[source_rows]
    replacements = _uniform_solutions(count,action_sizes,device,generator)
    resample = torch.rand((count,anchors.shape[1]),device=device,generator=generator)<epsilon
    pool = torch.where(resample,replacements,bases)
    return pool,source_rows,bases


def normalized_teacher_weights(log_score, log_target=0., log_proposal=0., credible=None):
    log_mass = (log_score+log_target-log_proposal).detach()
    if torch.isnan(log_mass).any() or torch.isposinf(log_mass).any():
        raise FloatingPointError('Invalid teacher importance weights')
    valid = torch.isfinite(log_mass).any(1)
    if credible is not None:
        valid &= credible
    rows = valid.nonzero(as_tuple=True)[0]
    return rows,log_mass[rows].softmax(1)


@dataclass(frozen=True)
class SampledTeacherContext:
    pool: torch.Tensor
    weights: torch.Tensor
    novel: torch.Tensor
    metrics: dict
    anchor_indices: torch.Tensor
    scores: torch.Tensor
    latents: torch.Tensor | None = None

    def sample_indices(self, count, rng):
        return torch.multinomial(self.weights,count,replacement=True,generator=rng)

    @classmethod
    @torch.no_grad()
    def from_known_fitness(cls, classifier, policy, anchors, rewards, pool_rng):
        """Exact indicator on already evaluated q_new draws; unknown draws carry zero mass."""
        size = classifier.config.teacher_candidates
        latents = panel_latents(policy,size)
        pool = policy.sample(latents,generator=pool_rng)
        keys = solution_keys(pool)
        known = classifier.known_fitness
        fitness = torch.tensor([known.get(key,float('-inf')) for key in keys],dtype=torch.double)
        gaps = fitness[None,:]-rewards.detach().double().cpu()[:,None]
        # Same strict convention (and minimum Hamming distance) as the pairwise classifier label.
        eligible = gaps>classifier.margin
        if classifier.min_distance:
            eligible &= far_enough(pool[None].cpu(),anchors[:,None].cpu(),classifier.min_distance)
        rows = eligible.any(1).nonzero(as_tuple=True)[0]
        temperature = classifier.config.teacher_prior_temperature
        if temperature==1:
            weights = eligible[rows].double()
            weights = weights/weights.sum(1,keepdim=True)
        else:
            # The indicator is invariant to the power; only the q_s factor is tempered.
            log_behavior = torch.cat([joint_log_probs(policy,x) for x in
                                      pool.split(classifier.config.likelihood_chunk_size)]).double().cpu()
            log_score = torch.zeros_like(gaps).masked_fill(~eligible,-torch.inf)
            log_mass = tempered_prior_log_mass(log_score[rows],log_behavior,temperature)
            weights = log_mass.softmax(1)
        metrics = dict(teacher_pool_draws=size,teacher_pool_unique=len(set(keys)),
                       teacher_valid_anchors=len(rows),teacher_archive_unique=len(known),
                       teacher_candidate_novel_fraction=sum(key not in known for key in keys)/size,
                       teacher_weight_ess=weights.square().sum(1).reciprocal().mean().item() if len(rows) else None,
                       teacher_max_weight=weights.max().item() if len(rows) else None,
                       teacher_target_kl=target_kl(weights))
        return cls(pool,weights,torch.tensor([key not in known for key in keys]),metrics,rows,
                   eligible[rows].double(),latents)

    @classmethod
    @torch.no_grad()
    def prepare(cls, classifier, behavior, anchors, thresholds, pool_rng, component_rng, *, extra_rng=None):
        """extra_rng enables the pairwise classifier's added candidates (best-solution neighbours and
        elite perturbations), appended after the behavior draws with fresh latents; the teacher
        normalizes classifier-score weights over the whole panel."""
        config = classifier.config
        size,device = config.teacher_candidates,anchors.device
        started = perf_counter() if config.debug else None
        latent = panel_latents(behavior,size)
        mutation_info = {}
        if config.teacher_proposal=='behavior':
            pool = behavior.sample(latent,generator=pool_rng)
        elif config.teacher_proposal=='mutation':
            pool,sources,bases = mutation_pool(anchors,classifier.action_sizes,size,
                                               config.teacher_mutation_eps,pool_rng,
                                               scope=config.teacher_mutation_scope)
            distances = (pool!=bases).sum(1).double()
            mutation_info = dict(teacher_mutation_epsilon=config.teacher_mutation_eps,
                teacher_mutation_source_unique=len(sources.unique()),
                teacher_mutation_changed_fraction=(distances/anchors.shape[1]).mean().item(),
                teacher_mutation_hamming_mean=distances.mean().item())
        elif config.teacher_proposal=='uniform':
            pool = _uniform_solutions(size,classifier.action_sizes,device,pool_rng)
        else:
            uniform = torch.rand(size,generator=component_rng)<config.teacher_uniform_prob
            uniform_count = int(uniform.sum())
            uniform = uniform.to(device)
            pool = torch.empty((size,anchors.shape[1]),dtype=torch.long,device=device)
            if uniform_count:
                pool[uniform] = _uniform_solutions(uniform_count,classifier.action_sizes,device,pool_rng)
            if uniform_count<size:
                pool[~uniform] = behavior.sample(latent[~uniform],generator=pool_rng)
        extra_info = {}
        if extra_rng is not None:
            extras,extra_info = classifier.panel_extras(extra_rng)
            if extras is not None:
                pool = torch.cat([pool,extras.to(pool)])
                latent = torch.cat([latent,panel_latents(behavior,len(extras)).to(latent)])
        if config.debug and pool.is_cuda:
            torch.cuda.synchronize(device)
        sampling_seconds = perf_counter()-started if config.debug else None
        started = perf_counter() if config.debug else None
        if config.classifier_type=='pairwise':
            classifier.observe_panel(pool,anchors)
            logits = classifier.model.panel_logits(pool,anchors,classifier.margin/classifier.s0,
                                                   **classifier.distance_inputs())
        else:
            logits = torch.cat([classifier.logits(x,t) for x,t in zip(
                pool.repeat(len(anchors),1).split(config.likelihood_chunk_size),
                thresholds.repeat_interleave(size).split(config.likelihood_chunk_size),strict=True)]).reshape(len(anchors),size)
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite classifier logits')
        log_score = log_teacher_score(logits,config.teacher_score_transform,
                                     config.teacher_score_power,config.teacher_prob_floor)
        marginal_info = {}
        if config.teacher_conditioning=='marginal':
            mean_scores = logits.double().sigmoid().mean(dim=0,keepdim=True)
            log_score = (config.teacher_score_power*mean_scores).expand_as(logits)
            marginal_info = dict(teacher_reference_count=len(anchors),
                teacher_marginal_score_mean=mean_scores.mean().item(),
                teacher_marginal_score_min=mean_scores.min().item(),
                teacher_marginal_score_max=mean_scores.max().item())
        if config.teacher_proposal=='mutation' and config.teacher_mutation_scope=='own-anchor':
            ownership = sources[None,:]==torch.arange(len(anchors),device=device)[:,None]
            log_score = log_score.masked_fill(~ownership,-torch.inf)
        target = proposal = 0.
        if config.teacher_prior!=config.teacher_proposal:
            log_uniform = -sum(math.log(n) for n in classifier.action_sizes)
            log_behavior = torch.cat([joint_log_probs(behavior,x) for x in pool.split(config.likelihood_chunk_size)])
            target = log_uniform if config.teacher_prior=='uniform' else log_behavior
            if config.teacher_proposal=='mixture':
                proposal = whole_solution_mixture(log_behavior,log_uniform,config.teacher_uniform_prob)
            else:
                proposal = log_uniform if config.teacher_proposal=='uniform' else log_behavior
        elif config.teacher_prior_temperature!=1:
            # Prior and proposal are both q_s: target (q_s * s)^tau, proposal q_s.
            proposal = torch.cat([joint_log_probs(behavior,x) for x in pool.split(config.likelihood_chunk_size)])
            log_score = tempered_prior_log_mass(log_score,proposal.to(log_score.dtype),config.teacher_prior_temperature)
            proposal = 0.
        credible =((logits>=0).any(1) if classifier.adaptive_margin and
                    config.algorithm not in ('classifier-ct-nll','sequential-ct-nll',
                                             'acquisition-ppo','acquisition-nll') else None)
        if config.teacher_conditioning=='global':
            # Normalize over reference/candidate pairs before marginalizing references.
            # Replicating the candidate marginal preserves B*K endpoint draws in the trainer.
            joint_weights = log_score.flatten().softmax(0).reshape_as(log_score)
            reference_mass = joint_weights.sum(1)
            candidate_weights = joint_weights.sum(0)
            rows = torch.arange(len(anchors),device=log_score.device)
            weights = candidate_weights.expand(len(anchors),-1).contiguous()
            marginal_info.update(teacher_reference_count=len(anchors),
                teacher_reference_mass_min=reference_mass.min().item(),
                teacher_reference_mass_max=reference_mass.max().item(),
                teacher_reference_mass_ess=reference_mass.square().sum().reciprocal().item())
        else:
            rows,weights = normalized_teacher_weights(log_score,target,proposal,credible)
        keys = solution_keys(pool)
        novel = torch.tensor([key not in classifier.known_fitness for key in keys])
        scores = logits[rows].double().sigmoid().cpu()
        weights,rows = weights.cpu(),rows.cpu()
        metrics = dict(teacher_pool_draws=size,teacher_pool_unique=len(set(keys)),
                       teacher_valid_anchors=len(rows),teacher_archive_unique=len(classifier.known_fitness),
                       teacher_candidate_novel_fraction=novel.double().mean().item(),
                       teacher_weight_ess=weights.square().sum(1).reciprocal().mean().item() if len(rows) else None,
                       teacher_max_weight=weights.max().item() if len(rows) else None,
                       teacher_target_kl=target_kl(weights,
                           (weights>0).sum(1) if config.teacher_proposal=='mutation'
                           and config.teacher_mutation_scope=='own-anchor' else None))
        metrics.update(mutation_info,**marginal_info)
        if config.teacher_proposal=='mutation' and config.teacher_mutation_scope=='own-anchor':
            counts=torch.bincount(sources,minlength=len(anchors))
            metrics.update(teacher_mutation_candidates_per_anchor_min=int(counts.min()),
                           teacher_mutation_candidates_per_anchor_max=int(counts.max()))
        if extra_rng is not None:
            metrics.update(extra_info,teacher_extra_weight_mass=(weights[:,size:].sum(1).mean().item()
                                                                 if len(rows) and len(pool)>size else None))
        if config.debug:
            metrics.update(teacher_pool_seconds=sampling_seconds,teacher_pool_scoring_seconds=perf_counter()-started)
        return cls(pool,weights,novel,metrics,rows,scores,latent)
