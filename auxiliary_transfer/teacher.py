"""Classifier utilities and the finite-panel teacher from learned p."""
import torch

from conditional_transfer.classifier import solution_keys
from .proposal import empty_context


@torch.no_grad()
def sample_policy(policy, count, generator):
    context=empty_context(count,policy,next(policy.parameters()).device)
    return policy.sample(context,generator=generator)


@torch.no_grad()
def classifier_scores(classifier, candidates, anchors):
    normalized_margin=classifier.margin/classifier.s0
    return classifier.model.panel_logits(candidates,anchors,normalized_margin).sigmoid().detach()


@torch.no_grad()
def candidate_utility(classifier, candidates, anchors):
    return classifier_scores(classifier,candidates,anchors).mean(0).double()


@torch.no_grad()
def teacher_panel(classifier, policy, anchors, count, beta, generator, history_keys):
    candidates=sample_policy(policy,count,generator)
    scores=classifier_scores(classifier,candidates,anchors).double()
    weights=torch.softmax(beta*scores,dim=1)
    mean_weights=weights.mean(0).detach()
    unique=len(set(solution_keys(candidates)))
    novel=sum(key not in history_keys for key in solution_keys(candidates))
    metrics=dict(teacher_pool_draws=count,teacher_pool_unique=unique,
        teacher_candidate_novel_fraction=novel/count,
        teacher_weight_ess=(weights.square().sum(1).reciprocal().mean()).item(),
        teacher_max_weight=weights.max().item(),teacher_valid_anchors=len(anchors))
    return candidates,mean_weights,metrics
