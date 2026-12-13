"""Joint-density importance estimators for the auxiliary policy."""
import math
import torch

from utils.loss import fresh_prefix_kl


def empty_context(rows, policy, device):
    return torch.empty(rows,policy.conditioning_dim,device=device)


def joint_log_prob(policy, solutions, chunk_size):
    """Compute joint log p(x) in chunks; retain the live autograd graph."""
    return torch.cat([policy.log_prob(part,empty_context(len(part),policy,part.device))
                      for part in solutions.split(chunk_size)])


def proposal_terms(log_p, log_pb, utility, dimension, kappa, dual, h2_coef):
    """The proposal denominator is frozen and remains a whole-solution density."""
    log_pb=log_pb.detach().double()
    utility=utility.detach().double()
    log_ratio=log_p.double()-log_pb
    collision_logits=2*log_p.double()-log_pb
    log_collision=torch.logsumexp(collision_logits,0)-math.log(len(log_p))
    ratio=log_ratio.exp()
    quality=(ratio*utility).mean()
    h2=h2_coef*log_collision/dimension
    quality_loss=dual*(kappa-quality)
    w_is=torch.softmax(log_ratio.detach(),0)
    w_c=torch.softmax(collision_logits.detach(),0)
    diagnostics=dict(aux_loss_h2=h2.detach(),aux_loss_quality=quality_loss.detach(),
        aux_log_collision_train=log_collision.detach(),aux_quality_is=quality.detach(),
        aux_is_ess_fraction=(w_is.square().sum().reciprocal()/len(log_p)).detach(),
        aux_collision_ess_fraction=(w_c.square().sum().reciprocal()/len(log_p)).detach(),
        aux_is_mass_estimate=ratio.detach().mean(),aux_log_ratio_min=log_ratio.detach().min(),
        aux_log_ratio_max=log_ratio.detach().max(),aux_max_collision_weight=w_c.max())
    return h2+quality_loss,diagnostics


def prefix_kl(live_policy, reference_solutions, reference_logs):
    live=live_policy.action_logits(reference_solutions,
        empty_context(len(reference_solutions),live_policy,reference_solutions.device)).log_softmax(-1)
    return fresh_prefix_kl(live,reference_logs,sum_variables=False)


@torch.no_grad()
def collision_holdout(policy, solutions, chunk_size):
    """Fresh Y~p: E_p[p(Y)] estimates collision probability."""
    logs=joint_log_prob(policy,solutions,chunk_size)
    value=torch.logsumexp(logs,0)-math.log(len(logs))
    return value,-value
