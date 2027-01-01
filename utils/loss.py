"""Independent PPO actor, conditional NLL and prefix regularization losses."""
import torch


def fresh_actor_terms(live, old, actions, advantages, clip_epsilon=None, entropy_coef=0.):
    log_ratio = (live-old.detach()).gather(-1,actions.long().unsqueeze(-1)).squeeze(-1)
    ratio = log_ratio.exp()
    advantage = advantages.detach().to(log_ratio.dtype)[:,None]
    weighted = ratio*advantage
    if clip_epsilon is not None:
        clipped = ratio.clamp(1-clip_epsilon,1+clip_epsilon)
        weighted = torch.minimum(weighted,clipped*advantage)
        clip_fraction = (ratio!=clipped).float().mean()
    else:
        clip_fraction = ratio.new_zeros((),dtype=torch.float32)
    entropy_input = live if entropy_coef else live.detach()
    entropy = -(entropy_input.exp()*entropy_input.masked_fill(entropy_input.isneginf(),0.)).sum(-1).mean()
    return -weighted.mean(),entropy,ratio,clip_fraction


def fresh_prefix_kl(live, behavior, *, sum_variables=True):
    behavior = behavior.detach()
    if not sum_variables:
        delta = (behavior-live).masked_fill(behavior.isneginf(),0.)
        return (behavior.exp()*delta).sum(-1).mean()
    behavior = behavior.double()
    masked = behavior.isneginf()
    delta = behavior.masked_fill(masked,0.)-live.double().masked_fill(masked,0.)
    return (behavior.exp()*delta).sum(dim=(-1,-2)).mean()


def sampled_endpoint_nll(log_probs, *, endpoint_count=None, dimension=1):
    if endpoint_count is None:
        return -log_probs.mean()/dimension
    return -log_probs.sum()/(endpoint_count*dimension)


def per_bit_surrogate_loss(live, old, actions, advantages, *, kl_coef,
                           entropy_coef, clipping, clip_epsilon, return_actor=False):
    actor,entropy,ratio,fraction = fresh_actor_terms(live,old,actions,advantages,
        clip_epsilon if clipping else None,entropy_coef)
    kl = fresh_prefix_kl(live,old,sum_variables=False)
    loss = actor+kl_coef*kl
    if entropy_coef:
        loss = loss-entropy_coef*entropy
    diagnostics = dict(ppo_actor_loss=actor.detach(),kl=kl.detach(),kl_penalty=(kl_coef*kl).detach(),
        ppo_entropy=entropy.detach(),ppo_clip_fraction=fraction.detach(),
        ratio_mean=ratio.detach().mean(),ratio_max=ratio.detach().amax())
    return (loss,diagnostics,actor) if return_actor else (loss,diagnostics)
