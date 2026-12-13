"""Independent p update and weighted-panel q update."""
from copy import deepcopy

import torch

from utils.loss import fresh_prefix_kl
from utils.optim import clip_joint_grad_norm
from .proposal import empty_context, joint_log_prob, prefix_kl, proposal_terms
from .teacher import candidate_utility, sample_policy


def _finite(value):
    return bool(torch.isfinite(value).all().item())


def train_auxiliary(policy, optimizer, classifier, anchors, reference_solutions,
                    reference_logs, kappa, dual, config, proposal_rng):
    """Refresh frozen proposal blocks; reject a tentative step with model and Adam rollback."""
    attempted=accepted=rejected=refreshes=0
    last={}
    reason='complete'
    for step in range(config.aux_steps):
        if step%config.aux_refresh_every==0:
            proposal=deepcopy(policy).eval().requires_grad_(False)
            with torch.no_grad():
                Y=sample_policy(proposal,config.aux_samples,proposal_rng)
                log_pb=joint_log_prob(proposal,Y,config.likelihood_chunk_size).detach()
                utility=candidate_utility(classifier,Y,anchors).detach()
            refreshes+=1
            last['aux_panel_unique_fraction']=len(torch.unique(Y,dim=0))/len(Y)
        parameters_before=deepcopy(policy.state_dict())
        optimizer_before=deepcopy(optimizer.state_dict())
        optimizer.zero_grad(set_to_none=True)
        try:
            log_p=joint_log_prob(policy,Y,config.likelihood_chunk_size)
            objective,diagnostics=proposal_terms(log_p,log_pb,utility,config.n,kappa,dual,
                                                   config.aux_h2_coef)
            kl=prefix_kl(policy,reference_solutions,reference_logs)
            loss=objective+config.aux_kl_coef*kl
            last.update({key:value.item() for key,value in diagnostics.items()})
            last['aux_prefix_kl']=kl.item()
            if not _finite(loss):
                reason='nonfinite-loss'
                raise FloatingPointError(reason)
            loss.backward()
            norm=clip_joint_grad_norm(policy.parameters(),config.grad_clip)
            if not _finite(norm):
                reason='nonfinite-grad'
                raise FloatingPointError(reason)
            optimizer.step()
            attempted+=1
            with torch.no_grad():
                post_logs=joint_log_prob(policy,Y,config.likelihood_chunk_size)
                _,post=proposal_terms(post_logs,log_pb,utility,config.n,kappa,dual,config.aux_h2_coef)
                post_kl=prefix_kl(policy,reference_solutions,reference_logs)
                if not _finite(post_logs) or not _finite(post_kl):
                    reason='nonfinite-post-step'
                elif post_kl.item()>config.aux_max_prefix_kl:
                    reason='prefix-kl'
                elif post['aux_is_ess_fraction'].item()<config.aux_min_is_ess_fraction:
                    reason='is-ess'
                else:
                    reason='complete'
                if reason=='complete':
                    accepted+=1
                    last.update({key:value.item() for key,value in post.items()})
                    last.update(aux_prefix_kl=post_kl.item(),aux_grad_norm=norm.item())
                    continue
        except FloatingPointError:
            if not attempted or attempted==accepted:
                attempted+=1
        policy.load_state_dict(parameters_before)
        optimizer.load_state_dict(optimizer_before)
        rejected+=1
        break
    last.update(aux_steps_attempted=attempted,aux_steps_accepted=accepted,
                aux_steps_rejected=rejected,aux_refreshes=refreshes,aux_stop_reason=reason)
    return last


def train_primary(policy, optimizer, X, old_logs, candidates, weights, config):
    """Full weighted finite-panel NLL plus the fresh-prefix forward KL."""
    weights=weights.detach().double()
    old_logs=old_logs.detach()
    def losses():
        logq=joint_log_prob(policy,candidates,config.likelihood_chunk_size)
        nll=-(weights*logq).sum()/config.n
        live=policy.action_logits(X,empty_context(len(X),policy,X.device)).log_softmax(-1)
        kl=fresh_prefix_kl(live,old_logs,sum_variables=False)
        return nll,kl
    with torch.no_grad():
        before,_=losses()
    norm=None
    for _ in range(config.sequential_nll_epochs):
        optimizer.zero_grad(set_to_none=True)
        nll,kl=losses()
        loss=nll+config.ppo_kl_coef*kl
        if not _finite(loss):
            raise FloatingPointError('Nonfinite primary teacher loss')
        loss.backward()
        norm=clip_joint_grad_norm(policy.parameters(),config.grad_clip)
        optimizer.step()
    with torch.no_grad():
        after,kl=losses()
    return dict(q_teacher_nll_before=before.item(),q_teacher_nll_after=after.item(),
                q_prefix_kl=kl.item(),q_grad_norm=norm.item(),policy_loss=(after+config.ppo_kl_coef*kl).item(),
                transfer_nll_before=before.item(),transfer_nll_after=after.item(),
                transfer_loss_weighted=after.item(),kl=kl.item(),kl_penalty=(config.ppo_kl_coef*kl).item(),
                grad_norm=norm.item())
