"""Round lifecycle for q, an independent auxiliary p, and the pairwise classifier."""
from collections import Counter
from copy import deepcopy

import torch

from conditional_transfer.classifier import solution_keys
from conditional_transfer.strategy import ConditionalOLCO
from conditional_transfer.trainer import train_replay
from .proposal import empty_context, collision_holdout
from .teacher import candidate_utility, sample_policy, teacher_panel
from .trainer import train_auxiliary, train_primary


class AuxiliaryConditionalOLCO(ConditionalOLCO):
    supports_teacher_audit=False

    def __init__(self,config,alphabet_size,device):
        super().__init__(config,alphabet_size,device)
        self.aux_policy=deepcopy(self.policy)
        self.aux_optimizer=torch.optim.Adam(self.aux_policy.parameters(),lr=config.aux_lr)
        self.aux_initialized=False
        self.aux_dual=float(config.aux_dual_init)
        self.aux_attempted=self.aux_accepted=self.aux_rejected=0
        self.classifier_updates=0

    @torch.no_grad()
    def _sample_with_stream(self,policy,count,stream):
        return sample_policy(policy,count,self.rng(stream,self.device))

    def updateDistribution(self,X,rewards):
        if self._rollout is None or X is not self._rollout[0]:
            raise ValueError('Update requires the freshly evaluated q population')
        _,latent,old=self._rollout
        config=self.config
        self.optimizer=torch.optim.Adam(self.policy.parameters(),lr=config.lr)
        metrics=self.classifier.fit(None,self.rng(30),self.rng(34))
        self.classifier_updates+=metrics.get('transfer_classifier_steps',0)
        ready=metrics['transfer_classifier_ready']
        metrics['transfer_classifier_tau']=self.classifier.margin
        q_count=0
        if not ready:
            q_count,actor=train_replay(self.policy,self.optimizer,X,rewards,latent,old,config,
                                       transfer=None,warmup=True)
            status='warmup' if not self.aux_initialized else 'classifier-fallback'
            metrics.update(actor,aux_status=status,teacher_status=status,
                           teacher_fallback='fresh-ppo',sequential_ppo_updates=q_count,
                           sequential_nll_updates=0,q_prefix_kl=actor.get('kl'),
                           q_grad_norm=actor.get('grad_norm'),aux_steps_attempted=0,
                           aux_steps_accepted=0,aux_steps_rejected=0,aux_refreshes=0,
                           aux_dual_before=self.aux_dual,aux_dual_after=self.aux_dual,
                           aux_dual_at_cap=self.aux_dual>=config.aux_dual_max)
        else:
            if not self.aux_initialized:
                self.aux_policy.load_state_dict(self._behavior.state_dict())
                self.aux_initialized=True
            # Evaluated X and these independent q_r anchors are distinct draws.
            anchors=self._sample_with_stream(self._behavior,config.aux_anchors,80)
            p_round=deepcopy(self.aux_policy).eval().requires_grad_(False)
            pilot=self._sample_with_stream(p_round,config.aux_samples,81)
            pilot_u=candidate_utility(self.classifier,pilot,anchors)
            kappa=torch.quantile(pilot_u,config.aux_quality_quantile).item()
            reference=self._sample_with_stream(p_round,config.aux_kl_samples,82)
            with torch.no_grad():
                reference_logs=p_round.action_logits(reference,empty_context(len(reference),p_round,
                    reference.device)).log_softmax(-1).detach()
            self.aux_optimizer=torch.optim.Adam(self.aux_policy.parameters(),lr=config.aux_lr)
            dual_before=self.aux_dual
            # Stateful substream 83 stays independent of all other round purposes.
            proposal_rng=self.rng(83,self.device)
            p_metrics=train_auxiliary(self.aux_policy,self.aux_optimizer,self.classifier,anchors,
                reference,reference_logs,kappa,dual_before,config,proposal_rng)
            self.aux_attempted+=p_metrics['aux_steps_attempted']
            self.aux_accepted+=p_metrics['aux_steps_accepted']
            self.aux_rejected+=p_metrics['aux_steps_rejected']
            old_history=set(self.classifier.known_fitness)
            panel,weights,teacher_metrics=teacher_panel(self.classifier,self.aux_policy,anchors,
                config.teacher_candidates,config.teacher_score_power,self.rng(84,self.device),old_history)
            q_metrics=train_primary(self.policy,self.optimizer,X,old,panel,weights,config)
            q_count=config.sequential_nll_epochs
            with torch.no_grad():
                validation=self._sample_with_stream(self.aux_policy,config.aux_validation_samples,85)
                utility=candidate_utility(self.classifier,validation,anchors).mean().item()
                holdout=self._sample_with_stream(self.aux_policy,config.aux_validation_samples,86)
                log_collision,h2=collision_holdout(self.aux_policy,holdout,config.likelihood_chunk_size)
            keys=solution_keys(validation)
            counts=Counter(keys)
            pairs=len(keys)*(len(keys)-1)//2
            duplicate_pairs=sum(count*(count-1)//2 for count in counts.values())/pairs if pairs else 0.
            self.aux_dual=min(config.aux_dual_max,max(0.,dual_before+config.aux_dual_lr*(kappa-utility)))
            metrics.update(p_metrics)
            metrics.update(teacher_metrics)
            metrics.update(q_metrics)
            metrics.update(aux_status='main',teacher_status='active',aux_kappa=kappa,
                teacher_fallback=None,
                aux_dual_before=dual_before,aux_dual_after=self.aux_dual,
                aux_dual_at_cap=self.aux_dual>=config.aux_dual_max,
                aux_utility_pilot_min=pilot_u.min().item(),aux_utility_pilot_mean=pilot_u.mean().item(),
                aux_utility_pilot_max=pilot_u.max().item(),aux_utility_validation_mean=utility,
                aux_quality_violation=kappa-utility,aux_log_collision_holdout=log_collision.item(),
                aux_h2_holdout=h2.item(),aux_log_effective_support=h2.item(),
                aux_validation_archive_hit_rate=sum(key in old_history for key in keys)/len(keys),
                aux_validation_duplicate_pair_rate=duplicate_pairs,
                sequential_ppo_updates=0,sequential_nll_updates=q_count)
        # No anchor, proposal, teacher or validation solution enters supervised history.
        self.classifier.observe(X,rewards)
        self._observe_evaluated(X,rewards)
        self.generator_updates+=q_count
        self.population+=1
        self._rollout=self._behavior=None
        metrics.update(aux_initialized=self.aux_initialized,
            aux_steps_attempted_total=self.aux_attempted,aux_steps_accepted_total=self.aux_accepted,
            aux_steps_rejected_total=self.aux_rejected,
            q_updates=q_count,aux_updates=metrics.get('aux_steps_accepted',0),
            classifier_updates=metrics.get('transfer_classifier_steps',0),
            total_actor_updates=q_count+metrics.get('aux_steps_accepted',0),
            q_updates_total=self.generator_updates,aux_updates_total=self.aux_accepted,
            classifier_updates_total=self.classifier_updates,
            total_actor_updates_total=self.generator_updates+self.aux_accepted,
            additional_oracle_calls=0,generator_updates=self.generator_updates,
            population_unique_fraction=len(X.unique(dim=0))/len(X))
        return metrics

    def checkpoint_state(self):
        return {**super().checkpoint_state(),
            'aux_policy':self.aux_policy.state_dict(),
            'aux_optimizer':self.aux_optimizer.state_dict(),
            'aux_dual':self.aux_dual,'aux_initialized':self.aux_initialized,
            'aux_attempted':self.aux_attempted,'aux_accepted':self.aux_accepted,
            'aux_rejected':self.aux_rejected,'classifier_updates_total':self.classifier_updates}

    def load_round_state(self,payload):
        for key in ('aux_policy','aux_optimizer','aux_dual','aux_initialized',
                    'aux_attempted','aux_accepted','aux_rejected','classifier_updates_total'):
            if key not in payload:
                raise ValueError(f'Auxiliary checkpoint is missing {key}')
        super().load_round_state(payload)
        self.aux_policy.load_state_dict(payload['aux_policy'])
        self.aux_optimizer.load_state_dict(deepcopy(payload['aux_optimizer']))
        self.aux_dual=float(payload['aux_dual'])
        self.aux_initialized=bool(payload['aux_initialized'])
        self.aux_attempted=int(payload['aux_attempted'])
        self.aux_accepted=int(payload['aux_accepted'])
        self.aux_rejected=int(payload['aux_rejected'])
        self.classifier_updates=int(payload['classifier_updates_total'])
