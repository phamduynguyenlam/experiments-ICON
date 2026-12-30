"""VSD loop; only evaluated final candidates enter the CPE history."""
from copy import deepcopy
import csv
import math
import random
from time import perf_counter
import numpy as np
import torch
from .policy_adapter import ICONSearchDistribution, MeanFieldSearchDistribution, UniformPrior
from vsd.acquisition import LogPIClassiferAcquisition, VariationalSearchAcquisition
from vsd.generation import generate_candidates_reinforce
from vsd.proposals import fit_ml
from vsd.surrogates import NNClassProbability, fit_cpe
from vsd.thresholds import BudgetAnnealedThreshold
from benchmarks import make_benchmark
from main import Config
from baseline.metrics import BaselineLog
from utils.logging_utils import EvaluationCounter


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    config=Config(problem=args.problem,n=args.n,epistasis=args.epistasis,
                  instance=str(args.instance),instance_path=args.instance_path,seed=args.seed,
                  colors=args.colors)
    benchmark=make_benchmark(config)
    counter=EvaluationCounter(benchmark,args.budget,cache=False)
    sizes=getattr(benchmark,'action_sizes',None) or (benchmark.alphabet_size,)*args.n
    search=(MeanFieldSearchDistribution(sizes) if args.policy=='mf' else
            ICONSearchDistribution(args.n,args.hidden,args.layers,sizes)).to(args.device)
    classifier=NNClassProbability(args.n,max(sizes),hlsize=64).to(args.device)
    logger=BaselineLog(args,'vsd',instance_id=benchmark.instance_id,
                       instance_source=config.instance_source,instance_metadata=benchmark.instance_metadata)
    rounds=max(1,math.ceil((args.budget-min(args.initial_samples,args.budget))/args.batch_size))
    threshold=BudgetAnnealedThreshold(args.percentile_start,args.percentile_end,rounds,args.min_positives)
    prior_options={'lr':args.lr,'weight_decay':args.prior_weight_decay}
    cpe_options={'lr':args.lr,'weight_decay':args.cpe_weight_decay}
    search_options={'lr':args.lr,'weight_decay':args.search_weight_decay}
    diagnostics=logger.out/'vsd.csv'
    try:
        with diagnostics.open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=('fe','threshold','percentile','prior_steps','cpe_steps',
                'search_steps','prior_seconds','classifier_seconds','search_seconds','duplicate_rate','additional_draws'))
            writer.writeheader()
            size=min(args.initial_samples,args.budget)
            X=torch.stack([torch.randint(int(card),(size,),device=args.device) for card in sizes],1)
            y=counter.evaluate(X).cpu()
            logger.record(y.tolist(), counter.state(), X.detach().cpu().tolist())
            prior_count=[0]
            prior_seconds=0.
            if args.prior_type=='uniform':
                prior=UniformPrior(sizes).to(args.device)
            else:
                prior_start=perf_counter()
                fit_ml(search,X,device=args.device,batch_size=args.prior_batch_size,
                       optimizer=torch.optim.AdamW,optimizer_options=prior_options,seed=args.seed,
                       stop_options={'maxiter':args.prior_steps,'n_window':args.prior_window,'early_stopping':args.prior_early_stopping},callback=lambda i,*_:prior_count.__setitem__(0,i+1))
                prior_seconds=perf_counter()-prior_start
                prior=deepcopy(search).eval().requires_grad_(False)
            while counter.remaining:
                tau=threshold(y)
                count=[0]
                start=perf_counter()
                fit_cpe(classifier,X,y,tau,device=args.device,batch_size=args.cpe_batch_size,
                        optimizer=torch.optim.AdamW,optimizer_options=cpe_options,seed=args.seed,
                        stop_options={'maxiter':args.cpe_steps,'n_window':args.cpe_window,'early_stopping':args.cpe_early_stopping},callback=lambda i,*_:count.__setitem__(0,i+1))
                cpe_seconds=perf_counter()-start
                acquisition=VariationalSearchAcquisition(LogPIClassiferAcquisition(classifier),prior,args.kl_weight)
                updates=[0]
                start=perf_counter()
                candidates,_=generate_candidates_reinforce(acquisition,search,
                    optimizer=torch.optim.Adam,optimizer_options=search_options,
                    stop_options={'maxiter':args.search_steps,'n_window':args.search_window,'early_stopping':args.search_early_stopping},gradient_samples=args.gradient_samples,
                    candidate_samples=min(args.batch_size,counter.remaining),
                    return_candidate_scores=False,
                    callback=lambda i,*_:updates.__setitem__(0,i+1))
                search_seconds=perf_counter()-start
                values=counter.evaluate(candidates).cpu()
                evaluation_state = counter.state()
                logger.record(values.tolist(), evaluation_state, candidates.detach().cpu().tolist())
                X=torch.cat((X,candidates.detach()))
                y=torch.cat((y,values))
                writer.writerow(dict(fe=counter.queries,threshold=tau,percentile=threshold.percentile,
                    prior_steps=prior_count[0],cpe_steps=count[0],search_steps=updates[0],
                    prior_seconds=prior_seconds,
                    classifier_seconds=cpe_seconds,search_seconds=search_seconds,
                    duplicate_rate=evaluation_state['duplicate_rate'],additional_draws=0))
                stream.flush()
            return logger.finish()
    finally:
        logger.close()
