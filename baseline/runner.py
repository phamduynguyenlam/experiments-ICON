"""Shared catalog, maximizing evaluation, and logs for non-neural baselines."""
from pathlib import Path
import random
import sys

import numpy as np
import torch

from benchmarks import make_benchmark
from main import Config
from utils.logging_utils import EvaluationCounter
from .metrics import BaselineLog


def make_eda(name, categories):
    source = Path(__file__).resolve().parent/'RL-EDA'/'source_code'
    if str(source) not in sys.path:
        sys.path.append(str(source))
    from eda import PBIL, MIMIC, BOA
    from eda.optimizer.replacement import RestrictedTournament, Truncation
    from eda.optimizer.selection import Top
    if name=='PBIL':
        if max(categories)>2:
            raise ValueError('Upstream PBIL supports binary actions only; use MIMIC/BOA or Nevergrad for categorical actions')
        return PBIL(categories=categories,lr=.1,lam=32,negative_lr=.075,mut_prob=.02,mut_shift=.05)
    if name=='MIMIC':
        return MIMIC(categories=categories,lam=100,
                     replacement=RestrictedTournament(len(categories),replace_rate=.5,window_size=2))
    if name=='BOA':
        return BOA(categories=categories,lam=100,selection=Top(selection_rate=.5),
                   replacement=Truncation(replace_rate=.5),criterion='bic')
    raise ValueError('EDA algorithm must be PBIL, MIMIC or BOA')


def run(args, family='nevergrad'):
    if args.out and args.instances!=1:
        raise ValueError('--out is an exact directory override and requires --instances 1')
    if family=='nevergrad':
        import nevergrad as ng
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    results = []
    for instance in range(args.instance,args.instance+args.instances):
        settings = type(args)(**{**vars(args),'instance':instance})
        config = Config(algorithm='icon',problem=args.problem,n=args.n,epistasis=args.epistasis,
                        instance=str(instance),instance_path=args.instance_path,seed=args.seed,
                        colors=getattr(args,'colors',4))
        benchmark = make_benchmark(config)
        counter = EvaluationCounter(benchmark, args.budget, cache=False)
        sizes = tuple(getattr(benchmark,'action_sizes',None) or (benchmark.alphabet_size,)*args.n)
        if family=='nevergrad':
            if args.problem=='nasbench101':
                param = ng.p.Dict(array1=ng.p.Choice(range(2),repetitions=21),
                                  array2=ng.p.Choice(range(3),repetitions=5))
            else:
                param = ng.p.TransitionChoice(range(benchmark.alphabet_size),repetitions=args.n,ordered=False)
            optimizer = ng.optimizers.registry[args.algorithm](parametrization=param,budget=args.budget)
        else:
            optimizer = make_eda(args.algorithm,np.array(sizes))
        logger = BaselineLog(settings,family,instance_id=benchmark.instance_id,
                             instance_source=config.instance_source,instance_metadata=benchmark.instance_metadata)
        try:
            while logger.fe<args.budget:
                if family=='nevergrad':
                    candidate = optimizer.ask()
                    value = candidate.value
                    encoded = (np.concatenate((value['array1'],value['array2']))
                               if args.problem=='nasbench101' else np.asarray(value))
                    fitness = float(counter.evaluate(torch.as_tensor(encoded).long().unsqueeze(0)).item())
                    optimizer.tell(candidate,-fitness)
                    logger.record([fitness], counter.state(), [encoded.tolist()])
                else:
                    count = min(optimizer.lam,args.budget-logger.fe)
                    population,rewards,solutions = [],[],[]
                    for _ in range(count):
                        individual = optimizer.sampling()
                        encoded = individual.argmax(axis=1)
                        fitness = float(counter.evaluate(torch.as_tensor(encoded).long().unsqueeze(0)).item())
                        population.append(individual)
                        rewards.append(fitness)
                        solutions.append(encoded.tolist())
                    # Preserve upstream full-generation updates; final partial population only consumes FE.
                    if count==optimizer.lam:
                        optimizer.update(np.asarray(population),-np.asarray(rewards))
                    logger.record(rewards, counter.state(), solutions)
            results.append(logger.finish())
        finally:
            logger.close()
    return results
