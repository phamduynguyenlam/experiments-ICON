"""Fit surrogate and CbAS target, then evaluate draws from the updated policy."""
from copy import deepcopy
import csv
import random
from time import perf_counter
import numpy as np
import torch
from benchmarks import make_benchmark
from main import Config
from baseline.metrics import BaselineLog
from utils.logging_utils import EvaluationCounter
from .policy_adapter import ARSearchDistribution, UniformPrior
from .surrogate import GaussianEnsemble
from .optimization import fit_prior, fit_search, target_weights


def synchronized_time(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)
    return perf_counter()


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    config = Config(problem=args.problem, n=args.n, epistasis=args.epistasis,
                    instance=str(args.instance), instance_path=args.instance_path,
                    seed=args.seed, colors=args.colors)
    benchmark = make_benchmark(config)
    counter = EvaluationCounter(benchmark, args.budget, cache=False)
    sizes = tuple(getattr(benchmark, 'action_sizes', None) or (benchmark.alphabet_size,)*args.n)
    search = ARSearchDistribution(sizes, args.hidden, args.layers, uniform=args.prior=='uniform').to(args.device)
    surrogate = GaussianEnsemble(sizes, args.oracle_hidden, args.oracle_members, args.lr).to(args.device)
    logger = BaselineLog(args, 'cbas', instance_id=benchmark.instance_id,
                         instance_source=config.instance_source, instance_metadata=benchmark.instance_metadata)
    fields = ('fe', 'threshold', 'threshold_normalized', 'ess', 'max_weight',
              'predicted_fitness_mean', 'probability_improvement_mean', 'oracle_loss',
              'search_loss', 'prior_steps', 'oracle_steps_per_member', 'oracle_steps_total',
              'search_steps', 'candidate_draws', 'prior_seconds', 'oracle_seconds',
              'sampling_seconds', 'weighting_seconds', 'search_seconds', 'evaluation_seconds')
    try:
        with (logger.out/'cbas.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            count = min(args.initial_samples, counter.remaining)
            X = torch.stack([torch.randint(int(size), (count,), device=args.device) for size in sizes], 1)
            fitness = counter.evaluate(X).to(args.device)
            logger.record(fitness.tolist(), counter.state(), X.cpu().tolist())
            surrogate.set_normalization(fitness)
            logger.config.update(fitness_center=surrogate.center.item(), fitness_scale=surrogate.scale.item())
            logger._write_json('config', logger.config)
            start = synchronized_time(args.device)
            if args.prior == 'learned' and counter.remaining:
                fit_prior(search, X, args)
            prior = (UniformPrior(sizes).to(args.device) if args.prior=='uniform'
                     else deepcopy(search).eval().requires_grad_(False))
            prior_seconds = synchronized_time(args.device)-start
            tau = -float('inf')
            while counter.remaining:
                start = synchronized_time(args.device)
                oracle_loss = surrogate.fit(X, fitness, args.oracle_steps, args.oracle_batch_size)
                oracle_seconds = synchronized_time(args.device)-start
                start = synchronized_time(args.device)
                panel = search.sample(torch.Size([args.candidate_samples]))
                sampling_seconds = synchronized_time(args.device)-start
                start = synchronized_time(args.device)
                with torch.no_grad():
                    mean, variance = surrogate.predict(panel)
                    weights, tau, pi = target_weights(prior.log_prob(panel), search.log_prob(panel),
                                                    mean, variance, tau, args.quantile)
                weighting_seconds = synchronized_time(args.device)-start
                start = synchronized_time(args.device)
                search_loss = fit_search(search, panel, weights, steps=args.search_steps,
                                         lr=args.lr, grad_clip=args.grad_clip)
                search_seconds = synchronized_time(args.device)-start
                start = synchronized_time(args.device)
                candidates = search.sample(torch.Size([min(args.batch_size, counter.remaining)]))
                sampling_seconds += synchronized_time(args.device)-start
                start = synchronized_time(args.device)
                values = counter.evaluate(candidates).to(args.device)
                evaluation_seconds = synchronized_time(args.device)-start
                logger.record(values.tolist(), counter.state(), candidates.cpu().tolist())
                X = torch.cat((X, candidates.detach()))
                fitness = torch.cat((fitness, values.detach()))
                writer.writerow(dict(fe=counter.queries, threshold=tau*surrogate.scale.item()+surrogate.center.item(),
                    threshold_normalized=tau, ess=weights.square().sum().reciprocal().item(),
                    max_weight=weights.max().item(), predicted_fitness_mean=(mean.mean()*surrogate.scale+surrogate.center).item(),
                    probability_improvement_mean=pi.mean().item(), oracle_loss=oracle_loss, search_loss=search_loss,
                    prior_steps=args.prior_steps if args.prior=='learned' else 0,
                    oracle_steps_per_member=args.oracle_steps, oracle_steps_total=args.oracle_steps*args.oracle_members,
                    search_steps=args.search_steps, candidate_draws=len(panel), prior_seconds=prior_seconds,
                    oracle_seconds=oracle_seconds, sampling_seconds=sampling_seconds,
                    weighting_seconds=weighting_seconds, search_seconds=search_seconds, evaluation_seconds=evaluation_seconds))
                stream.flush()
            return logger.finish()
    finally:
        logger.close()
