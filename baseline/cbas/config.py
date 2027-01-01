import argparse
import math


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='CbAS with per-variable AR MLPs')
    parser.add_argument('--problem', choices=('qubo', 'nk', 'nk3', 'labs', 'graph-coloring', 'nasbench101'), default='qubo')
    defaults = {'n':128, 'epistasis':5, 'budget':10000, 'batch-size':10,
                'initial-samples':100, 'hidden':20, 'layers':1, 'oracle-hidden':64,
                'oracle-members':5, 'oracle-steps':50, 'oracle-batch-size':32,
                'candidate-samples':128, 'search-steps':50, 'prior-steps':20000,
                'prior-batch-size':64, 'colors':4, 'seed':0, 'log-every':10}
    for name, default in defaults.items():
        parser.add_argument('--'+name, type=int, default=default)
    parser.add_argument('--instance', type=int)
    for name, default in {'lr':.001, 'quantile':.9, 'grad-clip':10., 'prior-weight-decay':1e-4}.items():
        parser.add_argument('--'+name, type=float, default=default)
    parser.add_argument('--prior', choices=('uniform', 'learned'), default='uniform')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--instance-path')
    parser.add_argument('--out')
    args = parser.parse_args(argv)
    if args.instance is None:
        args.instance = 0 if args.problem in ('labs', 'graph-coloring', 'nasbench101') else 1
    positive = [getattr(args, name.replace('-', '_')) for name in defaults if name not in ('seed', 'epistasis')]
    if min(positive)<1 or not 0<=args.seed<2**32:
        parser.error('Sample counts, dimensions and steps must be positive; seed must be in [0, 2**32)')
    if not all(math.isfinite(v) for v in (args.lr, args.quantile, args.grad_clip, args.prior_weight_decay)):
        parser.error('Floating-point options must be finite')
    if not 0<args.quantile<=1 or args.lr<=0 or args.grad_clip<=0 or args.prior_weight_decay<0:
        parser.error('Require 0<Q<=1, lr>0, grad-clip>0 and prior-weight-decay>=0')
    if args.oracle_members not in (1, 5):
        parser.error('oracle-members must be 1 or 5')
    if args.instance<0 or args.problem=='qubo' and args.instance<1:
        parser.error('Invalid instance ID')
    if args.problem=='qubo' and not 0<=args.epistasis<=5:
        parser.error('QUBO type must be in [0,5]')
    if args.problem in ('nk', 'nk3') and not 0<=args.epistasis<args.n:
        parser.error('NK requires 0<=K<n')
    if args.problem=='nasbench101' and (args.n!=26 or args.instance!=0):
        parser.error('NAS-Bench-101 requires n=26 and instance=0')
    if args.problem=='labs' and (args.n<2 or args.instance!=0 or args.instance_path):
        parser.error('LABS requires n>=2, instance=0 and no instance-path')
    if args.problem=='graph-coloring' and (args.instance!=0 or not 2<=args.colors<=256):
        parser.error('Graph coloring requires instance=0 and 2<=colors<=256')
    if args.problem!='graph-coloring' and args.colors!=4:
        parser.error('colors applies only to graph-coloring')
    args.algorithm = 'CbAS'
    args.policy = 'ar'
    args.policy_architecture = 'per-variable-autoregressive-mlp'
    args.dedup_evaluations = 'off'
    args.uniform_mix = 0.
    args.order = 'natural'
    args.optimizer_loss = 'importance-weighted-nll'
    args.fitness_normalization = 'frozen-warmup-mean-std'
    args.search_optimizer = 'Adam-reset-each-round'
    args.oracle_optimizer = 'Adam-persistent'
    args.prior_optimizer = 'AdamW'
    args.prior_early_stopping = False
    args.baseline_description = 'CbAS adapted to online black-box combinatorial optimization'
    return args


def matched_cbas(config):
    """One explicit comparison setting, excluding surrogate/prior ablations."""
    expected = dict(baseline_family='cbas', algorithm='CbAS', policy='ar', prior='uniform',
                    budget=10000, batch_size=10, initial_samples=100, hidden=20, layers=1,
                    oracle_hidden=64, oracle_members=5, oracle_steps=50, oracle_batch_size=32,
                    candidate_samples=128, search_steps=50, quantile=.9, lr=.001,
                    grad_clip=10., dedup_evaluations='off', uniform_mix=0., order='natural',
                    fitness_normalization='frozen-warmup-mean-std',
                    optimizer_loss='importance-weighted-nll')
    return all(config.get(key)==value for key, value in expected.items())
