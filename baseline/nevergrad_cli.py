"""Nevergrad arguments using main.py's benchmark flag names."""
import argparse


def parser():
    cli = argparse.ArgumentParser(description='Nevergrad baselines',allow_abbrev=False)
    cli.add_argument('--algorithm',default='CMAL3',help='Nevergrad registry name')
    cli.add_argument('--problem',choices=('qubo','nk','nk3','nasbench101','leadingones','jump'),default='qubo')
    cli.add_argument('--n',type=int,default=128)
    cli.add_argument('--epistasis',type=int,default=5,help='QUBO type or NK K')
    cli.add_argument('--instance',type=int,default=None)
    cli.add_argument('--instances',type=int,default=1,help='Consecutive instances; budget applies to each')
    cli.add_argument('--budget',type=int,default=10000)
    cli.add_argument('--log-every',type=int,default=100,help='Record every N FE and at final FE')
    cli.add_argument('--seed',type=int,default=0)
    cli.add_argument('--instance-path',default=None,help='Exact file or catalog directory override, as in main.py')
    cli.add_argument('--out',default=None,help='Exact output directory override (one instance only)')
    return cli


def parse_args(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.instance is None:
        args.instance = 1 if args.problem=='qubo' else 0
    if min(args.n,args.instances,args.budget,args.log_every)<1:
        cli.error('n, instances, budget and log-every must be positive')
    if args.instance < (1 if args.problem=='qubo' else 0):
        cli.error('instance must be >=1 for QUBO or >=0 for other problems')
    if args.problem in ('nk','nk3') and not 0<=args.epistasis<args.n:
        cli.error('NK requires 0 <= epistasis < n')
    if args.problem=='qubo' and not 0<=args.epistasis<=5:
        cli.error('QUBO type must lie in [0,5]')
    if args.problem=='nasbench101' and (args.n!=26 or args.instance!=0 or args.instances!=1):
        cli.error('NAS-Bench-101 requires --n 26 --instance 0 --instances 1')
    if args.problem in ('leadingones','jump') and (args.instance!=0 or args.instances!=1 or args.instance_path):
        cli.error('LeadingOnes/Jump require analytic instance 0, instances 1 and no instance-path')
    if not 0<=args.seed<2**32:
        cli.error('seed must lie in [0,2**32)')
    return args
