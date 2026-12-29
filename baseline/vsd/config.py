import argparse


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='VSD ICLR with ICON policy and benchmarks')
    parser.add_argument('--problem',choices=('qubo','nk','nk3','nasbench101','labs','graph-coloring'),default='qubo')
    parser.add_argument('--colors',type=int,default=4,help='Number of colors for graph-coloring')
    for name,default in [('n',128),('epistasis',5),('instance',1),('budget',10000),
                         ('batch-size',10),('hidden',20),('layers',1),('initial-samples',100),
                         ('prior-steps',20000),('cpe-steps',10000),('search-steps',20000),
                         ('prior-window',200),('cpe-window',2000),('search-window',3000),
                         ('prior-batch-size',64),('cpe-batch-size',32),
                         ('gradient-samples',512),('min-positives',1),('seed',0),('log-every',10)]:
        parser.add_argument('--'+name,type=int,default=default)
    for name,default in [('lr',.001),('kl-weight',1.),('percentile-start',.5),('percentile-end',.95),
                         ('prior-weight-decay',1e-4),('cpe-weight-decay',1e-6),('search-weight-decay',0.)]:
        parser.add_argument('--'+name,type=float,default=default)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--early-stopping',action=argparse.BooleanOptionalAction,default=None,
                        help=argparse.SUPPRESS)
    for stage in ('prior','cpe','search'):
        parser.add_argument(f'--{stage}-early-stopping',action=argparse.BooleanOptionalAction,default=None,
                            help=f'Enable convergence stopping for {stage} (default: enabled)')
    parser.add_argument('--policy',choices=('ar','mf'),default='ar',
                        help='Autoregressive ICON policy or upstream mean-field categorical policy')
    parser.add_argument('--prior',dest='prior_type',choices=('learned','uniform'),default='learned',
                        help='KL reference: learned fits initial data; uniform skips prior fitting')
    parser.add_argument('--instance-path')
    parser.add_argument('--out')
    args=parser.parse_args(argv)
    legacy=args.early_stopping
    del args.early_stopping
    for stage in ('prior','cpe','search'):
        name=f'{stage}_early_stopping'
        if getattr(args,name) is None:
            setattr(args,name,True if legacy is None else legacy)
    if min(args.budget,args.batch_size,args.initial_samples,args.prior_steps,args.cpe_steps,
           args.search_steps,args.prior_window,args.cpe_window,args.search_window,
           args.prior_batch_size,args.cpe_batch_size,
           args.gradient_samples,args.log_every,args.min_positives)<1:
        parser.error('Budgets, sample counts and step limits must be positive')
    if not 0<args.percentile_start<=args.percentile_end<1 or args.kl_weight<0 or args.lr<=0:
        parser.error('Require 0<p0<=pT<1, KL weight>=0 and lr>0')
    if args.min_positives>=min(args.initial_samples,args.budget):
        parser.error('min-positives must be smaller than initial sample count')
    if args.problem=='labs' and (args.n<2 or args.instance!=0 or args.instance_path):
        parser.error('LABS requires n >= 2, instance 0 and no instance-path')
    if args.problem=='graph-coloring' and (args.n<1 or args.instance!=0 or not 2<=args.colors<=256):
        parser.error('Graph coloring requires n >= 1, instance 0 and 2 <= colors <= 256')
    if args.problem!='graph-coloring' and args.colors!=4:
        parser.error('--colors only applies to graph-coloring')
    import math
    if any(not math.isfinite(v) or v<0 for v in
           (args.prior_weight_decay,args.cpe_weight_decay,args.search_weight_decay)):
        parser.error('Weight decay must be finite and nonnegative')
    args.algorithm='VSD-MF' if args.policy=='mf' else 'VSD'
    args.policy_architecture='mean-field-categorical' if args.policy=='mf' else 'per-variable-autoregressive-mlp'
    args.dedup_evaluations='off'
    args.upstream_commit='e88b9398b034193b2d24dd0526db8146fb75a2bf'
    args.prior='uniform' if args.prior_type=='uniform' else 'learned-frozen-initial-data'
    args.search_initialization=('network-initialization' if args.prior_type=='uniform'
                                else 'fit-ml-initial-evaluated-data')
    args.baseline_description='VSD adapted to black-box combinatorial optimization'
    args.prior_optimizer=args.cpe_optimizer='AdamW'
    args.search_optimizer='Adam'
    args.optimizer_loss='upstream-reinforce-log-PI-minus-KL-to-frozen-prior'
    return args
