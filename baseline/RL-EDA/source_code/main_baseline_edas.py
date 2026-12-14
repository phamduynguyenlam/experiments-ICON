"""PBIL/MIMIC/BOA with shared catalog and maximizing ICON logs."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from baseline.nevergrad_cli import parse_args


if __name__=='__main__':
    argv = sys.argv[1:]
    # Preserve the published upstream command syntax as well.
    if argv and not argv[0].startswith('-') and len(argv)>=4:
        algorithm,problem,n,k,*options = argv
        aliases = {'--nb_instances':'--instances','--step_record':'--log-every'}
        argv = ['--algorithm',algorithm,'--problem',
                'nasbench101' if problem.lower()=='nasbench' else problem.lower(),
                '--n',n,'--epistasis',k,*[aliases.get(x,x) for x in options]]
    args = parse_args(argv)
    if args.algorithm not in ('PBIL','MIMIC','BOA'):
        raise SystemExit('EDA algorithm must be PBIL, MIMIC or BOA')
    from baseline.runner import run
    run(args,family='eda')
