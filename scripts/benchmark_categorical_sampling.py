"""Paired comparison against the previous shared-policy implementation."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import types
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from utils.continuous_policy import ContinuousARPolicy

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--baseline-ref',default='ade4d9326')
    parser.add_argument('--out',type=Path,default=Path('docs/categorical_optimization.json'))
    parser.add_argument('--repeats',type=int,default=5)
    args=parser.parse_args()
    torch.set_num_threads(1)
    module=types.ModuleType('utils._categorical_before');module.__package__='utils'
    source=subprocess.check_output(['git','show',args.baseline_ref+':utils/continuous_policy.py'],text=True)
    exec(compile(source,'<baseline-continuous-policy>','exec'),module.__dict__)
    before=module.ContinuousARPolicy
    dev='cuda:0' if torch.cuda.is_available() else 'cpu'
    def sync():
        if dev.startswith('cuda'):torch.cuda.synchronize()
    results=[]
    configs=[(n,(k,)*n,b) for n in (128,256) for k in (3,5) for b in (10,128)]
    configs += [(26,(2,)*21+(3,)*5,b) for b in (10,128)]
    configs += [(128,(8,)*128,128)]
    for n,sizes,batch in configs:
      for mix in (0.,.01):
        old=before(n,20,1,action_sizes=sizes,uniform_mix=mix).to(dev)
        new=ContinuousARPolicy(n,20,1,action_sizes=sizes,uniform_mix=mix).to(dev)
        new.load_state_dict(old.state_dict());u=torch.empty(batch,0,device=dev)
        row=dict(n=n,cardinalities=list(sizes),batch=batch,mix=mix,measurements={})
        opts=[torch.optim.Adam(p.parameters(),lr=.001) for p in (old,new)]
        def step(p,opt):
            opt.zero_grad(set_to_none=True);x=p.sample(u);logs=p.log_prob_trusted(x,u)
            # Shared REINFORCE workload, acquisition values detached.
            reward=x.float().mean(-1).detach()
            (-(reward*logs).mean()).backward();opt.step()
        for mode in ('eager','graph','search'):
          fs=[(lambda p=p:p.sample_eager(u)) if mode=='eager' else
              (lambda p=p:p.sample_fast(u)) if mode=='graph' else
              (lambda p=p,opt=opt:step(p,opt)) for p,opt in zip((old,new),opts)]
          for f in fs:f();f()
          sync();elapsed=[[],[]]
          for rep in range(args.repeats):
            for i in ((0,1) if rep%2==0 else (1,0)):
              sync();t=time.perf_counter();fs[i]();sync()
              elapsed[i].append((time.perf_counter()-t)*1000)
          a,b=map(statistics.median,elapsed)
          row['measurements'][mode]=dict(before_ms=a,after_ms=b,speedup=a/b)
        results.append(row)
        print(n,max(sizes),batch,mix,row['measurements'],flush=True)
        args.out.write_text(json.dumps(dict(baseline_ref=args.baseline_ref,torch=torch.__version__,
            cuda=torch.version.cuda,device=dev,hardware=torch.cuda.get_device_name() if dev.startswith('cuda') else 'CPU',
            note='Paired alternating measurements; concurrent research GPU runs may affect timings.',
            results=results),indent=2),encoding='utf8')

if __name__=='__main__':main()
