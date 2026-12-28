"""Compare fresh draws from the reference and incremental AR samplers."""
import argparse
import json
from pathlib import Path
import platform
import statistics
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from utils.continuous_policy import ContinuousARPolicy


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--hidden',type=int,default=20)
    parser.add_argument('--layers',type=int,default=1)
    parser.add_argument('--repeats',type=int,default=9)
    parser.add_argument('--warmup',type=int,default=3)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--domain',choices=('binary','mixed','both'),default='both')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    device=torch.device(args.device)
    def sync():
        if device.type=='cuda':
            torch.cuda.synchronize(device)
    results=[]
    for domain in (('binary','mixed') if args.domain=='both' else (args.domain,)):
        for n in (128,256):
            torch.manual_seed(7)
            sizes=None if domain=='binary' else tuple(3 if j%5==0 else 2 for j in range(n))
            policy=ContinuousARPolicy(n,hidden=args.hidden,layers=args.layers,
                                      action_sizes=sizes,uniform_mix=.01).to(device)
            policy.eval()
            for batch in (10,50,128,512):
                U=torch.empty(batch,0,device=device)
                samplers=(policy.sample_reference,policy.sample_fast)
                for sampler in samplers:
                    for _ in range(args.warmup):
                        sampler(U)
                sync()
                elapsed=[[],[]]
                # Alternate measurement order to reduce clock/thermal ordering effects.
                for repeat in range(args.repeats):
                    for index in ((0,1) if repeat%2==0 else (1,0)):
                        sync(); start=time.perf_counter()
                        samplers[index](U)
                        sync(); elapsed[index].append((time.perf_counter()-start)*1000)
                old,new=map(statistics.median,elapsed)
                row=dict(domain=domain,n=n,batch=batch,reference_ms=old,fast_ms=new,
                         speedup=old/new,reference_samples_ms=elapsed[0],fast_samples_ms=elapsed[1])
                results.append(row)
                print(f'{domain} n={n} batch={batch}: {old:.3f} -> {new:.3f} ms ({old/new:.2f}x)',flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(dict(device=str(device),
        hardware=torch.cuda.get_device_name(device) if device.type=='cuda' else platform.processor(),
        torch=torch.__version__,hidden=args.hidden,layers=args.layers,threads=args.threads,
        repeats=args.repeats,warmup=args.warmup,uniform_mix=.01,
        cuda_synchronized=device.type=='cuda',results=results),indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
