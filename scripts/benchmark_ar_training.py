"""Synchronized AR/VSD component benchmark; research logs are never touched."""
import argparse
import json
from pathlib import Path
import sys
import time
import statistics

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from utils.continuous_policy import ContinuousARPolicy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--profile', action='store_true')
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(1)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    cuda = device.startswith('cuda')
    def sync():
        if cuda: torch.cuda.synchronize()
    def measure(fn):
        fn(); sync()
        wall, events = [], []
        for _ in range(args.repeats):
            if cuda:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
            t = time.perf_counter(); fn()
            if cuda: end.record()
            sync(); wall.append((time.perf_counter()-t)*1000)
            if cuda: events.append(start.elapsed_time(end))
        return dict(wall_ms=statistics.median(wall), cuda_ms=statistics.median(events) if events else None)
    configs = [(n, (k,)*n, b) for n in (128,256) for k in (2,3)
               for b in ((10,50,128,512) if k==2 else (10,128,512))]
    configs += [(128,(5,)*128,b) for b in (10,128)]
    configs += [(26,(2,)*21+(3,)*5,b) for b in (10,128)]
    if args.quick: configs = [configs[0]]
    results = []
    for n, sizes, batch in configs:
        torch.manual_seed(17)
        p = ContinuousARPolicy(n,20,1,action_sizes=sizes,uniform_mix=.01).to(device)
        u = torch.empty(batch,0,device=device)
        x = p.sample_reference(u)
        optimizer = torch.optim.Adam(p.parameters(),lr=.001)
        modes = [('reference',p.sample_reference),('main_fast',getattr(p,'sample_legacy',p.sample_fast))]
        if hasattr(p,'sample_eager'): modes += [('categorical_eager',p.sample_eager),('cuda_graph',p.sample_fast)]
        row = dict(n=n,sizes=list(sizes),batch=batch,sampling={})
        for label, sampler in modes:
            sync(); t=time.perf_counter(); sampler(u); sync()
            first=(time.perf_counter()-t)*1000
            row['sampling'][label] = dict(first_call_ms=first,**measure(lambda:sampler(u)))
        def forward(): return p.log_prob(x,u)
        def backward():
            optimizer.zero_grad(set_to_none=True); (-forward().mean()).backward()
        row['log_prob']=measure(forward)
        row['forward_backward']=measure(backward)
        loss=-forward().mean()
        def loss_backward():
            optimizer.zero_grad(set_to_none=True)
            loss.backward(retain_graph=True)
        row['loss_backward']=measure(loss_backward)
        row['optimizer']=measure(optimizer.step)
        # Actual VSD acquisition and CPE components, with fresh draws on every step.
        from baseline.vsd.policy_adapter import UniformPrior
        from vsd.surrogates import NNClassProbability,fit_cpe
        from vsd.acquisition import LogPIClassiferAcquisition,VariationalSearchAcquisition
        classifier=NNClassProbability(n,max(sizes),hlsize=64).to(device)
        acquisition=VariationalSearchAcquisition(LogPIClassiferAcquisition(classifier),UniformPrior(sizes).to(device),.1)
        logs=forward().detach()
        def acq():
            with torch.no_grad(): return acquisition(x,logs)
        row['acquisition']=measure(acq)
        def search_step():
            optimizer.zero_grad(set_to_none=True)
            samples=p.sample(u)
            logq=p.log_prob_trusted(samples,u) if hasattr(p,'log_prob_trusted') else p.log_prob(samples,u)
            with torch.no_grad(): reward=acquisition(samples,logq)
            (-(reward*logq).mean()).backward();optimizer.step()
        if cuda: torch.cuda.reset_peak_memory_stats()
        row['search_step']=measure(search_step)
        if hasattr(p,'sample_eager'):
            original=p.sample
            p.sample=p.sample_legacy
            row['search_step_masked_gemm_legacy_sampling']=measure(search_step)
            p.sample=p.sample_eager
            row['search_step_eager']=measure(search_step)
            p.sample=original
        row['peak_gpu_bytes']=torch.cuda.max_memory_allocated() if cuda else None
        y=x.float().sum(-1).cpu()
        row['cpe_10_steps']=measure(lambda:fit_cpe(classifier,x,y,float(y.median()),device=device,
            batch_size=min(32,batch),seed=0,stop_options={'maxiter':10,'early_stopping':False}))
        if args.profile and not results:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]+([torch.profiler.ProfilerActivity.CUDA] if cuda else [])) as prof:
                search_step()
            args.out.parent.mkdir(parents=True,exist_ok=True)
            prof.export_chrome_trace(str(args.out.with_suffix('.trace.json')))
            row['profiler']=prof.key_averages().table(sort_by='self_cuda_time_total' if cuda else 'self_cpu_time_total',row_limit=20)
        # Compare fused optimizers without changing production optimizer semantics.
        if cuda:
            row['optimizer_variants']={}
            for cls in (torch.optim.Adam,torch.optim.AdamW):
                for fused in (False,True):
                    opt=cls(p.parameters(),lr=.001,fused=fused)
                    row['optimizer_variants'][cls.__name__+str(fused)]=measure(opt.step)
        results.append(row)
        print(n,max(sizes),batch,'search_ms',round(row['search_step']['wall_ms'],3),flush=True)
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(dict(device=device,hardware=torch.cuda.get_device_name() if cuda else 'CPU',
            torch=torch.__version__,cuda=torch.version.cuda,repeats=args.repeats,results=results),indent=2),encoding='utf8')

if __name__=='__main__': main()
