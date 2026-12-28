"""Short VSD end-to-end comparison, preserving search/CPE steps and oracle FE."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from baseline.vsd.adapter import run
from baseline.vsd.config import parse_args
from baseline.vsd.policy_adapter import ICONSearchDistribution
from vsd.proposals import SearchDistribution
from utils.continuous_policy import ContinuousARPolicy

def old_logs(self,x,u):
    b=self.backbone
    logits=self._logits(x,b.prefix_visibility.expand(len(x),-1,-1),b.variable_indices.expand(len(x),-1))
    return logits.log_softmax(-1).gather(-1,x.long()[:,:,None]).squeeze(-1).sum(-1,dtype=torch.float64)

def main():
    rows=[]
    for mode in ('policy-before','optimized'):
        with tempfile.TemporaryDirectory(prefix='icon-vsd-validation-') as directory:
            args=parse_args(['--problem','qubo','--n','128','--instance','1','--seed','0',
                '--budget','200','--batch-size','10','--initial-samples','100','--prior','uniform',
                '--kl-weight','.1','--cpe-steps','50','--search-steps','50','--gradient-samples','128',
                '--cpe-batch-size','128','--no-cpe-early-stopping','--no-search-early-stopping',
                '--device','cuda:0','--out',str(Path(directory)/'run')])
            with contextlib.ExitStack() as stack:
                if mode=='policy-before':
                    stack.enter_context(patch.object(ContinuousARPolicy,'sample',ContinuousARPolicy.sample_legacy))
                    stack.enter_context(patch.object(ContinuousARPolicy,'log_prob',old_logs))
                    stack.enter_context(patch.object(ICONSearchDistribution,'forward',SearchDistribution.forward))
                torch.cuda.synchronize();t=time.perf_counter()
                with contextlib.redirect_stdout(io.StringIO()):result=run(args)
                torch.cuda.synchronize();seconds=time.perf_counter()-t
            row=dict(mode=mode,seconds=seconds,fe=result['fe'],best=result['best'],search_rounds=10,
                     search_steps_per_round=50,cpe_steps_per_round=50,gradient_samples=128)
            rows.append(row);print(row,flush=True)
    path=Path('docs/vsd_optimization_end_to_end.json')
    path.write_text(json.dumps(rows,indent=2),encoding='utf8')

if __name__=='__main__':main()
