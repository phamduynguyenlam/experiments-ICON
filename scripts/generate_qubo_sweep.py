"""Generate extra PUBOi QUBO256 instances for types 0, 2 and 3 from pinned generator."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
COMMIT = '12a2e78ca18f4250951e9c4ac7e287c6f81f67ee'
URL = f'https://gitlab.com/verel/pubo-importance-benchmark/-/blob/{COMMIT}/src/generator/puboi_generator.py'
sys.path.insert(0, str(ROOT))
from benchmarks.loaders import format_puboi_txt, puboi_matrix

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--generator-dir', type=Path, required=True)
    args = cli.parse_args()
    sys.path.insert(0, str(args.generator_dir.resolve()))
    import puboi_generator as generator
    import numpy as np
    import scipy
    sources = {name:hashlib.sha256((args.generator_dir/name).read_bytes()).hexdigest()
               for name in ('puboi_generator.py','walsh_expansion.py')}
    folder = ROOT/'problems/QUBO'
    with (folder/'catalog.csv').open(newline='') as f:
        reader=csv.DictReader(f); fields=reader.fieldnames; rows=list(reader)
    for kind in (0,2,3):
        template=json.loads((folder/f'puboi_evo_n_256_t_{kind}_i_1.json').read_text())['problem']
        matrices=[puboi_matrix(json.loads(path.read_text())['problem']) for path in folder.glob(f'puboi_evo_n_256_t_{kind}_i_*.json')]
        for instance in range(6,16):
            stem=folder/f'puboi_evo_n_256_t_{kind}_i_{instance}'
            if stem.with_suffix('.json').exists():
                continue
            seed=2027010200+kind*100+instance
            g=generator.PUBOi_generator(m=template['m'], importance={'size':template['size'][:], 'degree':template['degree'][:]},
                factor=template['factor'],portfolio=generator.PortfolioBuilder(256).make(),
                p_function=template['p_function'][:],typeWeight=template['typeWeight'],shift=template['shift'],seed=seed)
            expansion=g.make()
            problem={k:template[k] for k in ('type','n','size','degree','m','factor','p_function','typeWeight','shift','objective')}
            problem.update(seed=seed,bound=g.bound,generator=URL,instance=instance,
                generation={'upstream_commit':COMMIT,'source_sha256':sources,'numpy':np.__version__,'scipy':scipy.__version__,
                            'template':f'puboi_evo_n_256_t_{kind}_i_1.json'},
                terms=json.loads('['+expansion.export()+']'))
            matrix=puboi_matrix(problem)
            if any(np.array_equal(matrix,m) for m in matrices): raise ValueError('Duplicate instance')
            matrices.append(matrix)
            data=json.dumps({'problem':problem},indent=2)+'\n'
            rawhash=hashlib.sha256(data.encode()).hexdigest()
            txt=format_puboi_txt(problem,{'source_url':URL,'upstream_commit':COMMIT,'source_sha256':rawhash})
            stem.with_suffix('.json').write_text(data,encoding='utf-8',newline='\n')
            stem.with_suffix('.txt').write_text(txt,encoding='utf-8',newline='\n')
            row=dict(file=stem.with_suffix('.txt').name,n=256,type_t=kind,instance=instance,terms=len(problem['terms']),
                upstream_bound=g.bound,source_url=URL,upstream_commit=COMMIT,source_sha256=rawhash,
                txt_sha256=hashlib.sha256(txt.encode()).hexdigest())
            rows.append(row)
            with (folder/'catalog.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fields);writer.writeheader();writer.writerows(rows)
            print(stem.name,flush=True)
if __name__=='__main__': main()
