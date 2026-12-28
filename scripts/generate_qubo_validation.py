"""Generate held-out QUBO128 type-5 instance 0 with the PUBOi generator.

Pass --generator-dir pointing to src/generator in the pinned PUBOi checkout.
"""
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generator-dir', type=Path, required=True)
    args = parser.parse_args()
    sources = {name: hashlib.sha256((args.generator_dir/name).read_bytes()).hexdigest()
               for name in ('puboi_generator.py','walsh_expansion.py')}
    sys.path.insert(0,str(args.generator_dir.resolve()))
    import puboi_generator as generator
    import numpy as np
    import scipy
    folder = ROOT/'problems/QUBO'
    template = json.loads((folder/'puboi_evo_n_128_t_5_i_1.json').read_text())['problem']
    seed = 20261228
    g = generator.PUBOi_generator(
        m=template['m'], importance={'size':template['size'][:], 'degree':template['degree'][:]},
        factor=template['factor'], portfolio=generator.PortfolioBuilder(128).make(),
        p_function=template['p_function'][:],typeWeight=template['typeWeight'],
        shift=template['shift'],seed=seed)
    expansion = g.make()
    problem = {k:template[k] for k in ('type','n','size','degree','m','factor','p_function','typeWeight','shift','objective')}
    problem.update(seed=seed,bound=g.bound,generator=URL,split='validation',instance=0,
                   generation={'upstream_commit':COMMIT,'source_sha256':sources,
                               'numpy':np.__version__,'scipy':scipy.__version__},
                   terms=json.loads('['+expansion.export()+']'))
    matrix = puboi_matrix(problem)
    for path in folder.glob('puboi_evo_n_128_t_5_i_[1-5].json'):
        assert not np.array_equal(matrix,puboi_matrix(json.loads(path.read_text())['problem']))
    stem = folder/'puboi_evo_n_128_t_5_i_0'
    data = json.dumps({'problem':problem},indent=2)+'\n'
    txt = format_puboi_txt(problem)
    for path,content in ((stem.with_suffix('.json'),data),(stem.with_suffix('.txt'),txt)):
        if path.exists() and path.read_text(encoding='utf-8')!=content:
            raise FileExistsError(f'Refusing to replace validation instance: {path}')
        path.write_text(content,encoding='utf-8',newline='\n')
    catalog = folder/'catalog.csv'
    with catalog.open(newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f); fields=reader.fieldnames; rows=list(reader)
    filename=stem.with_suffix('.txt').name
    if not any(row['file']==filename for row in rows):
        row=dict(file=filename,n=128,type_t=5,instance=0,terms=len(problem['terms']),
                 upstream_bound=g.bound,source_url=URL,upstream_commit=COMMIT,
                 source_sha256=hashlib.sha256(data.encode()).hexdigest(),
                 txt_sha256=hashlib.sha256(txt.encode()).hexdigest())
        with catalog.open('a',newline='',encoding='utf-8') as f:
            csv.DictWriter(f,fields).writerow(row)
    print(stem.with_suffix('.txt'))


if __name__=='__main__':
    main()
