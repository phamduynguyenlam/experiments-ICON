import itertools
import numpy as np
import torch
import json
import csv
import hashlib
import pytest
from pathlib import Path
from benchmarks import QUBO, NK
from benchmarks.loaders import load_nk, load_qubo, make_benchmark, read_puboi_txt, format_puboi_txt
from main import Config




def test_qubo_spin_convention():
    Q = np.array([[1, 2], [2, -3]], dtype=float)
    X = torch.tensor(list(itertools.product(range(2), repeat=2)))
    expected = [-((2*x.numpy()-1) @ Q @ (2*x.numpy()-1)) for x in X]
    torch.testing.assert_close(QUBO(Q).evaluate(X), torch.tensor(expected, dtype=torch.float32))


def test_nk_tables_and_seeds(tmp_path):
    for d in (2, 3):
        nk = NK.generated(4, 2, d, 5)
        other = NK.generated(4, 2, d, 5)
        torch.testing.assert_close(nk.tables, other.tables)
        X = torch.tensor(list(itertools.product(range(d), repeat=4)))
        expected = []
        for x in X:
            expected.append(sum(nk.tables[i, sum(int(x[j])*d**(2-t) for t,j in enumerate(neigh))] for i,neigh in enumerate(nk.neighbors))/4)
        torch.testing.assert_close(nk.evaluate(X), torch.stack(expected))
        path = tmp_path / f"nk{d}.txt"
        path.write_text(f"4 2 {d}\n" + '\n'.join(map(str, nk.neighbors.flatten().tolist() + nk.tables.flatten().tolist())))
        torch.testing.assert_close(load_nk(path, d).evaluate(X), nk.evaluate(X))


def test_reference_puboi_fixture():
    path = Path(__file__).parent/'fixtures'/'puboi_evo_n_64_t_0_i_1.json'
    problem = json.loads(path.read_text())['problem']
    benchmark = load_qubo(path)
    X = torch.randint(2,(23,64))
    spins = 2*X-1
    # Direct reference objective for this pairwise PUBOi instance.
    assert all(len(t['ids'])==2 for t in problem['terms'])
    expected = -sum(float(t['w'])*spins[:,t['ids'][0]]*spins[:,t['ids'][1]] for t in problem['terms'])
    torch.testing.assert_close(benchmark.evaluate(X),expected.float())


def test_puboi_repeated_diagonal_and_constant_terms(tmp_path):
    path = tmp_path/'qubo.json'
    path.write_text(json.dumps({'problem':{'n':2,'terms':[{'w':3,'ids':[0]}, {'w':2,'ids':[0]},
        {'w':4,'ids':[0,1]},{'w':2,'ids':[0,1]},{'w':99,'ids':[]}]}}))
    benchmark = load_qubo(path)
    torch.testing.assert_close(benchmark.Q,torch.tensor([[5.,3.],[3.,0.]]))


def test_reference_nk_fixtures():
    for d,name in [(2,'nk_64_1_0.txt'),(3,'nk_64_1_3_0.txt')]:
        path = Path(__file__).parent/'fixtures'/name
        benchmark = load_nk(path,d)
        X = torch.randint(d,(23,64))
        # Compute directly from file positions, preserving RL-EDA base-D indexing.
        rows = path.read_text().splitlines()
        expected = []
        for x in X.tolist():
            value = 0
            for i in range(64):
                a,b = int(rows[1+2*i]),int(rows[2+2*i])
                value += float(rows[1+128+i*d*d+x[a]*d+x[b]])/64
            expected.append(value)
        torch.testing.assert_close(benchmark.evaluate(X),torch.tensor(expected))


def test_instances_independent_of_optimizer_seed():
    for problem in ['qubo','nk','nk3']:
        a = make_benchmark(Config(problem=problem,n=4,epistasis=1,seed=0))
        b = make_benchmark(Config(problem=problem,n=4,epistasis=1,seed=99))
        X = torch.randint(2,(20,4))
        assert a.instance_id == b.instance_id
        torch.testing.assert_close(a.evaluate(X),b.evaluate(X))


def test_puboi_txt_lossless_round_trip(tmp_path):
    source = Path(__file__).parent/'fixtures'/'puboi_evo_n_64_t_0_i_1.json'
    problem = json.loads(source.read_text())['problem']
    path = tmp_path/'instance.txt'
    path.write_text(format_puboi_txt(problem, {'upstream_commit': 'test-commit'}), encoding='utf-8')
    restored, provenance = read_puboi_txt(path)
    assert restored == problem
    assert provenance['upstream_commit'] == 'test-commit'
    torch.testing.assert_close(load_qubo(path).Q, load_qubo(source).Q, atol=0, rtol=0)
    assert load_qubo(path).instance_metadata['puboi_metadata']['bound'] == problem['bound']


@pytest.mark.parametrize('text', [
    'WRONG\nn 2\nterms 1\n1 2 0 1\n',
    'PUBOI_TERMS_V1\nn 2\nterms 2\n1 2 0 1\n',
    'PUBOI_TERMS_V1\nn 2\nterms 1\n1 2 0\n',
    'PUBOI_TERMS_V1\nn 2\nterms 1\n1 3 0 1 1\n',
    'PUBOI_TERMS_V1\nn 2\nterms 1\n1 1 2\n',
    'PUBOI_TERMS_V1\nn 2\nterms 1\nnan 2 0 1\n',
])
def test_invalid_puboi_txt(tmp_path, text):
    path = tmp_path/'bad.txt'
    path.write_text(text)
    with pytest.raises(ValueError):
        load_qubo(path)


def test_txt_constant_singleton_repeated_terms(tmp_path):
    problem = {'n':2, 'terms':[{'w':99,'ids':[]}, {'w':3,'ids':[0]}, {'w':2,'ids':[0]},
                              {'w':4,'ids':[0,1]}, {'w':2,'ids':[0,1]}]}
    path = tmp_path/'small.txt'
    path.write_text(format_puboi_txt(problem))
    torch.testing.assert_close(load_qubo(path).Q, torch.tensor([[5.,3.],[3.,0.]]))
    restored, _ = read_puboi_txt(path)
    assert restored == problem


def test_bundled_rl_eda_qubo_catalog_and_integrity():
    root = Path(__file__).resolve().parents[1]/'problems'/'QUBO'
    with (root/'catalog.csv').open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    expected = set(itertools.product([64,128], range(6), range(1,11)))
    expected |= set(itertools.product([256], range(6), range(1,6)))
    expected |= {(256,4,i) for i in range(6,11)}
    expected |= {(256,k,i) for k in (0,2,3) for i in range(6,16)}
    expected -= {(128,2,i) for i in range(6,11)}
    expected -= {(128,3,i) for i in range(6,11)}
    expected -= {(128,4,i) for i in range(6,11)}
    expected -= {(128,5,i) for i in range(1,11)}
    expected |= {(128,5,i) for i in range(1,6)}
    expected.add((128,5,0))  # Validation instance.
    assert len(rows) == len(expected)
    assert {(int(row['n']),int(row['type_t']),int(row['instance'])) for row in rows} == expected
    for row in rows:
        path = root/row['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['txt_sha256']
        benchmark = load_qubo(path)
        assert benchmark.dimension == int(row['n'])
        metadata = benchmark.instance_metadata
        if row['instance'] == '0':
            assert metadata['puboi_metadata']['split'] == 'validation'
            assert metadata['puboi_metadata']['generation']['upstream_commit'] == row['upstream_commit']
            assert hashlib.sha256(path.with_suffix('.json').read_bytes()).hexdigest() == row['source_sha256']
        elif 'generation' in metadata.get('puboi_metadata', {}):
            assert metadata['puboi_metadata']['generation']['upstream_commit'] == row['upstream_commit']
            assert hashlib.sha256(path.with_suffix('.json').read_bytes()).hexdigest() == row['source_sha256']
        else:
            assert metadata['source_git_blob_sha1'] == row['source_git_blob_sha1']
            assert metadata['upstream_commit'] == row['upstream_commit']


def test_rl_eda_directory_resolution_and_bundled_default():
    for directory in (None, str(Path(__file__).resolve().parents[1]/'problems'),
                      str(Path(__file__).resolve().parents[1]/'problems'/'QUBO')):
        config = Config(instance_path=directory, n=64, epistasis=0, instance='1')
        config.validate()
        benchmark = make_benchmark(config)
        assert benchmark.instance_id == 'puboi_evo_n_64_t_0_i_1'
        assert benchmark.instance_metadata['source'].endswith('.txt')
    with pytest.raises(FileNotFoundError, match='Available:'):
        make_benchmark(Config(n=64, epistasis=0, instance='0'))


def test_qubo128_type5_selected_instances_keep_upstream_identity():
    root = Path(__file__).resolve().parents[1]/'problems'/'QUBO'
    with (root/'catalog.csv').open(newline='', encoding='utf-8') as handle:
        catalog = {(int(row['n']),int(row['type_t']),int(row['instance'])):row
                   for row in csv.DictReader(handle)}
    for local,upstream in {1:1,2:4,3:5,4:9,5:10}.items():
        row = catalog[128,5,local]
        assert row['source_url'].endswith(f'puboi_evo_n_128_t_5_i_{upstream}.json')
        benchmark = make_benchmark(Config(n=128,epistasis=5,instance=str(local)))
        assert benchmark.instance_id == f'puboi_evo_n_128_t_5_i_{local}'
        assert benchmark.instance_metadata['source_sha256'] == row['source_sha256']
    for instance in range(6,11):
        with pytest.raises(FileNotFoundError, match='Available:'):
            make_benchmark(Config(n=128,epistasis=5,instance=str(instance)))


def test_qubo128_type4_selected_instances_keep_upstream_identity():
    root = Path(__file__).resolve().parents[1]/'problems'/'QUBO'
    with (root/'catalog.csv').open(newline='', encoding='utf-8') as handle:
        rows = {int(r['instance']):r for r in csv.DictReader(handle)
                if (r['n'],r['type_t']) == ('128','4')}
    assert set(rows) == set(range(1,6))
    for local, upstream in {1:1,2:3,3:6,4:7,5:9}.items():
        assert rows[local]['source_url'].endswith(f'puboi_evo_n_128_t_4_i_{upstream}.json')
        benchmark = make_benchmark(Config(n=128,epistasis=4,instance=str(local)))
        assert benchmark.instance_id == f'puboi_evo_n_128_t_4_i_{local}'
    for instance in (0,6,7,8,9,10):
        with pytest.raises(FileNotFoundError):
            make_benchmark(Config(n=128,epistasis=4,instance=str(instance)))


def test_nk_catalog_covers_all_seeds_for_both_alphabets():
    from benchmarks.catalog import NK_INSTANCE_COUNT, NK_SELECTED_SEEDS, NK3_SELECTED_SEEDS, NK_SHAPES

    for problem,alphabet in [('nk',2), ('nk3',3)]:
        catalog_selection = NK_SELECTED_SEEDS if problem=='nk' else NK3_SELECTED_SEEDS
        for n,k in NK_SHAPES:
            hashes = set()
            if (n,k) in catalog_selection:
                selected_seeds = catalog_selection[n,k]
                instance_ids = range(1,len(selected_seeds)+1)
            else:
                selected_seeds = instance_ids = range(NK_INSTANCE_COUNT)
            for instance, original_seed in zip(instance_ids,selected_seeds):
                benchmark = make_benchmark(Config(problem=problem,n=n,epistasis=k,instance=str(instance),seed=99))
                assert (benchmark.dimension,benchmark.epistasis,benchmark.alphabet_size)==(n,k,alphabet)
                assert benchmark.instance_metadata['instance_seed']==original_seed
                hashes.add(benchmark.instance_metadata['sha256'])
            assert len(hashes)==len(selected_seeds)
    with pytest.raises(FileNotFoundError, match='catalog IDs are 1..5'):
        make_benchmark(Config(problem='nk',n=128,epistasis=4,instance='0'))


def test_nk3_catalog_supports_conditional_transfer_policy():
    from utils.icon_utils import make_policy

    config = Config(problem='nk3',n=64,epistasis=1,instance='3').validate()
    benchmark = make_benchmark(config)
    policy = make_policy(config,benchmark.alphabet_size)
    assert policy.action_sizes == (3,)*config.n


def test_qubo128_type2_selected_instances_keep_upstream_identity():
    root = Path(__file__).resolve().parents[1]/'problems'/'QUBO'
    with (root/'catalog.csv').open(newline='', encoding='utf-8') as f:
        rows = {int(r['instance']):r for r in csv.DictReader(f) if (r['n'],r['type_t'])==('128','2')}
    assert set(rows)==set(range(1,6))
    for local,upstream in {1:1,2:3,3:8,4:9,5:10}.items():
        assert rows[local]['source_url'].endswith(f'puboi_evo_n_128_t_2_i_{upstream}.json')
        bench=make_benchmark(Config(n=128,epistasis=2,instance=str(local)))
        assert bench.instance_id==f'puboi_evo_n_128_t_2_i_{local}'
    for i in (0,6,7,8,9,10):
        with pytest.raises(FileNotFoundError):
            make_benchmark(Config(n=128,epistasis=2,instance=str(i)))


def test_qubo128_type3_selected_instances_keep_upstream_identity():
    root = Path(__file__).resolve().parents[1]/'problems'/'QUBO'
    with (root/'catalog.csv').open(newline='',encoding='utf-8') as f:
        rows={int(r['instance']):r for r in csv.DictReader(f) if (r['n'],r['type_t'])==('128','3')}
    assert set(rows)==set(range(1,6))
    for local,upstream in {1:2,2:3,3:5,4:7,5:10}.items():
        assert rows[local]['source_url'].endswith(f'puboi_evo_n_128_t_3_i_{upstream}.json')
        b=make_benchmark(Config(n=128,epistasis=3,instance=str(local)))
        assert b.instance_id==f'puboi_evo_n_128_t_3_i_{local}'
    for i in (0,6,7,8,9,10):
        with pytest.raises(FileNotFoundError):make_benchmark(Config(n=128,epistasis=3,instance=str(i)))
