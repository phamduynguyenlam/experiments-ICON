"""Aggregate continuous ICON logs with hierarchical instance/seed bootstrap intervals."""
from utils.algorithm_names import icon_variant, deprecated_marginal
from utils.mutation import default_mutation_epsilon
from baseline.cbas.config import matched_cbas

import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

HIDDEN_BASELINES = frozenset(('DiscreteLengler2OnePlusOne', 'Neural1MetaModelLogNormal', 'LPCMA'))

def bootstrap_interval(values, instances, seeds, samples=1000, confidence=.95):
    """Equal-weight instances after averaging seeds; hierarchical resampling."""
    values = np.asarray(values, dtype=float)
    groups = {}
    for value, instance, seed in zip(values, instances, seeds):
        groups.setdefault(str(instance), {}).setdefault(seed, []).append(value)
    arrays = [np.stack([np.mean(runs, axis=0) for runs in group.values()]) for group in groups.values()]
    center = np.mean([a.mean(0) for a in arrays], axis=0)
    if len(arrays) == 1 and len(arrays[0]) == 1:
        return center, center, center
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(samples):
        selected = rng.integers(len(arrays), size=len(arrays))
        boot.append(np.mean([arrays[i][rng.integers(len(arrays[i]),size=len(arrays[i]))].mean(0) for i in selected],axis=0))
    alpha = (1-confidence)/2
    low, high = np.quantile(boot,[alpha,1-alpha],axis=0)
    return center, low, high


def instance_mean(values, instances):
    """Average seeds within each instance, then weight instances equally."""
    groups = {}
    for value, instance in zip(values, instances):
        groups.setdefault(str(instance), []).append(value)
    return np.mean([np.mean(group, axis=0) for group in groups.values()], axis=0)


def config_paths(inputs):
    paths = set()
    for item in inputs:
        path = Path(item)
        if path.name == 'config.json' and path.is_file():
            paths.add(path)
        elif path.is_dir():
            paths.update(path.rglob('config.json'))
    return sorted(paths)


def read_runs(inputs, config_filter=None, metric_columns=None):
    paths = config_paths(inputs)
    runs, legacy, invalid = [], 0, 0
    missing_metric = 0
    def read_metrics(path):
        nonlocal missing_metric
        required = set(metric_columns) if metric_columns else None
        source = ({'fe', 'unique_solutions'} if required and 'unique_solution_ratio' in required else required)
        frame = pd.read_csv(path, usecols=(lambda column: column in source) if source else None)
        if source and not source.issubset(frame.columns):
            missing_metric += 1
            return pd.DataFrame()
        if required and 'unique_solution_ratio' in required:
            fe = pd.to_numeric(frame['fe'], errors='coerce')
            unique = pd.to_numeric(frame['unique_solutions'], errors='coerce')
            frame['unique_solution_ratio'] = unique / fe.where(fe > 0)
        return frame
    for path in paths:
        try:
            config = json.loads(path.read_text(encoding='utf-8-sig'))
        except (OSError, json.JSONDecodeError):
            invalid += 1
            continue
        if config.get('algorithm') in HIDDEN_BASELINES:
            continue
        if deprecated_marginal(config):
            continue
        if config_filter is not None and not config_filter(config):
            continue
        if config.get('baseline_family') in ('nevergrad','eda','vsd','cbas') and config.get('score_direction')=='max':
            metrics = path.parent/'metrics.csv'
            if metrics.is_file():
                frame = read_metrics(metrics)
                if not frame.empty:
                    runs.append({'config':config,'metrics':frame,'path':path.parent})
            continue
        baseline = config.get('type_strategy')=='RL_EDA' and 'type_problem' in config
        if baseline:
            config.update(problem=config['type_problem'].lower(),n=config['dim'],
                          epistasis=config['type_instance'],objective='rl-eda',
                          objective_id='rl-eda-baseline',policy_arch='rl-eda-baseline',
                          instance=config.get('instance',config.get('first_instance',0)),
                          instance_source='baseline',
                          hidden=config.get('nh'),layers=config.get('numberHiddenLayersG'),
                          ppo_epochs=config.get('nb_train'),batch_size=config.get('lambda_'))
            config.setdefault('instance_id',config['instance_metadata'].get('source',path.parent.name)
                              if config.get('instance_metadata') else path.parent.name)
            if not (path.parent/'metrics.csv').is_file():
                continue
            frame = read_metrics(path.parent/'metrics.csv')
            if not frame.empty:
                runs.append({'config':config,'metrics':frame,'path':path.parent})
            continue
        architecture = config.get('architecture_id',config.get('architecture'))
        if architecture not in ('continuous-ar-v1','unconditional-ar-v1'):
            legacy += 1
            continue
        config.setdefault('policy_arch','ar' if architecture=='unconditional-ar-v1' else architecture.removesuffix('-v1'))
        if not (path.parent/'metrics.csv').is_file():
            continue
        frame = read_metrics(path.parent/'metrics.csv')
        if frame.empty:
            continue
        runs.append({'config':config,'metrics':frame,'path':path.parent})
    if legacy:
        print(f'SKIP legacy_runs={legacy} reason=incompatible_metric_schema',flush=True)
    if invalid:
        print(f'SKIP invalid_configs={invalid}',flush=True)
    if missing_metric:
        print(f'SKIP missing_metric_runs={missing_metric}',flush=True)
    if not runs:
        raise ValueError('No nonempty supported continuous ICON training logs found')
    return runs


def method(config):
    """Group retained algorithm variants by the settings that change training."""
    if '_plot_method' in config:
        return config['_plot_method']
    if config.get('baseline_family'):
        return config['algorithm']
    variant = icon_variant(config)
    if variant:
        config = dict(config,algorithm=variant)
        config.pop('teacher_conditioning',None)
        for key in ('objective','objective_id'):
            if str(config.get(key,'')).startswith('classifier-ct-nll'):
                config[key] = config[key].replace('classifier-ct-nll',variant,1)
    algorithm = config.get('algorithm',config.get('type_strategy','rl-eda'))
    excluded = {'problem','n','epistasis','instance','instance_id','instance_source',
                'instance_path','instance_seed','instance_metadata','instance_sha256',
                'seed','out','started_at','time_zone','resolved_device','device',
                'log_every','threads','parameter_count','parameters','git_commit','git_dirty'}
    settings = {key:value for key,value in config.items() if key not in excluded}
    return algorithm + '/' + json.dumps(settings,sort_keys=True)


def algorithm_name(config):
    """Short algorithm name for figure legends, independent of grouping."""
    if '_plot_method' in config:
        return config['_plot_method']
    algorithm = config.get('algorithm')
    variant = icon_variant(config)
    if variant:
        return variant.upper()
    if config.get('type_strategy') in ('RL_EDA','RL-EDA'):
        fitness = config.get('instance_metadata',{}).get('fitness','')
        return 'RL-EDA (mean 3 repeats)' if 'mean' in fitness and 'repeat' in fitness else 'RL-EDA'
    names = {
             'teacher-nll':'Teacher-NLL','sequential-ct-nll':'Sequential CT-NLL',
             'acquisition-ppo':'Acquisition-PPO','acquisition-nll':'Acquisition-NLL'}
    return names.get(algorithm,algorithm or 'Unknown')


def legend_labels(groups):
    """Keep method grouping intact while distinguishing short-name collisions."""
    families = {}
    for key,runs in groups.items():
        families.setdefault(algorithm_name(runs[0]['config']),[]).append(key)
    labels = {}
    fields = (('hidden','h'),('layers','L'),
              ('classifier_type','classifier'),('teacher_conditioning','conditioning'),
              ('margin_mode','margin'),('classifier_min_distance','d_H'),
              ('teacher_score_power','beta'),
              ('fresh_ppo_coef','PPO'),('replay_coef','NLL'),('teacher_proposal','proposal'))
    for name,keys in families.items():
        varying = [(field,title) for field,title in fields if len({
            str(groups[key][0]['config'].get(field)) for key in keys})>1]
        candidates = {}
        for key in keys:
            config = groups[key][0]['config']
            suffix = ', '.join(f'{title}={config.get(field,"default")}' for field,title in varying)
            candidates[key] = f'{name} ({suffix})' if suffix else name
        for index,key in enumerate(keys,1):
            label = candidates[key]
            labels[key] = f'{label} [v{index}]' if list(candidates.values()).count(label)>1 else label
    return labels


def problem_group(config):
    keys = ('problem','n','epistasis','instance_source','budget','batch_size')
    if config.get('problem')=='bot':
        keys = ('problem','n','bot_k','bot_modes','budget','batch_size')
    return json.dumps([(key,config.get(key)) for key in keys],sort_keys=True)


QUBO_ALL_METHODS = (
    'ICON','CMAL3',
    'DiscreteOnePlusOne','DoubleFastGADiscreteOnePlusOne',
    'NGOpt',
    'RF1MetaModelLogNormal','VLPCMA','CbAS')
NAS_METHODS = QUBO_ALL_METHODS + ('MIMIC','VSD')
VSD_PANELS = ('qubo', 'nk128k4', 'nk128k5', 'nk3128',
              'qubo256k5', 'nk256k5', 'nk256k4', 'nasbench101')


def matched_vsd(config):
    """The common 10-sample, 50/50-step VSD-AR comparison setting."""
    return (config.get('baseline_family') == 'vsd'
            and config.get('algorithm') == 'VSD'
            and config.get('policy') == 'ar'
            and config.get('prior') == 'uniform'
            and config.get('batch_size') == 10
            and config.get('cpe_steps') == 50
            and config.get('search_steps') == 50
            and config.get('gradient_samples') == 128
            and config.get('kl_weight') == .1)
NAS_MUTATION_EPS = default_mutation_epsilon((2,)*21+(3,)*5)
NAS_SEED_LABELS = frozenset(str(seed) for seed in range(10))
NK3_METHODS = ('ICON', *(name for name in QUBO_ALL_METHODS
                         if not name.startswith('ICON-')), 'DiscreteLenglerOnePlusOne')
MAIN_FIGURE_PREFIXES = (
    'qubo-n128-k5-baseline', 'qubo-n256-k5-baseline',
    'nk-n128-k4-baseline', 'nk-n256-k4-baseline',
    'nk3-n128-k4-baseline', 'labs-n128-k0-baseline',
    'graph-coloring-n128-k8-baseline', 'nasbench101-n128-k0-baseline')
PLOT_COLORS = {'ICON':'#1465b3','Margin 0':'#d95f02','Batch mean':'#7570b3',
                  'PPO only':'#b07800','Batch quantile':'#a65628',
                  'ICON w/o PPO':'#984ea3','ICON w/o NLL':'#b07800',
                  'ICON w/o Mutation':'#e41a1c','Annealed threshold':'#a65628',
                  'Acquisition-PPO':'#e7298a','Acquisition-NLL':'#1b9e77',
                  'ICON-G':'#0086c9',
                  'CMAL3':'#d95f02','DiscreteLengler2OnePlusOne':'#7570b3',
                  'DiscreteLenglerOnePlusOne':'#a6761d',
                  'DiscreteOnePlusOne':'#8c564b',
                  'DoubleFastGADiscreteOnePlusOne':'#e6ab02',
                  'Neural1MetaModelLogNormal':'#333333',
                  'NGOpt':'#1b9e77','RF1MetaModelLogNormal':'#e7298a',
                  'MIMIC':'#d62728','LPCMA':'#555555','VLPCMA':'#7c3aed',
                  'VSD':'#56B4E9','CbAS':'#cc79a7'}
PLOT_COLORS.update({
    'Annealed threshold (end=0.90)': '#a65628',
    'Annealed threshold (end=0.95)': '#e7298a',
    'Annealed threshold (end=0.99)': '#1b9e77',
    'Batch quantile (q=0.50)': '#66a61e',
    'Batch quantile (q=0.80)': '#e6ab02',
})


def curve_color(config):
    """Resolve colors by plotted algorithm, not serialized grouping settings."""
    return PLOT_COLORS.get(method(config), PLOT_COLORS.get(algorithm_name(config)))


def qubo_50_method(config):
    """Identify the matched QUBO128/type-5 panel, excluding other ablations."""
    if (config.get('problem'),config.get('n'),config.get('epistasis')) != ('qubo',128,5):
        return None
    if config.get('budget') != 10000:
        return None
    if config.get('replay_coef',1)!=1 or config.get('fresh_ppo_coef',1)!=1:
        return None
    algorithm = config.get('algorithm')
    if config.get('baseline_family') == 'cbas':
        return 'CbAS' if matched_cbas(config) else None
    if matched_vsd(config):
        return 'VSD'
    if config.get('baseline_family') == 'nevergrad':
        return algorithm if algorithm in QUBO_ALL_METHODS else None
    if (icon_variant(config) != 'icon'
            or config.get('classifier_type','pairwise') != 'pairwise'
            or config.get('teacher_proposal') != 'mutation'
            or config.get('teacher_mutation_epsilon') != .075
            or config.get('margin_mode') != 'positive'):
        return None
    distance = config.get('classifier_min_distance',0)
    if distance == 0 and config.get('classifier_distance_mode') in (None,'label'):
        return icon_variant(config).upper()
    return None


def panel_method(config, panel):
    if config.get('baseline_family') == 'cbas':
        shapes = {'qubo':('qubo',128,5), 'qubo256k5':('qubo',256,5),
                  'nk128k4':('nk',128,4), 'nk128k5':('nk',128,5),
                  'nk256k4':('nk',256,4), 'nk256k5':('nk',256,5),
                  'nk3128':('nk3',128,4)}
        if panel in shapes:
            valid_shape = tuple(config.get(k) for k in ('problem','n','epistasis')) == shapes[panel]
        elif panel in ('labs128','labs256'):
            valid_shape = (config.get('problem'),config.get('n')) == ('labs',128 if panel=='labs128' else 256)
        else:
            valid_shape = panel=='nasbench101' and config.get('problem')=='nasbench101' and config.get('n')==26
        return 'CbAS' if valid_shape and matched_cbas(config) else None
    if icon_variant(config) == 'icon-g':
        return None
    if panel=='nasbench101' and str(config.get('seed')) not in NAS_SEED_LABELS:
        return None
    if config.get('algorithm') in HIDDEN_BASELINES:
        return None
    if config.get('baseline_family') == 'vsd' and not matched_vsd(config):
        return None
    if panel in ('labs128','labs256'):
        n = 128 if panel=='labs128' else 256
        if (config.get('problem'),config.get('n'),config.get('budget')) != ('labs',n,10000):
            return None
        if config.get('baseline_family')=='nevergrad':
            return config.get('algorithm')
        eps=config.get('teacher_mutation_eps',config.get('teacher_mutation_epsilon'))
        if (icon_variant(config)=='icon' and config.get('teacher_prior')=='mutation'
                and config.get('teacher_proposal')=='mutation' and eps is not None
                and abs(eps-(.075 if n==128 else .0375))<1e-8
                and config.get('classifier_type','pairwise')=='pairwise'
                and config.get('classifier_min_distance',0)==0 and config.get('margin_mode')=='positive'
                and config.get('fresh_ppo_coef',1)==1 and config.get('replay_coef',1)==1):
            return 'ICON'
        return None
    if panel in ('qubo256k5','nk256k5','nk256k4'):
        expected = ('qubo',256,5) if panel=='qubo256k5' else ('nk',256,4 if panel=='nk256k4' else 5)
        if (config.get('problem'),config.get('n'),config.get('epistasis')) != expected or config.get('budget') != 10000:
            return None
        if matched_vsd(config):
            return 'VSD'
        if config.get('baseline_family') == 'nevergrad':
            name = config.get('algorithm')
            methods = QUBO_ALL_METHODS
            return name if name in methods else None
        epsilon = config.get('teacher_mutation_eps',config.get('teacher_mutation_epsilon'))
        if (icon_variant(config)=='icon' and config.get('classifier_type','pairwise')=='pairwise'
                and config.get('teacher_proposal')=='mutation' and epsilon is not None
                and abs(epsilon-.0375)<1e-8 and config.get('margin_mode')=='positive'
                and config.get('classifier_min_distance',0)==0
                and config.get('fresh_ppo_coef',1)==1 and config.get('replay_coef',1)==1):
            return 'ICON'
        return None
    if panel == 'qubo':
        return qubo_50_method(config)
    if panel == 'nk3128':
        if (config.get('problem'),config.get('n'),config.get('epistasis'),config.get('budget')) != ('nk3',128,4,10000):
            return None
        if matched_vsd(config):
            return 'VSD'
        if config.get('baseline_family') == 'nevergrad':
            name = config.get('algorithm')
            return name if name in NK3_METHODS else None
        epsilon = config.get('teacher_mutation_eps',config.get('teacher_mutation_epsilon'))
        if (icon_variant(config) == 'icon' and config.get('classifier_type') == 'pairwise'
                and config.get('teacher_proposal') == 'mutation'
                and epsilon is not None and abs(epsilon - .05625) < 1e-8
                and config.get('margin_mode') == 'positive'
                and config.get('classifier_min_distance',0) == 0
                and config.get('fresh_ppo_coef',1) == 1
                and config.get('replay_coef',1) == 1):
            return 'ICON'
        return None
    shape = ((config.get('problem'),config.get('n'),config.get('epistasis'))
             if panel != 'nasbench101' else (config.get('problem'),None,None))
    expected = {'nk128k4':('nk',128,4),'nk128k5':('nk',128,5),
                'nasbench101':('nasbench101',None,None)}[panel]
    if shape != expected or config.get('budget') != 10000:
        return None
    if config.get('replay_coef',1)!=1 or config.get('fresh_ppo_coef',1)!=1:
        return None
    algorithm = config.get('algorithm')
    if config.get('baseline_family') in ('nevergrad','eda','vsd'):
        methods = NAS_METHODS if panel=='nasbench101' else (*QUBO_ALL_METHODS, 'VSD')
        return algorithm if algorithm in methods else None
    if (icon_variant(config) is not None and config.get('classifier_type','pairwise') == 'pairwise'
            and config.get('teacher_proposal') == 'mutation'
            and math.isclose(config.get('teacher_mutation_eps',config.get('teacher_mutation_epsilon',-1)),
                             NAS_MUTATION_EPS if panel=='nasbench101' else .075, abs_tol=1e-9)
            and config.get('margin_mode') == 'positive'
            and config.get('classifier_min_distance',0) == 0
            and config.get('classifier_distance_mode') in (None,'label')):
        name = icon_variant(config).upper()
        return name if panel!='nasbench101' or name in NAS_METHODS else None
    return None


def select_panel(runs, panel):
    """One complete run for each matched instance and seed per method."""
    if panel in ('labs128','labs256'):
        selected = {}
        for run in runs:
            c=run['config']; name=panel_method(c,panel)
            if not name or int(c.get('instance',-1))!=0 or not 0<=int(c.get('seed',-1))<10 or run['metrics']['fe'].max()<10000:
                continue
            key=(0,int(c['seed'])); group=selected.setdefault(name,{})
            old=group.get(key)
            if old is None or (c.get('started_at',''),str(run['path'])) > (old['config'].get('started_at',''),str(old['path'])):
                group[key]=run
        common={(0,seed) for seed in range(10)}
        incomplete={name:len(common-set(group)) for name,group in selected.items() if not common.issubset(group)}
        for name,count in sorted(incomplete.items()):
            print(f'SKIP {panel} method={name} missing_seeds={count}',flush=True)
        selected={name:group for name,group in selected.items() if common.issubset(group)}
        if 'ICON' not in selected or len(selected)<2:
            raise ValueError(f'{panel}: need ICON and at least one baseline with all ten seeds 0-9')
        return [{**group[key],'config':{**group[key]['config'],'_plot_method':name}}
                for name,group in selected.items() for key in sorted(common)]
    methods = (NAS_METHODS if panel=='nasbench101' else
               (*NK3_METHODS, 'VSD', 'CbAS') if panel=='nk3128' else
               (*QUBO_ALL_METHODS, 'VSD'))
    selected = {name:{} for name in methods}
    seeds = range(10)
    for run in runs:
        config = run['config']
        name = panel_method(config,panel)
        if name is None or 'fe' not in run['metrics'] or run['metrics']['fe'].max() < 10000:
            continue
        try:
            instance, seed = int(config['instance']), int(config['seed'])
        except (KeyError,TypeError,ValueError):
            continue
        if (panel=='nasbench101' and config.get('baseline_family')=='vsd'
                and config.get('instance_id')=='nasbench101-cifar10-108' and instance in (0,1)):
            instance = 0  # One NAS dataset; historical VSD logs label it instance 1.
            run = {**run,'config':{**config,'instance':0}}
        instances = (0,) if panel == 'nasbench101' else range(1,6)
        if instance not in instances or seed not in seeds:
            continue
        key = (instance,seed)
        previous = selected[name].get(key)
        if previous is None or (config.get('started_at',''),str(run['path'])) > (previous['config'].get('started_at',''),str(previous['path'])):
            selected[name][key] = run
    required = {(instance,seed) for instance in ((0,) if panel == 'nasbench101' else range(1,6))
                for seed in seeds}
    if set(selected.get('CbAS', {})) != required:
        selected.pop('CbAS', None)
    if panel in VSD_PANELS and set(selected['VSD']) != required:
        print(f'SKIP {panel} method=VSD completed={len(selected["VSD"])}/{len(required)}', flush=True)
        del selected['VSD']
    if panel=='nk256k4':
        selected = {name:group for name,group in selected.items() if group or name=='ICON'}
        if len(selected)<2:
            raise ValueError('nk256k4: need ICON and at least one baseline')
    missing = {name:sorted(required-set(group)) for name,group in selected.items() if set(group)!=required}
    if missing:
        details = '; '.join(f'{name}: {len(pairs)} missing' for name,pairs in missing.items())
        raise ValueError(f'{panel} panel is incomplete ({details})')
    common = required
    panel = []
    for name,group in selected.items():
        for key in sorted(common):
            run = group[key]
            panel.append({**run,'config':{**run['config'],'_plot_method':name}})
    return panel


def graph_coloring_method(config, panel):
    """Select the requested DIMACS graph, color count, and main ICON or baseline."""
    if str(config.get('seed')) not in NAS_SEED_LABELS:
        return None
    if config.get('algorithm') in HIDDEN_BASELINES:
        return None
    colors = {'miles250': 8, 'miles500': 20, 'miles1000': 42}[panel]
    if (config.get('problem'), config.get('n'), config.get('colors'), config.get('budget')) != ('graph-coloring', 128, colors, 10000):
        return None
    instance_id = str(config.get('instance_id', '')).lower()
    source = str(config.get('instance_path') or config.get('instance_metadata', {}).get('source', '')).replace('\\', '/').lower()
    if instance_id != f'coloring-{panel}-c{colors}' and Path(source).name != f'{panel}.col':
        return None
    if config.get('baseline_family') == 'cbas':
        return 'CbAS' if matched_cbas(config) else None
    if config.get('baseline_family')=='vsd':
        if (config.get('algorithm')=='VSD' and config.get('policy')=='ar'
                and config.get('prior')=='uniform' and config.get('batch_size')==10
                and config.get('cpe_steps')==50 and config.get('search_steps')==50
                and config.get('gradient_samples')==512 and config.get('kl_weight')==.1):
            return 'VSD'
        return None
    if config.get('baseline_family') in ('nevergrad', 'eda'):
        return config.get('algorithm')
    if (icon_variant(config) == 'icon' and config.get('classifier_type', 'pairwise') == 'pairwise'
            and config.get('teacher_proposal') == 'mutation' and config.get('margin_mode') == 'positive'
            and config.get('classifier_min_distance', 0) == 0
            and config.get('fresh_ppo_coef', 1) == 1 and config.get('replay_coef', 1) == 1):
        return 'ICON'
    return None


def coloring_baseline_method(config):
    """Keep the main pairwise ICON configuration, excluding threshold ablations."""
    if config.get('budget') != 10000:
        return None
    if config.get('baseline_family') == 'cbas':
        return 'CbAS' if matched_cbas(config) else None
    if config.get('baseline_family') == 'vsd':
        return ('VSD' if config.get('algorithm') == 'VSD'
                and config.get('policy') == 'ar' and config.get('prior') == 'uniform'
                and config.get('batch_size') == 10 and config.get('cpe_steps') == 50
                and config.get('search_steps') == 50 and config.get('gradient_samples') == 512
                and config.get('kl_weight') == .1 else None)
    if config.get('baseline_family') in ('nevergrad', 'eda'):
        return config.get('algorithm')
    eps = config.get('teacher_mutation_eps', config.get('teacher_mutation_epsilon', -1))
    if (icon_variant(config) == 'icon' and config.get('classifier_type', 'pairwise') == 'pairwise'
            and config.get('teacher_proposal') == 'mutation' and config.get('margin_mode') == 'positive'
            and config.get('classifier_min_distance', 0) == 0
            and config.get('fresh_ppo_coef', 1) == 1 and config.get('replay_coef', 1) == 1
            and math.isclose(eps, default_mutation_epsilon((int(config['colors']),)*int(config['n'])), abs_tol=1e-9)):
        return 'ICON'
    return None


def select_coloring(runs, panel):
    """Keep methods with completed runs for every seed from 0 through 9."""
    groups = {}
    for run in runs:
        config = run['config']; name = graph_coloring_method(config, panel)
        if not name or run['metrics']['fe'].max() < 10000:
            continue
        try:
            seed = int(config['seed'])
        except (KeyError, TypeError, ValueError):
            continue
        if seed not in range(10):
            continue
        group = groups.setdefault(name, {})
        previous = group.get(seed)
        if previous is None or (config.get('started_at', ''), str(run['path'])) > (previous['config'].get('started_at', ''), str(previous['path'])):
            group[seed] = run
    required = set(range(10))
    complete = {}
    for name, group in sorted(groups.items()):
        missing = sorted(required - set(group))
        if missing:
            print(f'SKIP {panel} method={name} completed={len(group)}/10 missing_seeds={missing}', flush=True)
        else:
            print(f'COLORING method={name} completed=10/10', flush=True)
            complete[name] = group
    if not complete:
        raise ValueError(f'{panel}: no method has all 10 completed seeds (0-9)')
    return [{**group[seed], 'config': {**group[seed]['config'], '_plot_method': name}}
            for name, group in complete.items() for seed in sorted(required)]


def select_qubo_50(runs):
    return select_panel(runs,'qubo')


ABLATION_GROUPS = {
    'conditioning': ('ICON','Batch mean',
                     'Batch quantile (q=0.50)','Batch quantile (q=0.80)',
                     'Annealed threshold (end=0.90)','Annealed threshold (end=0.95)',
                     'Annealed threshold (end=0.99)'),
    'policy-components': ('ICON','ICON w/o PPO','ICON w/o NLL','ICON w/o Mutation','Acquisition-PPO','Acquisition-NLL'),
    'combined': ('ICON','Batch mean','Batch quantile','Acquisition-PPO','Acquisition-NLL','PPO only'),
    'margin': ('ICON','Margin 0'),
    'batch-mean': ('ICON','Batch mean'),
    'batch-quantile': ('ICON','Batch quantile'),
    'acquisition': ('ICON','Acquisition-NLL','Acquisition-PPO'),
    'normalization': ('ICON','ICON-G'),
}


def grouped_ablation_method(config, panel, group):
    """Classify explicitly configured variants without changing other plot groups."""
    expected = {'qubo':('qubo',128,5), 'nk128k4':('nk',128,4),
                'nk128k5':('nk',128,5), 'nk3128':('nk3',128,4), 'nasbench101':('nasbench101',26,5),
                'labs128':('labs',128,5), 'miles250':('graph-coloring',128,5)}[panel]
    if tuple(config.get(key) for key in ('problem','n','epistasis')) != expected or config.get('budget') != 10000:
        return None
    if (config.get('classifier_min_distance',0) != 0
            or config.get('classifier_distance_schedule','fixed') != 'fixed'
            or config.get('classifier_pair_sampling','history') != 'history'):
        return None
    proposal = config.get('teacher_proposal')
    eps = config.get('teacher_mutation_epsilon',config.get('teacher_mutation_eps'))
    expected_eps = (NAS_MUTATION_EPS if panel == 'nasbench101' else .05625 if panel == 'nk3128'
                    else default_mutation_epsilon((int(config['colors']),)*int(config['n']))
                    if panel == 'miles250' else .075)
    if proposal == 'mutation' and (eps is None or abs(eps-expected_eps)>1e-8):
        return None
    kind = config.get('classifier_type','pairwise')
    margin = config.get('margin_mode')
    ppo = config.get('fresh_ppo_coef',1)
    nll = config.get('replay_coef',1)
    variant = icon_variant(config)
    algorithm = config.get('algorithm')
    if group == 'conditioning':
        if proposal != 'mutation' or ppo != 1 or nll != 1:
            return None
        if kind == 'pairwise' and margin == 'positive' and variant == 'icon':
            return 'ICON'
        if variant == 'icon' and kind == 'annealed-threshold':
            end = config.get('classifier_percentile_end', .95)
            if config.get('classifier_percentile_start', .5) == .5 and end in (.90, .95, .99):
                return f'Annealed threshold (end={end:.2f})'
            return None
        if variant == 'icon' and kind == 'batch-mean':
            return 'Batch mean'
        if variant == 'icon' and kind == 'batch-quantile' and config.get('classifier_quantile') in (.5, .8):
            return f'Batch quantile (q={config["classifier_quantile"]:.2f})'
        return None
    if algorithm in ('acquisition-ppo','acquisition-nll'):
        if proposal == 'mutation' and kind == 'pairwise' and margin == 'positive' and ppo == 1 and nll == 1 and config.get('teacher_score_transform') == 'exponential' and config.get('teacher_score_power') == 10:
            return {'acquisition-ppo':'Acquisition-PPO','acquisition-nll':'Acquisition-NLL'}[algorithm]
        return None
    if variant != 'icon' or kind != 'pairwise' or margin != 'positive':
        return None
    if proposal == 'mutation':
        if ppo == 1 and nll == 1: return 'ICON'
        if ppo == 0 and nll == 1: return 'ICON w/o PPO'
        if ppo == 1 and nll == 0: return 'ICON w/o NLL'
    if proposal == 'behavior' and config.get('teacher_prior') == 'behavior' and ppo == 1 and nll == 1:
        return 'ICON w/o Mutation'
    return None


def ablation_method(config, panel, group):
    if panel=='nasbench101' and str(config.get('seed')) not in NAS_SEED_LABELS:
        return None
    if group in ('conditioning','policy-components'):
        return grouped_ablation_method(config,panel,group)
    expected = {'qubo':('qubo',128,5),'nk128k4':('nk',128,4),
                'nk128k5':('nk',128,5),'nasbench101':('nasbench101',26,5)}[panel]
    if tuple(config.get(key) for key in ('problem','n','epistasis'))!=expected:
        return None
    if (config.get('budget')!=10000 or config.get('teacher_proposal')!='mutation'
            or config.get('teacher_mutation_epsilon')!=.075
            or config.get('classifier_min_distance',0)!=0
            or config.get('classifier_distance_schedule','fixed')!='fixed'
            or config.get('classifier_pair_sampling','history')!='history'
            or config.get('fresh_ppo_coef',1)!=1
            or (config.get('replay_coef',1)!=1 and not (group=='combined' and config.get('replay_coef')==0))):
        return None
    algorithm = config.get('algorithm')
    conditioning = 'global' if icon_variant(config)=='icon-g' else config.get('teacher_conditioning','reference')
    margin = config.get('margin_mode')
    kind = config.get('classifier_type','pairwise')
    if group=='combined':
        if algorithm in ('acquisition-ppo','acquisition-nll'):
            if (kind=='pairwise' and margin=='positive' and
                    config.get('teacher_score_transform')=='exponential' and
                    config.get('teacher_score_power')==10):
                return {'acquisition-ppo':'Acquisition-PPO','acquisition-nll':'Acquisition-NLL'}[algorithm]
            return None
        if icon_variant(config)!='icon' or conditioning!='reference':
            return None
        if kind=='pairwise' and margin=='positive':
            return 'PPO only' if config.get('replay_coef',1)==0 else 'ICON'
        if kind=='batch-quantile' and config.get('classifier_quantile')==.8 and config.get('replay_coef',1)==1:
            return 'Batch quantile'
        if kind=='batch-mean' and config.get('replay_coef',1)==1:
            return 'Batch mean'
        return None
    if group=='acquisition' and algorithm in ('acquisition-ppo','acquisition-nll'):
        if kind=='pairwise' and conditioning=='reference' and margin=='positive':
            return {'acquisition-ppo':'Acquisition-PPO','acquisition-nll':'Acquisition-NLL'}[algorithm]
        return None
    if icon_variant(config) is None:
        return None
    if group=='normalization' and kind=='pairwise' and margin=='positive' and conditioning=='global':
        return 'ICON-G'
    if conditioning!='reference':
        return None
    if kind=='pairwise' and margin=='positive':
        return 'ICON'
    if group=='margin' and kind=='pairwise' and margin=='zero':
        return 'Margin 0'
    if group=='batch-quantile' and kind=='batch-quantile' and config.get('classifier_quantile')==.8:
        return 'Batch quantile'
    if group=='batch-mean' and kind=='batch-mean':
        return 'Batch mean'
    return None


def select_ablation(runs, panel, group):
    selected = {label:{} for label in ABLATION_GROUPS[group]}
    for run in runs:
        label = ablation_method(run['config'],panel,group)
        if label is None or run['metrics']['fe'].max()<10000:
            continue
        config = run['config']
        instance,seed = int(config['instance']),int(config['seed'])
        if panel in ('nasbench101','labs128','miles250'):
            valid = instance==0 and 0<=seed<10
        else:
            valid = 1<=instance<=5 and 0<=seed<10
        if not valid:
            continue
        key = (instance,seed)
        previous = selected[label].get(key)
        if previous is None or str(run['path'])>str(previous['path']):
            selected[label][key] = run
    if group in ('conditioning','policy-components'):
        required = ({(0, seed) for seed in range(10)} if panel in ('nasbench101','labs128','miles250') else
                    {(instance,seed) for instance in range(1,6) for seed in range(10)})
        for label, items in selected.items():
            if set(items) != required:
                print(f'SKIP {panel}/{group} method={label} completed={len(items)}/{len(required)}',flush=True)
        selected = {label:items for label,items in selected.items() if set(items)==required}
        if not selected:
            raise ValueError(f'{panel}/{group}: no method has all {len(required)} required runs')
        return [{**items[key],'config':{**items[key]['config'],'_plot_method':label}}
                for label,items in selected.items() for key in sorted(required)]
    # Acquisition variants can be plotted separately where only one has completed.
    if group in ('acquisition','combined'):
        selected = {label:items for label,items in selected.items() if items}
        if 'ICON' not in selected or len(selected)<2:
            raise ValueError(f'{panel}/{group}: need ICON and at least one completed acquisition variant')
    common = set.intersection(*(set(items) for items in selected.values()))
    if not common:
        raise ValueError(f'{panel}/{group}: no completed instance/seed pairs shared by all methods')
    return [{**run,'config':{**run['config'],'_plot_method':label}}
            for label,items in selected.items() for key in sorted(common)
            for run in [items[key]]]


def has_qubo_50_configs(inputs):
    for path in config_paths(inputs):
        if 'qubo128-t5' not in str(path.parent).lower():
            continue
        try:
            config = json.loads(path.read_text(encoding='utf-8-sig'))
        except (OSError, json.JSONDecodeError):
            continue
        if qubo_50_method(config) is not None:
            return True
    return False


def final_mean_legend_order(labels, scores):
    """Rank plotted methods by their unsmoothed mean at the final FE."""
    return sorted(range(len(labels)), key=lambda index:(-scores[labels[index]],labels[index]))


def save_shared_legend(handles, labels, out, prefix, *, columns=4):
    """Write a horizontal legend as a separate PNG and PDF."""
    rows = math.ceil(len(labels)/columns)
    legend_fig = plt.figure(figsize=(7.4, .20 + .30*rows))
    legend_fig.patch.set_facecolor('white')
    legend_fig.legend(handles, labels, loc='center', ncol=columns,
                      frameon=False, fontsize=9, columnspacing=1.1,
                      handlelength=2.4, handletextpad=.5)
    for extension in ('png','pdf'):
        legend_fig.savefig(out/f'{prefix}-legend.{extension}', dpi=300,
                           bbox_inches='tight', pad_inches=.04)
    plt.close(legend_fig)


def save_main_figure_legend(out):
    """Combine the legends of the eight main comparison panels."""
    out = Path(out)
    methods = set()
    for prefix in MAIN_FIGURE_PREFIXES:
        manifest = out/f'{prefix}-manifest.json'
        if not manifest.is_file():
            raise ValueError(f'Missing main panel manifest: {manifest}')
        methods.update(json.loads(manifest.read_text(encoding='utf-8'))['methods'])
    methods.difference_update(HIDDEN_BASELINES | {'ICON-G'})
    if 'ICON-C' in methods:
        methods.remove('ICON-C')
        methods.add('ICON')
    missing_colors = methods - PLOT_COLORS.keys()
    if missing_colors:
        raise ValueError(f'Missing main legend colors: {sorted(missing_colors)}')
    labels = [name for name in ('ICON', 'VSD', 'MIMIC') if name in methods]
    labels.extend(sorted(methods-set(labels)))
    handles = [Line2D([], [], color=PLOT_COLORS[name], linewidth=2.5) for name in labels]
    short_labels = {
        'DiscreteLengler2OnePlusOne':'Lengler2 (1+1)',
        'DiscreteLenglerOnePlusOne':'Lengler (1+1)',
        'DiscreteOnePlusOne':'Discrete (1+1)',
        'DoubleFastGADiscreteOnePlusOne':'DoubleFastGA (1+1)',
        'Neural1MetaModelLogNormal':'Neural1 (LogNormal)',
        'RF1MetaModelLogNormal':'RF1 (LogNormal)',
    }
    save_shared_legend(handles, [short_labels.get(name,name) for name in labels],
                       out, 'main-comparison', columns=math.ceil(len(labels)/2))
    (out/'main-comparison-legend.json').write_text(json.dumps({
        'panels':MAIN_FIGURE_PREFIXES,
        'methods':{name:PLOT_COLORS[name] for name in labels},
        'display_names':{name:short_labels.get(name,name) for name in labels}
    }, indent=2), encoding='utf-8')
    return out


def save_ablation_figure_legend(out, group):
    """Combine available panels into one legend per ablation group."""
    out = Path(out)
    methods, panels = set(), []
    for path in sorted(out.glob('*-manifest.json')):
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if manifest.get('mode', manifest.get('ablation')) != group:
            continue
        methods.update(manifest['methods'])
        panels.append(path.name)
    if group == 'conditioning':
        methods.discard('ICON-G')
    if 'ICON-C' in methods:
        methods.remove('ICON-C')
        methods.add('ICON')
    labels = [name for name in ABLATION_GROUPS[group] if name in methods]
    labels.extend(sorted(methods-set(labels)))
    if not labels:
        return
    handles = [Line2D([], [], color=PLOT_COLORS[name], linewidth=2.5) for name in labels]
    prefix = f'ablation-{group}'
    columns = math.ceil(len(labels)/2) if group == 'conditioning' else 3
    save_shared_legend(handles, labels, out, prefix, columns=columns)
    (out/f'{prefix}-legend.json').write_text(json.dumps({
        'panels':panels, 'methods':{name:PLOT_COLORS[name] for name in labels}
    }, indent=2), encoding='utf-8')


def nevergrad_batch_mean(frame):
    """Mean of ten evaluated solutions in each fixed FE block, ending at 10, 20, ... ."""
    values = frame[['fe', 'mean_reward']].dropna().copy()
    values = values[(values['fe'] > 0) & (values['fe'] % 1 == 0)]
    values['batch_end'] = ((values['fe'].astype('int64') - 1) // 10 + 1) * 10
    batches = values.groupby('batch_end').agg(
        count=('fe', 'size'), unique_fe=('fe', 'nunique'), mean=('mean_reward', 'mean'))
    complete = batches[(batches['count'] == 10) & (batches['unique_fe'] == 10)]
    return complete['mean'].rename_axis('fe').rename('mean_reward')


def curves(runs, table, x, y, out, prefix, bootstrap_samples, *, show=False, y_min=None,
           x_min=None, uncertainty=True, legend_order=None, y_max=None,
           legend_mode='inside'):
    if show and matplotlib.get_backend().lower()=='agg':
        plt.switch_backend('TkAgg')
    groups = {}
    for run in runs:
        frame = run[table]
        if x in frame and y in frame and not frame[[x,y]].dropna().empty:
            groups.setdefault(method(run['config']),[]).append(run)
    if not groups:
        return False
    nas_only = all(run['config'].get('problem')=='nasbench101' for run in runs)
    labels_by_method = legend_labels(groups)
    fig, ax = plt.subplots(figsize=(7.4,4.6))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#EAEAF2')
    ax.set_axisbelow(True)
    legend_scores = {}
    for label, selected in sorted(groups.items()):
        frames = []
        for run in selected:
            if x == 'fe' and y == 'mean_reward' and run['config'].get('baseline_family') == 'nevergrad':
                frame = nevergrad_batch_mean(run[table])
                if frame.empty:
                    raise ValueError(f'No complete 10-evaluation batches in {run["path"]}')
            else:
                frame = run[table][[x,y]].dropna().groupby(x)[y].mean().sort_index()
            frames.append(frame)
        lower, upper = max(f.index.min() for f in frames), min(f.index.max() for f in frames)
        if x_min is not None:
            lower = max(lower, x_min)
        if lower > upper:
            continue
        grid = np.unique(np.concatenate([f.index.to_numpy() for f in frames]))
        grid = grid[(grid>=lower)&(grid<=upper)]
        if x_min is not None:
            grid = np.unique(np.concatenate(([lower], grid)))
        values=[f.reindex(f.index.union(grid)).sort_index().ffill().reindex(grid).to_numpy() for f in frames]
        instances = [r['config']['instance_id'] for r in selected]
        if uncertainty:
            center,low,high=bootstrap_interval(values,instances,
                [r['config']['seed'] for r in selected],samples=bootstrap_samples)
        else:
            center=instance_mean(values,instances)
        if legend_order == 'final-mean':
            legend_scores[labels_by_method[label]] = float(center[-1])
        style = dict(label=labels_by_method[label],linewidth=1.5,
                     color=curve_color(selected[0]['config']),
                     linestyle='-')
        if labels_by_method[label] == 'ICON':
            style.update(zorder=10, linewidth=2.2)
        line,=ax.step(grid,center,where='post',**style)
        if uncertainty:
            ax.fill_between(grid,low,high,step='post',color=line.get_color(),alpha=.17,linewidth=0)
    if not ax.lines:
        plt.close(fig)
        return False
    labels={'fe':'Evaluations','elapsed':'Wall-clock time (s)',
            'best':'Objective Value','mean_reward':'Mean population fitness',
            'kl':'Old-reference vs live-training Bernoulli KL',
            'population_unique_fraction':'Distinct bitstrings / population size',
            'duplicate_rate':'Cumulative duplicate rate'}
    ax.set_xlabel(labels.get(x,x.replace('_',' ')))
    ax.set_ylabel(labels.get(y,y.replace('_',' ')))
    if x_min is not None:
        ax.set_xlim(left=x_min)
    elif x == 'fe':
        ax.set_xlim(left=0)
    if x == 'fe':
        ax.set_xticks([0,2000,4000,6000,8000,10000])
    if y_min is not None or y_max is not None:
        ax.set_ylim(bottom=y_min, top=y_max)
    if y in ('best','mean_reward') and nas_only:
        bottom = .946 if y_min is None else y_min
        step = .0005
        top = max(.9505 if y_max is None else y_max,bottom+step)
        ticks = np.arange(math.ceil(bottom/step-1e-9),round(top/step)+1)*step
        ax.set_yticks(ticks)
        ax.set_ylim(bottom=bottom,top=top)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value,_:f'{value:.4f}'.rstrip('0').rstrip('.')))
        if x=='fe':
            ax.xaxis.set_major_formatter(FuncFormatter(
                lambda value,_:f'{value/1000:g}k' if value>=1000 else f'{value:g}'))
    ax.grid(color='white',linewidth=1.1)
    handles, legend_text = ax.get_legend_handles_labels()
    if legend_order == 'final-mean':
        ranked = final_mean_legend_order(legend_text,legend_scores)
        handles = [handles[index] for index in ranked]
        legend_text = [legend_text[index] for index in ranked]
    if legend_mode == 'inside':
        ax.legend(handles,legend_text,fontsize=9,frameon=False)
    fig.tight_layout()
    for extension in ('png','pdf'):
        fig.savefig(out/f'{prefix}-{y}-vs-{x}.{extension}',dpi=300,bbox_inches='tight')
    if show:
        plt.show(block=True)
    plt.close(fig)
    return True


def aggregate(inputs,out,bootstrap_samples=1000, *, show=False, problem='auto', ablation=None):
    panel = ('qubo' if problem == 'auto' and has_qubo_50_configs(inputs) else problem)
    if panel in ('miles250', 'miles500', 'miles1000'):
        if ablation:
            raise ValueError('Graph coloring panels do not support --ablation')
        runs = read_runs(inputs, config_filter=lambda c: graph_coloring_method(c, panel), metric_columns=('fe', 'best'))
        selected = select_coloring(runs, panel)
        out = Path(out); out.mkdir(parents=True, exist_ok=True)
        plt.rcParams.update({'font.size':10, 'pdf.fonttype':42, 'ps.fonttype':42, 'axes.spines.top':False, 'axes.spines.right':False})
        seeds = sorted({int(r['config']['seed']) for r in selected})
        prefix = f'{panel}-{len(seeds)}matched-seeds'
        curves(selected, 'metrics', 'fe', 'best', out, prefix, bootstrap_samples,
               show=show, y_min=-15, y_max=0, uncertainty=False,
               legend_order='final-mean', legend_mode='none')
        (out / f'{prefix}-manifest.json').write_text(json.dumps({
            'panel':panel, 'seeds':seeds, 'runs_per_method':len(seeds), 'budget':10000,
            'methods':{name:[str(r['path']) for r in selected if method(r['config'])==name]
                       for name in sorted({method(r['config']) for r in selected})},
            'curve':'unsmoothed step; mean over matched seeds', 'y_min':-15, 'y_max':0, 'uncertainty_band':False,
        }, indent=2), encoding='utf-8')
        return out
    matched_panel = panel in ('qubo','nk128k4','nk128k5','nk3128','qubo256k5','nk256k5','nk256k4','nasbench101','labs128','labs256')
    if ablation and not matched_panel:
        raise ValueError('Ablation plots require --problem qubo, nk128k4, nk128k5 or nasbench101')
    groups_to_plot = tuple(ABLATION_GROUPS) if ablation=='all' else (ablation,)
    if ablation:
        config_filter = lambda config: any(ablation_method(config,panel,group) for group in groups_to_plot)
    else:
        config_filter = (lambda config: panel_method(config,panel)) if matched_panel else None
    runs=read_runs(inputs,config_filter=config_filter,
                   metric_columns=('fe','best') if matched_panel and not ablation else None)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    if ablation:
        plotted = 0
        for group in groups_to_plot:
            try:
                selected = select_ablation(runs,panel,group)
            except ValueError as error:
                if ablation!='all':
                    raise
                print(f'SKIP {error}',flush=True)
                continue
            prefix = f'ablation-{panel}-{group}'
            curves(selected,'metrics','fe','best',out,prefix,bootstrap_samples,show=show,
                   y_min=.946 if panel=='nasbench101' else 700 if panel=='qubo' else .55,
                   uncertainty=False,legend_order='final-mean',legend_mode='none')
            methods = {method(run['config']) for run in selected}
            pairs = sorted({(int(run['config']['instance']),int(run['config']['seed'])) for run in selected})
            (out/f'{prefix}-manifest.json').write_text(json.dumps({
                'panel':panel,'ablation':group,'matched_pairs':pairs,'runs_per_method':len(pairs),
                'methods':{label:[str(run['path']) for run in selected if method(run['config'])==label]
                           for label in sorted(methods)},
                'curve':'unsmoothed step',
                'selection':'completed runs, intersection of instance/seed pairs',
                'configuration_note':('Batch mean uses zero margin; ICON uses positive margin. '
                    'Acquisition variants may differ in warmup and actor objective.'
                    if group=='combined' else 'Acquisition variants can differ in teacher score transform and warmup.'
                    if group=='acquisition' else None)},indent=2),encoding='utf-8')
            print(f'ABLATION problem={panel} group={group} runs_per_method={len(pairs)}',flush=True)
            save_ablation_figure_legend(out, group)
            plotted += 1
        if not plotted:
            raise ValueError('No ablation group has matched completed runs')
        return out
    if matched_panel:
        selected = select_panel(runs,panel)
        prefix = {'qubo':'qubo128-t5-5instances-10seeds',
                  'nk128k4':'nk128-k4-5instances-10seeds',
                  'nk128k5':'nk128-k5-5instances-10seeds',
                  'nk3128':'nk3-n128-k4-5instances-10seeds',
                  'qubo256k5':'qubo256-t5-5instances-10seeds',
                  'nk256k5':'nk256-k5-5instances-10seeds',
                  'nk256k4':'nk256-k4-5instances-10seeds',
                  'labs128':'labs128-10seeds',
                  'labs256':'labs256-10seeds',
                  'nasbench101':'nasbench101-10seeds'}[panel]
        pairs = sorted({(int(r['config']['instance']),int(r['config']['seed'])) for r in selected})
        if len(pairs)!=50 and panel!='nasbench101':
            prefix = f'{panel}-{len(pairs)}matched-runs'
        curves(selected,'metrics','fe','best',out,prefix,bootstrap_samples,show=show,
               y_min=.946 if panel=='nasbench101' else 700 if panel in ('qubo','qubo256k5') else 2.5 if panel.startswith('labs') else .55,
               uncertainty=False,legend_order='final-mean',legend_mode='none')
        (out/f'{prefix}-manifest.json').write_text(json.dumps({
            'matched_pairs':pairs,'runs_per_method':len(pairs),
            'panel':panel,'instances':[0] if panel=='nasbench101' or panel.startswith('labs') else [1,2,3,4,5],
            'seeds':list(range(10)),'budget':10000,
            'methods':{name:[str(run['path']) for run in selected if method(run['config'])==name]
                       for name in sorted({method(run['config']) for run in selected})},
            'curve':'equal-weight instance mean; unsmoothed step curve',
            'legend_order':'unsmoothed mean best-so-far at 10000 FE, descending',
            'fe_start':0,'y_min':.946 if panel=='nasbench101' else 700 if panel in ('qubo','qubo256k5') else 2.5 if panel.startswith('labs') else .55,
            'y_max':.9505 if panel=='nasbench101' else None,
            'uncertainty_band':False},
            indent=2),encoding='utf-8')
        return out
    if problem != 'auto' and problem != 'all':
        if problem=='nk3128':
            runs = [run for run in runs if run['config'].get('problem')=='nk3'
                    and run['config'].get('n')==128]
        else:
            runs = [run for run in runs if run['config'].get('problem') == problem]
        if not runs:
            raise ValueError(f'No runs found for problem={problem}')
    groups={}
    for run in runs:groups.setdefault(problem_group(run['config']),[]).append(run)
    manifest=[]
    metrics=['best','mean_reward','kl','kl_penalty','grad_norm','policy_loss','population_unique_fraction',
             'duplicate_rate']
    for index,(key,selected) in enumerate(sorted(groups.items())):
        config=selected[0]['config']
        prefix=f"{config['problem']}-n{config['n']}-t{config['epistasis']}-group{index}"
        for metric in metrics:curves(selected,'metrics','fe',metric,out,prefix,bootstrap_samples,show=show)
        curves(selected,'metrics','elapsed','best',out,prefix,bootstrap_samples,show=show)
        manifest.append({'prefix':prefix,'group_key':json.loads(key),'runs':[str(r['path']) for r in selected],
                         'methods':sorted({method(r['config']) for r in selected})})
    (out/f'{problem}-manifest.json').write_text(json.dumps({'groups':manifest,'ci':'95% hierarchical instance/seed bootstrap',
        'bootstrap_samples':bootstrap_samples},indent=2),encoding='utf-8')
    return out


def plot_requested(inputs, out, *, problem, n=128, k=0, metric='best',
                   ablation=None, show=False, bootstrap_samples=1000):
    """Plot one explicitly sized benchmark with the official matched run count."""
    panels = {'qubo':'qubo', 'nk':'nk128k4', 'nk3':'nk3128',
              'labs':'labs128', 'nasbench101':'nasbench101',
              'graph-coloring':'miles250'}
    panel = panels[problem]
    def normalize(config):
        c = dict(config)
        if c.get('problem') != problem:
            return None
        # NAS has a fixed mixed-domain encoding; n/k are CLI naming defaults.
        if problem != 'nasbench101' and c.get('n') != n:
            return None
        if problem in ('qubo','nk','nk3') and c.get('epistasis') != k:
            return None
        if problem in ('qubo','nk','nk3') and icon_variant(c) is not None and c.get('teacher_proposal') == 'mutation':
            eps = c.get('teacher_mutation_eps', c.get('teacher_mutation_epsilon'))
            cardinality = 3 if problem == 'nk3' else 2
            expected = default_mutation_epsilon((cardinality,)*n)
            if eps is None or not math.isclose(eps, expected, abs_tol=1e-8):
                return None
        if problem == 'graph-coloring':
            if k and c.get('colors') != k:
                return None
            return c
        if problem in ('qubo','nk','nk3','labs'):
            c['n'] = 128
        if problem == 'labs' and c.get('teacher_proposal') == 'mutation':
            eps = c.get('teacher_mutation_eps', c.get('teacher_mutation_epsilon'))
            if eps is not None and abs(eps-default_mutation_epsilon((2,)*n)) < 1e-8:
                c['teacher_mutation_eps'] = c['teacher_mutation_epsilon'] = .075
        if problem in ('qubo','nk','nk3'):
            c['epistasis'] = 5 if problem == 'qubo' else 4
            if problem == 'nk3':
                c['teacher_mutation_epsilon'] = .05625
                c['teacher_mutation_eps'] = .05625
            elif c.get('teacher_proposal') == 'mutation':
                eps = c.get('teacher_mutation_eps', c.get('teacher_mutation_epsilon'))
                if eps is not None and abs(eps-default_mutation_epsilon((2,)*n)) < 1e-8:
                    c['teacher_mutation_eps'] = c['teacher_mutation_epsilon'] = .075
        return c
    def eligible(config):
        c = normalize(config)
        if c is None:
            return False
        if problem == 'graph-coloring':
            return ablation_method(c,panel,ablation) if ablation else coloring_baseline_method(c)
        return (ablation_method(c,panel,ablation) if ablation else
                'VSD' if matched_vsd(c) and problem == 'labs' else panel_method(c,panel))
    runs = read_runs(inputs, config_filter=eligible, metric_columns=('fe', metric))
    normalized=[]
    for run in runs:
        normalized.append({**run, 'config':normalize(run['config']), '_original_config':run['config']})
    count = 50 if problem in ('qubo','nk','nk3') else 10
    if ablation:
        selected=select_ablation(normalized,panel,ablation)
    elif problem == 'graph-coloring':
        graphs = {str(r['config'].get('instance_id', r['config'].get('instance_path'))) for r in normalized}
        if len(graphs) != 1:
            raise ValueError('Select one graph using --k (number of colors); found ' + str(sorted(graphs)))
        selected=[]
        groups={}
        for run in normalized:
            c=run['config']; seed=int(c['seed'])
            if seed not in range(10) or run['metrics']['fe'].max()<10000: continue
            if c.get('baseline_family')=='vsd' and not (matched_vsd(c) or
                c.get('policy')=='ar' and c.get('prior')=='uniform' and c.get('batch_size')==10
                and c.get('cpe_steps')==50 and c.get('search_steps')==50): continue
            label=coloring_baseline_method(c)
            groups.setdefault(label,{})[seed]=run
        for label, group in groups.items():
            if set(group)!=set(range(10)):
                print(f'SKIP {label}: need seeds 0-9',flush=True); continue
            selected.extend({**r,'config':{**r['config'],'_plot_method':label}} for r in group.values())
    elif problem=='labs':
        groups={}
        for r in normalized:
            c=r['config']; seed=int(c['seed'])
            if seed not in range(10) or r['metrics']['fe'].max()<10000: continue
            label='VSD' if matched_vsd(c) else panel_method(c,panel)
            if label: groups.setdefault(label,{})[seed]=r
        selected=[{**r,'config':{**r['config'],'_plot_method':label}}
                  for label,g in groups.items() if set(g)==set(range(10)) for r in g.values()]
    else:
        groups={}
        for r in normalized:
            c=r['config']; seed=int(c['seed']); instance=int(c['instance'])
            if problem=='nasbench101' and c.get('baseline_family')=='vsd': instance=0
            required_instances=(0,) if problem=='nasbench101' else range(1,6)
            if seed not in range(10) or instance not in required_instances or r['metrics']['fe'].max()<10000: continue
            label=panel_method(c,panel)
            if not label: continue
            g=groups.setdefault(label,{})
            key=(instance,seed)
            if key not in g or str(r['path'])>str(g[key]['path']): g[key]=r
        selected=[{**r,'config':{**r['config'],'_plot_method':label}}
                  for label,g in groups.items() for r in g.values()]
    groups={}
    for r in selected: groups.setdefault(method(r['config']),[]).append(r)
    complete={name:rs for name,rs in groups.items() if len(rs)==count}
    for name,rs in groups.items():
        if len(rs)!=count: print(f'SKIP {name}: {len(rs)}/{count} matched runs',flush=True)
    selected=[r for rs in complete.values() for r in rs]
    if not selected: raise ValueError(f'No methods have the required {count} matched runs')
    for r in selected:
        label=method(r['config']); r['config']={**r['_original_config'],'_plot_method':label}
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    prefix=f'{problem}-n{n}-k{k}-{ablation or "baseline"}'
    if metric != 'best':
        prefix += f'-{metric}'
    bottom=(.946 if problem=='nasbench101' else 700 if problem=='qubo' else
            .55 if problem in ('nk','nk3') else 2.5 if problem=='labs' else -15) if metric=='best' else None
    if problem == 'graph-coloring' and metric == 'mean_reward':
        bottom = -100
    top = 960 if problem == 'qubo' and n == 128 and k == 5 and metric == 'best' else None
    if not curves(selected,'metrics','fe',metric,out,prefix,bootstrap_samples,show=show,
                  y_min=bottom,y_max=0 if problem=='graph-coloring' and metric=='best' else top,
                  uncertainty=False,legend_order='final-mean',legend_mode='none'):
        raise ValueError('No data for metric='+metric)
    for extension in ('png','pdf'):
        (out/f'{prefix}-{metric}-vs-fe.{extension}').replace(out/f'{prefix}.{extension}')
    (out/f'{prefix}-manifest.json').write_text(json.dumps({
        'problem':problem,'n':n,'k':k,'metric':metric,'mode':ablation or 'baseline',
        'mean_reward_aggregation': ('Nevergrad: nonoverlapping complete blocks of 10 evaluated solutions; '
                                    'other methods: logged evaluation batch mean') if metric=='mean_reward' else None,
        'runs_per_method':count,'methods':{name:[str(r['path']) for r in rs] for name,rs in complete.items()}
    },indent=2),encoding='utf8')
    if ablation:
        save_ablation_figure_legend(out, ablation)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',nargs='*')
    p.add_argument('--out',default='figures')
    p.add_argument('--bootstrap-samples',type=int,default=1000)
    p.add_argument('--problem',choices=('qubo','nk','nk3','labs','graph-coloring','nasbench101'),default='qubo')
    p.add_argument('--n',type=int,default=128)
    p.add_argument('--k',type=int,default=0)
    p.add_argument('--metric',default='best',help='CSV metric column; best means best-so-far')
    p.add_argument('--show',action='store_true',help='Open each plot in an interactive window; close it to continue')
    p.add_argument('--main-legend',action='store_true',
                   help='Export one legend beneath the eight main comparison panels from their manifests')
    p.add_argument('--ablation',choices=('conditioning','policy-components'),
                   help='Plot matched ICON ablations without Hamming-distance variants')
    args=p.parse_args()
    if args.bootstrap_samples<1:
        p.error('bootstrap-samples must be positive')
    if not args.inputs and not args.main_legend:
        p.error('provide at least one run input, or use --main-legend')
    try:
        out=(save_main_figure_legend(args.out) if args.main_legend else
             plot_requested(args.inputs,args.out,bootstrap_samples=args.bootstrap_samples,
                       show=args.show,problem=args.problem,n=args.n,k=args.k,metric=args.metric,ablation=args.ablation))
    except (ValueError,FileExistsError) as error:
        p.error(str(error))
    print(f'PLOTS out={out}')


if __name__=='__main__':
    main()
