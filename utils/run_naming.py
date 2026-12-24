"""Portable experiment names shared by ICON, sweeps, and the RL-EDA adapter."""
from datetime import datetime, timedelta, timezone
import hashlib
import re


RUN_TIMEZONE = timezone(timedelta(hours=7), "Asia/Saigon")


def run_start_time():
    return datetime.now(RUN_TIMEZONE)


def slug(value, limit=48):
    text = re.sub(r"[^a-zA-Z0-9.-]+", "-", str(value)).strip(".-").lower() or "run"
    if len(text) > limit:
        digest = hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:6]
        text = text[:limit-7] + "-" + digest
    return text


def experiment_name(algorithm, problem, started_at=None):
    when = started_at or run_start_time()
    if when.tzinfo is None:
        when = when.replace(tzinfo=RUN_TIMEZONE)
    stamp = when.astimezone(RUN_TIMEZONE).strftime("%Y%m%d-%H%M%S-%f")
    return f"{slug(algorithm)}_{slug(problem, 64)}_{stamp}"


def problem_label(problem, n, epistasis, source, instance=None, seed=None, *, bot_k=None, bot_modes=None, colors=None, graph=None):
    problem = problem.lower()
    if problem == "nasbench101":
        label = "nasbench101-cifar10-e108"
    elif problem == "bot":
        label = f"bot{n}-k{bot_k}-m{bot_modes}"
        if source == "generated":
            label += "-gen"
    elif problem == 'leadingones':
        label = f'{problem}{n}-alternating'
    elif problem == 'labs':
        label = f'labs{n}'
    elif problem == 'graph-coloring':
        label = f'coloring-{slug(graph or "myciel3")}-n{n}-c{colors}'
    else:
        kind = "t" if problem == "qubo" else "k"
        source_tag = "puboi" if problem == "qubo" and source == "rl-eda" else {"generated": "gen", "rl-eda": "rleda"}.get(source, source)
        label = f"{problem}{n}-{kind}{epistasis}-{source_tag}"
    if instance is not None:
        label += "-i" + slug(instance, 16)
    if seed is not None:
        label += "-s" + slug(seed, 16)
    return label


def run_directory_name(config, started_at=None):
    bot = dict(bot_k=config.bot_k,bot_modes=config.bot_modes) if config.problem=='bot' else {}
    if config.problem=='graph-coloring':
        from pathlib import Path
        bot = dict(colors=config.colors,graph=Path(config.instance_path).stem if config.instance_path else 'myciel3')
    problem = problem_label(config.problem,config.n,config.epistasis,
                            config.instance_source,config.instance,config.seed,**bot)
    settings = {k:v for k,v in config.to_dict().items() if k not in
                ('out','device','log_every','threads','seed')}
    tag = hashlib.sha256(repr(settings).encode()).hexdigest()[:6]
    classifier = f'-{config.classifier_type}' if config.algorithm=='teacher-nll' else ''
    prefix = config.algorithm if config.algorithm in ('icon-c','icon-g') else f'icon-{config.algorithm}{classifier}'
    return experiment_name(f'{prefix}-{tag}',problem,started_at)


def rl_eda_algorithm(config):
    """Label the native baseline and its preference-replay ablation."""
    if getattr(config,'replay_coef',0)>0:
        return 'rl-eda-preference-transfer'
    return 'rl-eda'
