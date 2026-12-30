"""Maximizing baseline metrics with ICON's terminal/file formatting."""
import csv
import json
import math
from pathlib import Path
from time import perf_counter

from utils.logging_utils import json_safe
from utils.console_logging import format_line
from utils.run_naming import experiment_name, problem_label, run_start_time


class BaselineLog:
    fields = ('fe','best','mean_reward','objective_evaluations','step','elapsed',
              'unique_solutions','duplicates','duplicate_rate','unique_solution_ratio',
              'population_best_hamming_mean')

    def __init__(self, config, family, *, instance_id, instance_source, instance_metadata):
        started = run_start_time()
        options = (dict(colors=config.colors,graph=Path(config.instance_path).stem if config.instance_path else 'myciel3')
                   if config.problem=='graph-coloring' else {})
        label = problem_label(config.problem,config.n,config.epistasis,instance_source,config.instance,config.seed,**options)
        self.out = Path(config.out) if config.out else Path(__file__).resolve().parent/'results'/experiment_name(
            family+'-'+config.algorithm,label,started)
        self.out.mkdir(parents=True,exist_ok=False)
        self.config = {**vars(config),'instance':str(config.instance),'instance_id':instance_id,
            'instance_source':instance_source,'instance_metadata':instance_metadata,
            'algorithm':config.algorithm,'baseline_family':family,'objective':family,'objective_id':family+'-maximize-v1',
            'score_direction':'max','optimizer_loss':getattr(config,'optimizer_loss','negative-fitness'),
            'mean_reward_scope':'current-evaluated-population','schema_version':2,
            'started_at':started.isoformat(),'time_zone':'Asia/Saigon','out':str(self.out.resolve())}
        self.started,self.fe,self.step,self.best = perf_counter(),0,0,-math.inf
        self.best_solution = None
        self.optimum = instance_metadata.get('optimal_fitness')
        self.first_optimum_fe = None
        if self.optimum is not None:
            self.fields = (*self.fields,'optimal_fitness','optimum_reached','first_optimum_fe')
        self.best_by_fe,self.last,self.closed = {},None,False
        self.next_log = config.log_every
        self._write_json('config',self.config)
        self.stream = (self.out/'metrics.csv').open('w',newline='',encoding='utf-8')
        self.writer = csv.DictWriter(self.stream,fieldnames=self.fields)
        self.writer.writeheader()
        keys = ('algorithm','baseline_family','problem','n','epistasis','instance','instance_id',
                'instance_source','seed','budget','log_every','score_direction','optimizer_loss',
                'mean_reward_scope','out')
        self.emit('CONFIG',{key:self.config[key] for key in keys})

    def _write_json(self, name, value):
        (self.out/(name+'.json')).write_text(json.dumps(json_safe(value),indent=2,allow_nan=False)+'\n',encoding='utf-8')

    def emit(self, prefix, values):
        message = format_line(prefix,values)
        print(message,flush=True)
        with (self.out/'metrics.txt').open('a',encoding='utf-8') as stream:
            stream.write(message+'\n')

    def record(self, rewards, evaluation_state, solutions):
        values = [float(x) for x in rewards]
        solutions = [tuple(row) for row in solutions]
        if len(solutions) != len(values) or any(len(row) != self.config['n'] for row in solutions):
            raise ValueError('Baseline solutions must match reward count and problem dimension')
        if not values or not all(math.isfinite(v) or (self.config['problem']=='ehrlich' and v==-math.inf) for v in values):
            raise ValueError('Baseline rewards must be finite and nonempty')
        if self.fe+len(values)>self.config['budget']:
            raise ValueError('Baseline exceeded FE budget')
        if evaluation_state['fe'] != self.fe + len(values):
            raise ValueError('Baseline evaluation count does not match the logged batch')
        for value, solution in zip(values, solutions):
            self.fe += 1
            if self.optimum is not None and self.first_optimum_fe is None and value>=self.optimum:
                self.first_optimum_fe = self.fe
            if self.best_solution is None or value > self.best:
                self.best, self.best_solution = value, solution
            if self.fe in (1000,2000,5000,10000):
                self.best_by_fe[str(self.fe)] = self.best
        self.step += 1
        self.last = dict(fe=self.fe,best=self.best,mean_reward=sum(values)/len(values),
                         objective_evaluations=evaluation_state['objective_evaluations'],
                         step=self.step,elapsed=perf_counter()-self.started,
                         unique_solutions=evaluation_state['unique_solutions'],
                         duplicates=evaluation_state['duplicates'],
                         duplicate_rate=evaluation_state['duplicate_rate'],
                         unique_solution_ratio=evaluation_state['unique_solutions']/self.fe,
                         population_best_hamming_mean=sum(
                             sum(value != best for value, best in zip(row, self.best_solution))
                             for row in solutions)/len(solutions))
        if self.optimum is not None:
            self.last.update(optimal_fitness=self.optimum,optimum_reached=self.first_optimum_fe is not None,
                             first_optimum_fe=self.first_optimum_fe)
        self.writer.writerow(self.last)
        self.stream.flush()
        if self.fe>=self.next_log or self.fe==self.config['budget']:
            self.emit('TRAIN',self.last)
            self.next_log = (self.fe//self.config['log_every']+1)*self.config['log_every']

    def finish(self):
        if self.fe!=self.config['budget']:
            raise ValueError('Baseline did not reach its exact budget')
        result = {**self.last,'best_by_fe':self.best_by_fe,'out':str(self.out.resolve()),'score_direction':'max'}
        self._write_json('summary',result)
        self.emit('DONE',result)
        self.close()
        return result

    def close(self):
        if not self.closed:
            self.stream.close()
            self.closed = True
