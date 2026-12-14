"""Nevergrad baseline runner. Invoke from the repository root or any cwd."""
from pathlib import Path
import importlib.util

BASELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASELINE_DIR.parent
RL_EDA_SOURCE = BASELINE_DIR / 'RL-EDA' / 'source_code'
PROBLEMS_DIR = REPO_ROOT / 'problems'


def load_helper(name, relative_path):
    """Load the upstream evaluator without shadowing ICON's utils/environment packages."""
    spec = importlib.util.spec_from_file_location(name, RL_EDA_SOURCE / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import numpy as np
import os
import argparse
import random
import warnings
warnings.filterwarnings("ignore")
import sys
sys.path.insert(0, str(REPO_ROOT))
from utils.run_naming import experiment_name, problem_label



parser = argparse.ArgumentParser(description='Nevergrad')

parser.add_argument('name_algo', type=str, help='name Nevergrad algo')
parser.add_argument('type_problem', type=str, help='type_problem : QUBO, NK or nasbench')
parser.add_argument('dim', type=int, help='Instance size')
parser.add_argument('type_instance', type=int, help='Type instance. Corresponding to the K for NK landscape or to the type of distribution for PUBOi instances')
parser.add_argument('--nb_instances', type=int, default= 10, help="nb instances")

parser.add_argument('--seed', type=int, default=0, help='Seed')
parser.add_argument('--budget', type=int, default=10000, help='num function')

parser.add_argument('--step_record', type=int, default=100, help="nb instances")

args = parser.parse_args()

import nevergrad as ng
WalshExpansion = load_helper('nevergrad_walsh', 'utils/walsh_expansion.py').WalshExpansion
problem_NKlandscape = load_helper('nevergrad_nk', 'environment/nk.py').problem_NKlandscape

type_problem = args.type_problem
name_algo = args.name_algo
dim = args.dim
type_instance = args.type_instance
seed = args.seed

nb_instances = args.nb_instances
budget = args.budget
step_record = args.step_record


np.random.seed(seed)
random.seed(seed)



list_problem = []


if(type_problem == "QUBO"):

    path = str(PROBLEMS_DIR / 'QUBO') + '/'
    for num_instance in range(1, nb_instances + 1):
        filename = path + "puboi_evo_n_" + str(dim) + "_t_" + str(type_instance) + "_i_" + str(num_instance) + ".json"
        f = WalshExpansion()
        f.load(filename)
        list_problem.append(f)

    param = ng.p.TransitionChoice(range(2), repetitions=dim, ordered=False)


elif(type_problem == "NK"):

    path = str(PROBLEMS_DIR / 'nk' / str(dim) / str(type_instance)) + '/'
    for num_instance in range(nb_instances):
        name_instance = path + "nk_" + str(dim) + "_" + str(type_instance) + "_" + str(num_instance) + ".txt"
        list_problem.append(problem_NKlandscape(name_instance))

    param = ng.p.TransitionChoice(range(2), repetitions=dim, ordered=False)
    
    
elif(type_problem == "NK3"):

    D = 3

    path = str(PROBLEMS_DIR / 'nk3' / str(dim) / str(type_instance)) + '/'
    for num_instance in range(nb_instances):
        name_instance = path + "nk_" + str(dim) + "_" + str(type_instance) + "_" + str(D) + "_" + str(num_instance) + ".txt"
        list_problem.append(problem_NKlandscape(name_instance))

    param = ng.p.TransitionChoice(range(D), repetitions=dim, ordered=False)

elif (type_problem == "Bonnans"):

    list_problem = getListInstance_Bonnans(nb_instances, dim)
    
    param = ng.p.TransitionChoice(range(2), repetitions=dim, ordered=False)
    
elif (type_problem == "nasbench"):

    from bbdob import NasBench101
    from bbdob.utils import idx2one_hot

    objective = NasBench101(filename=str(PROBLEMS_DIR / 'NASBench101' / 'nasbench_only108.tfrecord'))
    dim = 26

    K = 3

    param = ng.p.Dict(
        array1 = ng.p.Choice(range(2), repetitions=21),
        array2= ng.p.Choice(range(3), repetitions=5)
    )



RESULTS_DIR = BASELINE_DIR / 'results' / 'results_nevergrad_final'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
# Legacy output layout remains rooted under baseline/, independently of cwd.
RESULTS_PREFIX = str(RESULTS_DIR) + '/'

if not os.path.exists(RESULTS_PREFIX + name_algo ):
    os.mkdir(RESULTS_PREFIX + name_algo)

if not os.path.exists(RESULTS_PREFIX + name_algo + "/" + type_problem ):
    os.mkdir(RESULTS_PREFIX + name_algo + "/" + str(type_problem))
    
if not os.path.exists(RESULTS_PREFIX + name_algo + "/" + type_problem + "/" + str(dim) ):
    os.mkdir(RESULTS_PREFIX + name_algo + "/" + type_problem + "/" + str(dim))

if not os.path.exists(RESULTS_PREFIX + name_algo + "/" + type_problem + "/" + str(dim) + "/" + str(type_instance) ):
    os.mkdir(RESULTS_PREFIX + name_algo + "/" + type_problem + "/" + str(dim) + "/" + str(type_instance))
    

path_result = RESULTS_PREFIX + name_algo + "/" + type_problem + "/" + str(dim) + "/" + str(type_instance) + "/"
first_instance = 1 if type_problem=='QUBO' else 0
instance_range = f'{first_instance}to{first_instance+nb_instances-1}'
label = problem_label('nasbench101' if type_problem=='nasbench' else type_problem.lower(),
                      dim,type_instance,'rl-eda' if type_problem=='QUBO' else 'catalog',instance_range,seed)
name_file_result = experiment_name('nevergrad-'+name_algo,label) + '.txt'


f_results = open(path_result + name_file_result, "w")
f_results.write("runtime, mean, median, std, 2%, 5%, 10%, 25%, 50%, 75%, 90%, 95%, 98%" + "\n")
f_results.close()


table_scores = np.zeros((budget//step_record, nb_instances ))


def get_Score_Problem(optimizer, problem, type_problem, id):

    cpt = 1
    index = 0

    best_loss = float("inf")

    for _ in range(optimizer.budget):

        x = optimizer.ask()

        if (type_problem == "QUBO" or type_problem == "UBQP"):
            solution = 2 * np.array(x.value) - 1
            loss = problem.eval(solution)
        elif(type_problem == "nasbench"):

            array1 = np.array(x.value['array1'])
            array2 = np.array(x.value['array2'])
            array_sol1 = idx2one_hot(array1, 3)
            array_sol2 = idx2one_hot(array2, 3)
            solution = np.vstack((array_sol1, array_sol2))
            evals, info = objective(solution)
            loss = evals[0]
            
        else:
            loss = problem.eval(np.array(x.value))

        if(loss < best_loss ):
            best_loss = loss

        optimizer.tell(x, loss)

        if(cpt%step_record == 0):
            table_scores[index, id] = best_loss
            

            index += 1

        cpt += 1
        
        
    print("table score")
    print(table_scores)
    
    print(best_loss)
    


    return best_loss



print(name_algo)

list_algos = [ng.optimizers.registry.get(name_algo)(parametrization=param, budget=budget) for i in range(nb_instances)]



list_all_scores = []
list_best_scores = []


for idx_run in range(nb_instances):

    print("instance : " + str(idx_run))

    if(type_problem == "nasbench"):
        score = get_Score_Problem(list_algos[idx_run], objective, type_problem, idx_run)
    else:
        score = get_Score_Problem(list_algos[idx_run], list_problem[idx_run], type_problem, idx_run)

    list_best_scores.append(score)




for index in range(table_scores.shape[0]):

    array_score = table_scores[index]

    #print(array_score)
    
    mean = np.mean(array_score)
    
    #print(mean)
    
    median = np.percentile(array_score, 50)
    std = np.std(array_score)
    _2per = np.percentile(array_score, 2)
    _5per = np.percentile(array_score, 5)
    _10per = np.percentile(array_score, 10)
    _25per = np.percentile(array_score, 25)
    _75per = np.percentile(array_score, 75)
    _90per = np.percentile(array_score, 90)
    _95per = np.percentile(array_score, 95)
    _98per = np.percentile(array_score, 98)



    f_results = open(path_result + name_file_result, "a")
    f_results.write(str((index + 1)*step_record) + "," +  str(mean) + "," +  str(median) + "," +  str(std) + "," +  str(_2per) + "," +  str(_5per) + "," +  str(_10per) + "," +  str(_25per) + "," +  str(median) + "," +  str(_75per) + "," +  str(_90per) + "," +  str(_95per) + "," +  str(_98per) + "\n")
    f_results.close()

sys.exit(0)
