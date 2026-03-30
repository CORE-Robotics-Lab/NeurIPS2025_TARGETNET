
import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

import random
import copy
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.optim as optim
import tyro
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter

from scheduling.environment import SchedulingEnvironment, generate_environment, make_env

# from solvers.hetgat_solver_individual import HetGatSolverIndividual
from solvers.hetgat_solver_simultaneous import HetGatSolverSimultaneous
from models.graph_scheduler import GraphSchedulerCritic

from solvers.edf import EarliestDeadlineFirstAgent
from solvers.improved_edf import ImprovedEarliestDeadlineFirstAgent
from solvers.genetic_algorithm import GeneticAlgorithm
from solvers.milp_solver import solve_with_MILP
from training.replay_buffer import ReplayBuffer

from utils.utils import set_seed
from get_checkpoints import get_checkpoints


# create an display a boxplot of greedy, sampled and combined models in the x axis and feasible count in the y axis
import matplotlib
import matplotlib.pyplot as plt


label_map = {
    # "edf": "EDF",
    # "improved_edf": "ImpEDF",
    # "milp_solver": "MILP",
    "hetgat": "HetGAT",
    "hetgat_resnet": "HetGAT ResNet",
    "hgt": "HGT",
    "hgt_resnet": "HGT ResNet",
    "hgt_edge": "HGT Edge",
    "hgt_edge_resnet": "HGT Edge ResNet",
}

env_prefix = "paper neurips25"
# seeds = [10]
# model_name = ["hetgat"]
# models = ["hetgat"]
# problem_sets = ["data/problem_set_r10_t20_s0_f10_w25_euc_2000_uni"]
# problem_sets_prefixes = ["10r20t0s10f25w"]
# reward_model = ["makespan-atari"]


seeds = [10, 11, 12]
models = ["hgt", "hgt_resnet", "hgt_edge", "hgt_edge_resnet"]
model_name = ["hgt_simultaneous", "hgt_resnet_simultaneous", "hgt_edge_simultaneous", "hgt_edge_resnet_simultaneous"]
problem_sets = ["data/problem_set_r2_t5_s10_f30_w50_euc_2000", "data/problem_set_r5_t20_s10_f30_w50_euc_2000"]
problem_sets_prefixes = ["10r20t0s10f25w"]
reward_model = [""]
reward_model = reward_model[:1]
baselines = [] # run during sequential evaluation

key_words = ['reward-greedy-final1']

num_heads = 1
num_layers = 4

@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 10
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = False
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "Task Allocation and Scheduling with Path Planning using GNNs"
    """the wandb's project name"""
    wandb_entity: str = "core_robotics_lab"
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    save_every: int = 1
    """save the model every `save_every` iterations"""
    
    # Algorithm specific arguments
    env_id: str = "evaluation"
    """the id of the environment"""
    # env_location: str = "data/problem_set_r5_t20_s10_f30_w50_euc_2000"
    env_location: str = "data/problem_set_r10_t20_s0_f10_w25_euc_200_test"
    """the location of the environment"""
    total_timesteps: int = 10000000
    """total timesteps of the experiments"""
    num_envs: int = 8
    """the number of parallel game environments"""
    num_steps: int = 128
    """the number of steps to run in each environment per policy rollout"""
    
    # Environment specific arguments
    start_problem: int = 1
    """the starting problem number"""
    end_problem: int = 200
    """the ending problem number"""
    
    # Training specific arguments
    num_iterations: int = 120000
    """the number of iterations"""
    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    
    num_heads: int = 1
    """the number of heads in the GAT layer"""
    num_layers: int = 4
    """the number of layers in the GAT layer"""
    
    # Graph specific arguments
    model: str = 'individual'
    """the model to use (individual, critic)"""
    graph_mode: str = 'hgt_edge_resnet'
    """the mode of the graph (no_edge, edge, attention, attention_simple)"""
    critic_mode: str = 'attention'
    """the mode of the critic (no_edge, edge, attention, attention_simple)"""
    # Save Checkpoints
    save_location: str = "final_checkpoints"
    """the location to save the checkpoints"""
    model_name: str = "sample_cp/cp"
    """"""
    start_checkpoint: int = 0
    """the starting checkpoint"""
    end_checkpoint: int = 12000
    """the ending checkpoint"""
    checkpoint_steps: int = 250
    """the step size of the checkpoints"""
    
    seeds: tuple[int, ...] = (10, 11, 12)
    """the seeds to run the experiments"""
    
    initial_performance: bool = False
    """run evaluation on the initial start performance"""
    target_location: str = "final_results"
    """the location to save the final results"""
    run_mode: str = None
     
def load_model(model, path):
    if path[0] != '/': # if the path is not absolute
        path = os.path.join(parentdir, path)
    model.load_state_dict(torch.load(path))
    return model

def run_evaluation(agent, problem_id, env_location, greedy=True, model_name="hetgat"):
    print(env_location, model_name, problem_id)
    env = make_env(env_location, problem_id, 1)
    state = env.reset()[0]
    done = False
    total_reward = 0
    if model_name == "milp_solver":
        # run the solver for 5 minutes
        feasible, status, _, schedule, duration = solve_with_MILP(env, verbose=True, time_limit=2*60*60) # 10 seconds -> 60*60 = 1 hour
        print(f"Problem: {problem_id} - Feasible: {feasible} - Status: {status} - Cost: {env.get_raw_score()} - Duration: {duration}")
        if (not feasible and schedule is None):
            # generate a random schedule
            # tasks without repeat
            print("Generating Random Schedule since MILP is infeasible")
            tasks = np.random.choice(env.num_tasks, env.num_tasks, replace=False)
            agents = np.random.choice(env.num_agents, env.num_tasks, replace=True)
            schedule = list(zip(tasks, agents))
        elif len(schedule) < env.num_tasks:
            assigned_tasks = {s[0] for s in schedule}
            unassigned_tasks = np.array([i for i in range(env.num_tasks) if i not in assigned_tasks])
            # shuffle task order
            np.random.shuffle(unassigned_tasks)
            agents = np.random.choice(env.num_agents, len(unassigned_tasks), replace=True)
            schedule += list(zip(unassigned_tasks, agents))
            
        elif not feasible:
            print("Partial Schedule - ", schedule)
        env.reset()
        for i, action in enumerate(schedule):
            # print(i, action)
            state, reward, done, _ = env.step(action)
        makespan = env.get_raw_score()
        infeasible_count = env.num_infeasible
        return makespan, infeasible_count, schedule, (not feasible and schedule is None)
    
    agent.set_environment(env)
    obs, _ = env.reset()
    
    with torch.no_grad():
        schedule = agent.get_action_and_memory(obs, greedy=greedy)[0]
    for action in schedule:
        state, reward, done, _ = env.step(action)
        # total_reward += reward
    
        
    makespan = env.get_raw_score()
    infeasible_count = env.num_infeasible
    return makespan, infeasible_count, schedule, False

def get_evaluation(args):
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
            
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    set_seed(args.seed)
    # random.seed(args.seed)
    # np.random.seed(args.seed)
    # torch.manual_seed(args.seed)
    # torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    baselines = {
        # "edf": EarliestDeadlineFirstAgent(),
        # "improved_edf": ImprovedEarliestDeadlineFirstAgent(),
        # "milp_solver": None,
        # "gen_random": GeneticAlgorithm(),
        # "gen_edf": GeneticAlgorithm(EarliestDeadlineFirstAgent()),
        # "gen_random_3": GeneticAlgorithm(num_generations=3),
        # "gen_edf_3": GeneticAlgorithm(EarliestDeadlineFirstAgent(), num_generations=3),
    } # run these during sequential evaluation

    if args.run_mode is not None:
        if args.run_mode in baselines:
            baselines = {args.run_mode: baselines[args.run_mode]} # only run the selected baseline
        else:
            baselines = {} # no baseline
  
    
    evaluation_data_location = {}
    
    
    baseline_performance = {}
    
    baseline_locations = {}
    # if the baseline evaluations exist, load them
    eval_location = os.path.join(args.target_location, f"evals")
    print(f"Creating Evaluation Location: {eval_location}")
    if not os.path.exists(eval_location):
        os.makedirs(eval_location)
    if key_words is not None:
        for key in key_words:
            eval_location += f"__{key}"
        if not os.path.exists(eval_location):
            os.makedirs(eval_location)
    for baseline_name, baseline in baselines.items():
        baseline_location = os.path.join(eval_location, f"{args.exp_name}__{'_'.join(os.path.split(args.env_location))}__{args.seed}__{args.start_problem}__{baseline_name}.txt")
        
        baseline_locations[baseline_name] = baseline_location
        
        print(f"Baseline: {baseline_name} - Location: {baseline_location}")
        baseline_performance[baseline_name] = []
        if os.path.exists(baseline_location):
            with open(baseline_location, 'r') as f:
                baseline_performance[baseline_name] = [line.split(', ') for line in f if len(line.strip()) > 0]
                
    for baseline_name, baseline in baselines.items():
        baseline_length = len(baseline_performance[baseline_name])
        # clear the buffer for future writes
        baseline_performance[baseline_name] = []
        
        evaluation_data_location[baseline_name] = baseline_locations[baseline_name]
        if baseline_name not in baseline_performance:
            baseline_performance[baseline_name] = []
        for problem_id in range(args.start_problem + baseline_length, args.end_problem + 1):
            print(f"Baseline: {baseline_name} - Problem: {problem_id}")
            makespan, infeasible_count, schedule, failed = run_evaluation(baseline, problem_id, args.env_location, greedy=True, model_name=baseline_name)
    
            baseline_performance[baseline_name].append([makespan, infeasible_count, failed, problem_id])
        
            print(f"Baseline: {baseline_name} - Problem: {problem_id} - Cost: {makespan} - Infeasible: {infeasible_count} - Failed: {failed}")
            if problem_id % args.save_every == 0:
                with open(baseline_locations[baseline_name], 'a') as f:
                    f.write("\n".join([", ".join(map(str, line)) for line in baseline_performance[baseline_name]]))
                    f.write("\n")
                    baseline_performance[baseline_name] = []
                    
        # save the performance
        with open(baseline_locations[baseline_name], 'a') as f:
            f.write("\n".join([", ".join(map(str, line)) for line in baseline_performance[baseline_name]]))
            f.write("\n")
        

    models = ["hgt", "hgt_resnet", "hgt_edge", "hgt_edge_resnet"]
    model_name = ["hgt_simultaneous", "hgt_resnet_simultaneous", "hgt_edge_simultaneous", "hgt_edge_resnet_simultaneous"]

    if args.run_mode is not None:
        if args.run_mode in models:
            models = [args.run_mode] # only run the selected model
            
        else:
            models = []
        model_name = models
    # we are picking the best performing policy pre-hoc
    checkpoints = get_checkpoints(args.save_location, env_prefix, seeds, model_name, models, problem_sets, problem_sets_prefixes, reward_model, baselines, 'sac_wip_simultaneous', key_words, initial_performance=args.initial_performance, checkpoint_steps=args.checkpoint_steps, num_heads=args.num_heads, num_layers=args.num_layers)
    
    for key, checkpoint in checkpoints.items():
        print(f"Key: {key} - Checkpoint: {checkpoint}")
        if 'nc' in key:
            graph, seed, problem_size, _ = key.split(' ')
        else:
            graph_mode, seed, problem_size = key.split(' ')
        # checkpoint ends with checkpoint id in the form of XXXXX.pt
        checkpoint_id = int(checkpoint.split('__')[-1][:-3])
        
        # Load the model
        layer_data = None
        temperature = 1.
        actor = HetGatSolverSimultaneous(graph_mode, num_heads, num_layers, layer_data, temperature)
        actor = load_model(actor, checkpoint)    
    
        # env setup (Batchs + Greedy + EDF)
        envs = [make_env(args.env_location, 1, 1) for _ in range(args.num_envs + 4)]
        
        env_id = "_".join(args.env_id.split(" "))
        env_location = "_".join(args.env_location.split("/"))
        name = f"{graph_mode}__{problem_size}"
        
        
        parent_location = os.path.join(args.target_location, f"evals")
        if key_words is not None:
            for key in key_words:
                parent_location += f"__{key}"
            if not os.path.exists(parent_location):
                os.makedirs(parent_location)
        eval_location = os.path.join(parent_location, f"simultaneous_{name}__{seed}__{env_location}__{args.start_problem}__{args.end_problem}__{checkpoint_id}.txt")
        
        print(f"Creating Evaluation Location: {eval_location}")
        performance_length = 0       
        if os.path.exists(eval_location):
            performance = []
            if os.path.exists(eval_location):
                with open(eval_location, 'r') as f:
                    performance = [line.split(', ') for line in f if len(line.strip()) > 0]
            performance_length = len(performance)
        performance = []
                
        # iterate through the missing problems and evaluate the performance
        for problem_id in range(args.start_problem + performance_length, args.end_problem + 1):
            makespan, infeasible_count, schedule, failure = run_evaluation(actor, problem_id, args.env_location, greedy=True, model_name=graph_mode)
            performance.append([makespan, infeasible_count, failure, problem_id])
            # only store greedy schedule
            
            for batch_id in range(args.batch_size):
                makespan, infeasible_count, schedule, failure = run_evaluation(actor, problem_id, args.env_location, greedy=False, model_name=graph_mode)
                performance[-1].extend([makespan, infeasible_count, failure, problem_id])
            print(f"Problem: {problem_id} - {' '.join([str(x) for x in performance[-1]])}")
            
            if problem_id % args.save_every == 0:
                with open(eval_location, 'a') as f:
                    f.write("\n".join([", ".join(map(str, line)) for line in performance]))
                    f.write("\n")
                    performance = []
                    
        if len(performance) > 0:
            with open(eval_location, 'a') as f:
                f.write("\n".join([", ".join(map(str, line)) for line in performance]))
                f.write("\n")
                performance = []
                        
        if '_nc_' in eval_location:
            name = f"{graph_mode}_nc__{problem_size}"
        else:
            name = f"{graph_mode}__{problem_size}"
            
        if name not in evaluation_data_location:
            evaluation_data_location[name] = {}
        evaluation_data_location[name][seed] = eval_location
    
    return evaluation_data_location

def read_data(location, num_problems, batch_size=0):
    """Reads the data from the location and returns it as a list of lists"""
    makespan = []
    infeasible = []
    failed = []
    with open(location, 'r') as f:
        d = f.read()
        for line in d.split("\n"):
            if len(line) <= 0 or line[0] == '\n':
                continue
            d = line.split(", ")
            
            line_reward = [float(d[i*4]) for i in range(0, 1+batch_size)]
            line_infeasible = [int(d[1+i*4]) for i in range(0, 1+batch_size)]
            line_failed = [True if d[2+i*4] == "True" else False for i in range(0, 1+batch_size)]
            
            makespan.append(np.array(line_reward))
            infeasible.append(np.array(line_infeasible))
            failed.append(np.array(line_failed))
            
    return np.array(makespan[:num_problems]), np.array(infeasible[:num_problems]), np.array(failed[:num_problems])

def get_figure(data, labels, env_name, title_prefix, y_axis="Cost (Lower Better)"):

    # Font and title
    font = {'family' : 'Times New Roman',
        'weight' : 'normal',
        'size'   : 14}

    matplotlib.rc('font', **font)
    fig = plt.figure(figsize =(10, 7))
    ax = fig.add_subplot(111)

    bp = ax.boxplot(data, patch_artist=True, notch='True', vert=1)

    color_lens = len(data)
    
    cm = plt.get_cmap('gist_rainbow')
    colors = [cm((i + 1)/color_lens) if i >= 1 else cm(i/color_lens) for i in range(color_lens)]
    
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    
    # changing color and linewidth of
    # whiskers
    for whisker in bp['whiskers']:
        whisker.set(color ='#8B008B',
                    linewidth = 1.5,
                    linestyle =":")
    
    # changing color and linewidth of
    # caps
    for cap in bp['caps']:
        cap.set(color ='#8B008B',
                linewidth = 2)
    
    # changing color and linewidth of
    # medians
    for median in bp['medians']:
        median.set(color ='black',
                linewidth = 3)
    
    # changing style of fliers
    for flier in bp['fliers']:
        flier.set(marker ='D',
                color ='#e7298a',
                alpha = 0.5)
        
    # x-axis labels
    ax.set_xticklabels(labels)
    
    # plt.title(f"{title_prefix} {env_name}")
    # Removing top axes and right axes
    # ticks
    ax.get_xaxis().tick_bottom()
    ax.get_yaxis().tick_left()
    
    plt.ylabel(y_axis)
    
    fig.autofmt_xdate()
    return plt

def set_csv_data(args, evaluation_data_location, data_type="makespan"):
    import csv
    
    # save the dictionary to a file
    if args.initial_performance:
        base_location = os.path.join(args.target_location, f"{args.exp_name}__{'_'.join(args.env_location.split('/'))}_{args.end_problem}_0")
    else:
        base_location = os.path.join(args.target_location, f"{args.exp_name}__{'_'.join(args.env_location.split('/'))}_{args.end_problem}")
    
    # with open(f"{base_location}_makespan.csv", 'w', newline='') as csvfile:
    # Header Row: Method, Problem 1, Problem 2, ..., Problem N
    fieldnames = "Method," + ",".join([f"Problem {i}" for i in range(1, args.end_problem + 1)])
    with open(f"{base_location}_{data_type}_detailed.csv", 'w', newline='') as f:
        f.write(fieldnames + '\n')
    # writes all the data seedwise for each problem to a csv file
    for key, location in evaluation_data_location.items():
        if isinstance(location, dict):
            # for each seed in the location
            for seed, loc in location.items():
                ms, if_, fail_ = read_data(loc, args.end_problem)
                if data_type == 'makespan':
                    d = ms.flatten()
                elif data_type == 'infeasible':
                    d = if_.flatten()
                elif data_type == 'failed':
                    d = fail_.flatten()
                else:
                    raise ValueError(f"Unknown data type: {data_type}")
                if '__' in key:
                    key = key.split('__')[0]
                # writer.writerow({'Method': f"{key} Seed {seed}", **{f'Problem {i}': ms[i] for i in range(len(ms))}})
                # instead create a single string with all the data
                string_ms = f"{key}_{seed}" + ',' + ','.join([str(d[i]) for i in range(len(d))])
                with open(f"{base_location}_{data_type}_detailed.csv", 'a', newline='') as f:
                    f.write(string_ms + '\n')
        else:
            ms, if_, fail_ = read_data(location, args.end_problem)
            if data_type == 'makespan':
                d = ms
            elif data_type == 'infeasible':
                d = if_
            elif data_type == 'failed':
                d = fail_
            else:
                raise ValueError(f"Unknown data type: {data_type}")
            if '__' in key:
                key = key.split('__')[0]
            # writer.writerow({'Method': key, **{f'Problem {i}': ms[i] for i in range(len(ms))}})
            # instead create a single string with all the data
            string_ms = key + ',' + ','.join([str(d[i]) for i in range(len(d))])
            with open(f"{base_location}_{data_type}_detailed.csv", 'a', newline='') as f:
                f.write(string_ms + '\n')
            
def get_box_plot(args, evaluation_data_location):
    title_prefix = "Performance Comparison of Models on "
    env_name = args.env_location.split("/")[-1]
    data = []
    data_if = []
    data_fail = []
    
    ms_data = {}
    if_data = {}
    fail_data = {}
    
    labels = []
    for key, location in evaluation_data_location.items():
        # if location is a list
        if isinstance(location, dict):
            tmp_ms = []
            tmp_if = []
            tmp_fail = []
            
            batched_tmp_ms = []
            batched_tmp_if = []
            batched_tmp_fail = []
            
            
            
            for seed, loc in location.items():
                ms, if_, fail_ = read_data(loc, args.end_problem, args.batch_size)
                
                # greedy:
                greedy_ms = ms[:, 0]
                greedy_if = if_[:, 0]
                greedy_fail = fail_[:, 0]
                tmp_ms.append(greedy_ms)
                tmp_if.append(greedy_if)
                tmp_fail.append(greedy_fail)
                # batch:
                if args.batch_size > 0:
                    best_ids = np.argmax(ms, axis=1)
                    best_batch_ms = np.array([ms[i, best_ids[i]] for i in range(len(ms))])
                    best_batch_if = np.array([if_[i, best_ids[i]] for i in range(len(if_))])
                    best_batch_fail = np.array([fail_[i, best_ids[i]] for i in range(len(fail_))])
                    batched_tmp_ms.append(best_batch_ms)
                    batched_tmp_if.append(best_batch_if)
                    batched_tmp_fail.append(best_batch_fail)
                    
            # best of seeds:
            best_of_seeds_id = np.argmax(np.array(tmp_ms), axis=0)
            
            data.append(np.array([tmp_ms[i][idx] for idx, i in enumerate(best_of_seeds_id)]))
            data_if.append(np.array([tmp_if[i][idx] for idx, i in enumerate(best_of_seeds_id)]))
            data_fail.append(np.array([tmp_fail[i][idx] for idx, i in enumerate(best_of_seeds_id)]))
            # best of batch:
            if args.batch_size > 0:
                best_of_batch_id = np.argmax(np.array(batched_tmp_ms), axis=0)
                data.append(np.array([batched_tmp_ms[i][idx] for idx, i in enumerate(best_of_batch_id)]))
                data_if.append(np.array([batched_tmp_if[i][idx] for idx, i in enumerate(best_of_batch_id)]))
                data_fail.append(np.array([batched_tmp_fail[i][idx] for idx, i in enumerate(best_of_batch_id)]))
                        
        else:
            ms, if_ = read_data(location, args.end_problem)
            data.append(ms)
            data_if.append(if_)
            data_fail(fail_)
        # Generate Mean and Standard Deviation
        if args.batch_size == 0:
            indices = [-1]
            if '_nc__' in location:
                key += '_nc'
            labels.append(key)
        else:
            indices = [-2, -1]
            if '_nc__' in location:
                key += '_nc'
            labels.append(key)
            labels.append(f"{key}_batch{args.batch_size}")
        
        for index in indices:
            label = labels[index]
            ms_mean = np.mean(data[index])
            ms_std = np.std(data[index])
            if_mean = np.mean(data_if[index])
            if_std = np.std(data_if[index])
            
            fail_sum = np.sum(data_fail[index])
            fail_rate = fail_sum / len(data_fail[index])
            
            print(f"{key} Cost {' '.join([str(d) for d in data[index]])}\n Infeasible {' '.join([str(d) for d in data_if[index]])}\n Failed {' '.join([str(d) for d in data_fail[index]])}")
            ms_data[label] = (ms_mean, ms_std)
            if_data[label] = (if_mean, if_std)
            fail_data[label] = (fail_sum, len(data_fail[index]))
        
        
        for i, datum in enumerate(data):
            # save mean and standard deviation in location
            location = 'results'
            if key_words is not None and len(key_words) > 0:
                ext = ""
                
                for key in key_words:
                    ext += f"{key}_"
                location = os.path.join(location, ext)
                if not os.path.exists(location):
                    os.makedirs(location)
            if 'nc' in key:
                location = os.path.join(location, f"{args.exp_name}__{'_'.join(args.env_location.split('/'))}_{args.end_problem}_{labels[i].replace(' ', '_')}_nc.txt")
            else:
                location = os.path.join(location, f"{args.exp_name}__{'_'.join(args.env_location.split('/'))}_{args.end_problem}_{labels[i].replace(' ', '_')}.txt")
            with open(location, 'w') as f:
                f.write(f"{np.mean(datum)} +/- {np.std(datum)}")
                # f.write(f"{np.mean(ms_data[labels[key]])} +/- {np.std(ms_data[labels[key]])}")
                # f.write(f"{np.mean(if_mean[labels[key]])} +- {np.std(if_data[labels[key]])}")

        
    plt = get_figure(data, labels, env_name, title_prefix, y_axis="Cost (Lower Better)")
    plt.savefig(f"figures/{args.exp_name}__{'_'.join(args.env_location.split('/'))}_{args.end_problem}_makespan.png")
    plt.cla()
    plt = get_figure(data_if, labels, env_name, title_prefix, y_axis="Infeasible Count (Lower Better)")
    plt.savefig(f"figures/{args.exp_name}__{'_'.join(args.env_location.split('/'))}_{args.end_problem}_infeasible.png")
    
    # save the dictionary to a file
    if args.initial_performance:
        base_location = os.path.join(args.target_location, f"{args.exp_name}__{'_'.join(args.env_location.split('/'))}_{args.end_problem}_0")
    else:
        base_location = os.path.join(args.target_location, f"{args.exp_name}__{'_'.join(args.env_location.split('/'))}_{args.end_problem}")
    with open(f"{base_location}_makespan.txt", 'w') as f:
        f.write("\n".join([f"{key}: {value[0]}, {value[1]}" for key, value in ms_data.items()]))
    with open(f"{base_location}_infeasible.txt", 'w') as f:
        f.write("\n".join([f"{key}: {value[0]}, {value[1]}" for key, value in if_data.items()]))
    with open(f"{base_location}_failed.txt", 'w') as f:
        f.write("\n".join([f"{key}: {value[0]}, {value[1]}" for key, value in fail_data.items()]))
    # with open(f"{args.target_location}/{args.exp_name}__{'_'.join(args.env_location.split('/'))}_{args.end_problem}_makespan.txt", 'w') as f:
    #     f.write("\n".join([f"{key}: {value}" for key, value in ms_data.items()]))
    # with open(f"{args.target_location}/{args.exp_name}__{'_'.join(args.env_location.split('/'))}_{args.end_problem}_infeasible.txt", 'w') as f:
    #     f.write("\n".join([f"{key}: {value}" for key, value in if_data.items()]))
        
    # show plot
    # plt.show()

if __name__ == "__main__":
    args = tyro.cli(Args)
    # get the evaluation and save them to a location
    evaluation_data_location = get_evaluation(args)
    # generate box plots
    for key, item in evaluation_data_location.items():
        print(f"Key: {key}")
        if isinstance(item, dict):
            for seed, location in item.items():
                print(f"\tSeed: {seed} - Location: {location}")
        else:
            print(f"\tLocation: {item}")
    
    set_csv_data(args, evaluation_data_location, data_type="makespan")
    set_csv_data(args, evaluation_data_location, data_type="infeasible")
    
    get_box_plot(args, evaluation_data_location)
