
import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

import pprint
pp = pprint.PrettyPrinter(indent=4)

# folders = {
#     'final_results': 'evaluation',
#     'final_results_sim': 'evaluation_simultaneous',
# }

folders = 'final_results'
files = [
    'evaluation',
    'evaluation_simultaneous',
]

scale_data_set = [
    "data/problem_set_r10_t20_s0_f10_w25_euc_200_test",
    "data/problem_set_r10_t50_s0_f10_w25_euc_2000_uni",
    "data/problem_set_r20_t100_s0_f10_w25_euc_200",
    "data/problem_set_r40_t200_s0_f10_w25_euc_200"
]

num_problems = [
    200,
    200,
    30,
    10
]

scales = [
    # '10R20T',
    # '10R50T',
    # '20R100T',
    # '40R200T',
    'Small',
    'Medium',
    'Large',
    'XLarge',
]

scale_nums = [
    20,
    50,
    100,
    200
]

poly_scale=[
    10 * 20 * 20, 
    10 * 50 **2,
    20 * 100**2,
    40 * 200**2
]


task_sizes = [20, 50, 100, 200]
agent_sizes = [10, 10, 20, 40]


sensitivity_data_set = [
    "data/problem_set_r10_t20_s0_f5_w25_euc_2000",
    "data/problem_set_r10_t20_s5_f10_w25_euc_2000",
    "data/problem_set_r10_t20_s0_f10_w0_euc_2000",
    "data/problem_set_r10_t20_s0_f10_w50_euc_2000",
    "data/problem_set_r10_t20_s0_f10_w25_euc_2000_test_slow",
    "data/problem_set_r10_t20_s0_f10_w25_euc_2000_test_fast"
]

sensitivity_num_problems = [200] * 6
data_types = [
    'makespan',
    'infeasible',
    'makespan_optimality_rate',
    # 'makespan_optimality_gap'
]

data_labels = {
    'makespan': 'Reward',
    'infeasible': 'Feasible (%)',
    'makespan_optimality_rate': 'Optimality Rate (%)',
    # 'makespan_optimality_gap': 'Optimality Gap'
}

sensitivity_scales = [
    '0%S - 5%F',
    '5%S - 10%F',
    'W 0%',
    'W 50%',
    'Slow',
    'Fast'
]


order = [
'milp_solver',
'edf',
'improved_edf',
'gen_random',
'gen_edf',
'gen_random_3',
'gen_edf_3',
# 'gen_random_10',
# 'gen_edf_10',
'hetgat_10',
'hetgat_11',
'hetgat_12',
'hetgat_resnet_10',
'hetgat_resnet_11',
'hetgat_resnet_12',
'hgt_10',
'hgt_11',
'hgt_12',
'hgt_resnet_10',
'hgt_resnet_11',
'hgt_resnet_12',
'hgt_edge_10',
'hgt_edge_11',
'hgt_edge_12',
'hgt_edge_resnet_10',
'hgt_edge_resnet_11',
'hgt_edge_resnet_12',
'simultaneous_hgt_10',
'simultaneous_hgt_11',
'simultaneous_hgt_12',
'simultaneous_hgt_resnet_10',
'simultaneous_hgt_resnet_11',
'simultaneous_hgt_resnet_12',
'simultaneous_hgt_edge_10',
'simultaneous_hgt_edge_11',
'simultaneous_hgt_edge_12',
'simultaneous_hgt_edge_resnet_10',
'simultaneous_hgt_edge_resnet_11',
'simultaneous_hgt_edge_resnet_12',
]

base_models = [
'hetgat',
'hetgat_resnet',
'hgt',
'hgt_resnet',
'hgt_edge',
'hgt_edge_resnet',
'simultaneous_hgt',
'simultaneous_hgt_resnet',
'simultaneous_hgt_edge',
'simultaneous_hgt_edge_resnet',
# 'simultaneous_hgt_batch_8',
# 'simultaneous_hgt_edge_batch_8',
# 'simultaneous_hgt_edge_resnet_batch_8',
]

label_keys = {
'edf': "EDF",
'improved_edf': "CA-EDF",
'milp_solver': "MILP Solver",
'gen_random': "Gen-Random 1",
"gen_edf": "Gen-EDF 1",
'gen_random_3': "Gen-Random 3",
'gen_edf_3': "Gen-EDF 3",
# 'gen_random_10': "Gen-Random 10",
# 'gen_edf_10': "Gen-EDF 10",
'hetgat_10': "HetGAT-10",
'hetgat_11': "HetGAT-11",
'hetgat_12': "HetGAT-12",
'hetgat_resnet_10': "Res-HetGAT-10",
'hetgat_resnet_11': "Res-HetGAT-11",
'hetgat_resnet_12': "Res-HetGAT-12",
'hgt_10': "Seq-TARGETNET\\ER-10",
'hgt_11': "Seq-TARGETNET\\ER-11",
'hgt_12': "Seq-TARGETNET\\ER-12",
'hgt_resnet_10': "Seq-TARGETNET\\E-10",
'hgt_resnet_11': "Seq-TARGETNET\\E-11",
'hgt_resnet_12': "Seq-TARGETNET\\E-12",
'hgt_edge_10': "Seq-TARGETNET\\R-10",
'hgt_edge_11': "Seq-TARGETNET\\R-11",
'hgt_edge_12': "Seq-TARGETNET\\R-12",
'hgt_edge_resnet_10': "Seq-TARGETNET-10",
'hgt_edge_resnet_11': "Seq-TARGETNET-11",
'hgt_edge_resnet_12': "Seq-TARGETNET-12",
'simultaneous_hgt_10': "TARGETNET\\ER-10",
'simultaneous_hgt_11': "TARGETNET\\ER-11",
'simultaneous_hgt_12': "TARGETNET\\ER-12",
'simultaneous_hgt_resnet_10': "TARGETNET\\E-10",
'simultaneous_hgt_resnet_11': "TARGETNET\\E-11",
'simultaneous_hgt_resnet_12': "TARGETNET\\E-12",
'simultaneous_hgt_edge_10': "TARGETNET\\R-10",
'simultaneous_hgt_edge_11': "TARGETNET\\R-11",
'simultaneous_hgt_edge_12': "TARGETNET\\R-12",
'simultaneous_hgt_edge_resnet_10': "TARGETNET (Ours)-10",
'simultaneous_hgt_edge_resnet_11': "TARGETNET (Ours)-11",
'simultaneous_hgt_edge_resnet_12': "TARGETNET (Ours)-12",
# 'simultaneous_hgt_batch_8': "Sim-HGT-8",
# 'simultaneous_hgt_edge_batch_8': "Sim-HGT-Edge-8",
# 'simultaneous_hgt_edge_resnet_batch_8': "Sim-Res-HGT-Edge-8",
}

seed_map = {
    "EDF": ['edf'],
    "CA-EDF": ['improved_edf'],
    "MILP Solver": ['milp_solver'],
    "Gen-Random 1": ['gen_random'],
    "Gen-EDF 1": ['gen_edf'],
    "Gen-Random 3": ['gen_random_3'],
    "Gen-EDF 3": ['gen_edf_3'],
    "HetGAT": ['hetgat_10', 'hetgat_11', 'hetgat_12'],
    "Res-HetGAT": ['hetgat_resnet_10', 'hetgat_resnet_11', 'hetgat_resnet_12'],
    "Seq-TARGETNET\\ER": ['hgt_10', 'hgt_11', 'hgt_12'],
    "Seq-TARGETNET\\E": ['hgt_resnet_10', 'hgt_resnet_11', 'hgt_resnet_12'],
    "Seq-TARGETNET\\R": ['hgt_edge_10', 'hgt_edge_11', 'hgt_edge_12'],
    "Seq-TARGETNET": ['hgt_edge_resnet_10', 'hgt_edge_resnet_11', 'hgt_edge_resnet_12'],
    "TARGETNET\\ER": ['simultaneous_hgt_10', 'simultaneous_hgt_11', 'simultaneous_hgt_12'],
    "TARGETNET\\E": ['simultaneous_hgt_resnet_10', 'simultaneous_hgt_resnet_11', 'simultaneous_hgt_resnet_12'],
    "TARGETNET\\R": ['simultaneous_hgt_edge_10', 'simultaneous_hgt_edge_11', 'simultaneous_hgt_edge_12'],
    "TARGETNET (Ours)": ['simultaneous_hgt_edge_resnet_10', 'simultaneous_hgt_edge_resnet_11', 'simultaneous_hgt_edge_resnet_12'],
}

def get_data():
    
    ret = {}
    for data_set, title, sizes, scale in zip([scale_data_set, sensitivity_data_set], ["Scale", "Sensitivity"], [num_problems, sensitivity_num_problems], [scales, sensitivity_scales]):
        ret[title] = {}
        for data_type in data_types: # makespan, infeasible...
            ret[title][data_type] = {}
            for i, (directory, size, problem_scale) in enumerate(zip(data_set, sizes, scale)): # scale
                ret[title][data_type][problem_scale] = {}
                for folder, prefix in zip([folders] * len(files), files): # evaluation and evaluation_simultaneous
                    file_name = f"{prefix}__{'_'.join(directory.split('/'))}"
                    file_path = os.path.join(folder, file_name)
                    
                    print(file_path)
                    data_file = f"{file_path}_{size}_seedwise_{data_type}.txt"
                    # read file
                    with open(data_file, 'r') as f:
                        
                        lines = f.readlines()
                        if len(lines) == 0:
                            print(f"File {data_file} is empty")
                            continue
                        for line in lines:    
                            # print(line)
                            if line.startswith('#') or line == '\n':
                                continue
                            key, data = line.strip().split(':')
                            if '__10r20t0s10f25w' in key:
                                # remove the '__10r20t0s10f25w' from the key
                                key = key.replace('__10r20t0s10f25w', '')
                            if key not in label_keys:
                                print(f"Key {key} not in label_keys")
                                continue
                            mean, standard_deviation = data.split(',')
                            mean = float(mean)
                            standard_deviation = float(standard_deviation)
                            
                            if 'infeasible' in data_type:
                                if 'Scale' in title:
                                    mean = (1.0 - mean / scale_nums[i]) * 100
                                    standard_deviation = standard_deviation / scale_nums[i] * 100
                                else:
                                    mean = (1.0 - mean / 20) * 100
                                    standard_deviation = standard_deviation / 20 * 100
                            if 'optimality_rate' in data_type:
                                mean = mean * 100
                                standard_deviation = standard_deviation * 100
                            # print(f"{key}: {mean} ± {standard_deviation}")
                            ret[title][data_type][problem_scale][key] = [mean, standard_deviation]
                            
          
    # print return with pretty print
    # pp.pprint(ret)
    
    return ret


import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

global_handles = []
global_labels = []

def make_bar_plots(data, i, title='Makespan vs Problem Set', xlabel='Problem Set', ylabel_name='Makespan', log=False, scale_labels=None, log_scale=False, normalized=False):
    
    # pp.pprint(data)
    
    x_axis_labels = [scales, sensitivity_scales][i]
    # print(x_axis_labels, i, data.keys())
    # print('--' * 20)
    # print(data[x_axis_labels[0]].keys())
    # print(data[scales[0]].keys() if i == 0 else data[sensitivity_scales[0]].keys())
    labels = data[x_axis_labels[0]].keys() # This is wrong, use data
    # labels = data[scales[0]].keys() if i == 0 else data[sensitivity_scales[0]].keys()
    # colors = plt.cm.rainbow(np.linspace(0, 1, len(labels)))
    
    
    # colors20 = plt.colormaps['tab20'].colors
    # colors20b = plt.colormaps['tab20b'].colors
    # # remove indices 1, 4,, 9, 15
    # colors = colors20[:1] + colors20[2:4] + colors20b[4:8] + colors20b[9:14] + colors20b[17:19] + colors20[6:7]
    
    # # colors = colors20[0, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 16, 17, 19]
    # colors = colors20[18:19] + colors20[2:8] + colors20[10:15] + colors20[16:18] + colors20[0:1]
    
    # use tab10, add texture
    colors = plt.colormaps['tab10'].colors
    
    color_indices = [0] + [1]*2 + [2]*4 + [4]*2*3 + [9]*4*3 + [3]*4*3
    color_textures = [None] + ['/', None] + ['/', '\\', 'o', None] + \
                        ['\\', '\\', '\\', None, None, None] + \
                        ['o', 'o', 'o', '/', '/', '/', '\\', '\\', '\\', None, None, None] + \
                        ['o', 'o', 'o', '/', '/', '/', '\\', '\\', '\\', None, None, None]
    # color_textures = [None, '/', None, '/', '\\', 'o', None, None, '\\', '/', '\\', None, '/', '\\', None]
    colors = [colors[i] for i in color_indices]
    
    # increase contrast by spllitting the colors into two sets and alternating them
    # print(len(colors))
    # color_first= colors[:len(labels)//2+1].copy()
    # color_second = colors[len(labels)//2+1:].copy()
    # colors = []
    # print(len(color_first), len(color_second))
    
    # i = 0
    # while len(colors)< len(labels):
    #     if i < len(color_first):
    #         colors.append(color_first[i])
    #     if i < len(color_second):
    #         colors.append(color_second[i])
    #     i += 1
    #     print(i, len(labels), len(colors), len(color_first), len(color_second))
    if i == 0:
        plt.figure(figsize=(30, 15))
    else:
        plt.figure(figsize=(40, 15))
    if log: # log scale
        plt.yscale('log')
        # plt.ylim(1e-2, 1e2)
    # change font to be bigger
    plt.rcParams.update({'font.size': 38})
    
    width = 0.02
    linewidth = width * 0.9
    
    label_ticks = [[], []]
    for k, label in enumerate(order):
        # if normalized and label in ['milp_solver']:
            # continue
        for j, scale in enumerate(x_axis_labels):
            if label not in data[scale].keys():
                continue
            mean, std = data[scale][label]
            label_key = label_keys[label]
            # print(f"{label_key}: {mean} ± {std}")
            if color_textures[k] is not None:
                plt.bar(j + k * width, mean, label=label_key, color=colors[k], hatch=color_textures[k], width=linewidth)
            else:
                plt.bar(j + k * width, mean, label=label_key, color=colors[k], width=linewidth)
            # y_max = min(1.0, means[j] + stds[j])
            # y_min = max(0.0, means[j] - stds[j])
            y_max = mean + std
            y_min = mean - std
            # if infeasible limit y_max to 100
            if 'infeasible' in ylabel_name:
                y_max = min(100.0, y_max)
                y_min = max(0.0, y_min)
            plt.errorbar(j + k * width, mean, yerr=[[mean - y_min], [y_max - mean]], color='k', lw=2, capsize=5, capthick=2)
            
            # plt.text(j + k * width, y_max + 0.02, label_key, ha='center', va='bottom', fontsize=8, rotation=90)
            # x-tick the labels at the bottom center of the bar
            # ticks for each label beneath the bars
            label_ticks[0].append(j + k * width)
            label_ticks[1].append(label_key)
              
    # dashed line on milp_solver
    if normalized and 'milp_solver' in order:
        plt.axhline(y=100.0, color='k', linestyle='--', linewidth=2)
    # elif 'infeasible' in ylabel_name:
    #     plt.axhline(y=100.0, color='k', linestyle='--', linewidth=2)
    # ylabel
    # pretty print data
    # pp.pprint(data)
    # x-axis labels are the scales from the x_axis_labels, slightly below the bars to give space for the data type labels
    # plt.xticks(np.arange(len(x_axis_labels)) + width * (len(labels)) / 2, x_axis_labels, rotation=45)
    # if i == 0:
    
    ## Uncomment this for specific type in text form on x-axis
    # plt.xticks(label_ticks[0], label_ticks[1], rotation=90, font={'size': 18})
    plt.xticks([], [])
    # Add the scales beneath the xticks
    if x_axis_labels is not None:
        # print(f"x_axis_labels: {x_axis_labels}")
        
        num_labels = len(x_axis_labels)
        
        step_size = 1.0 / num_labels
        half_step_size = step_size / 2.0
        # use text to add the scale labels beneath the xticks
        for j, scale in enumerate(x_axis_labels):
            # plt.text(half_step_size + j * step_size, -0.35, scale, ha='center', va='top', fontsize=24, transform=plt.gca().transAxes)
            index_of_scale = j % len(scales)
            plt.text(half_step_size + j * step_size, -0.01, scale, ha='center', va='top', fontsize=38, transform=plt.gca().transAxes)
            plt.text(half_step_size + j * step_size, -0.07, ['10 Agents-20 Tasks', '10 Agents-50 Tasks', '20 Agents-100 Tasks', '40 Agents-200 Tasks'][index_of_scale], ha='center', va='top', fontsize=34, transform=plt.gca().transAxes)
    if ylabel_name in data_labels:
        plt.ylabel(data_labels[ylabel_name], fontsize=38)
    else:
        plt.ylabel(ylabel_name, fontsize=38)
    # set yticks to be 40pt
    plt.yticks(fontsize=38)
    handles, labels = plt.gca().get_legend_handles_labels()
    # print(handles)
    # print(labels)
    # remove duplicates by converting to dict and back to list
    # update global handles and labels
    global global_handles, global_labels
    if len(global_handles) < len(handles):
        global_handles = handles
        global_labels = labels
    
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc='upper left', bbox_to_anchor=(1, 1.05))
    return plt

def make_combined_plots(data, i, title='Makespan vs Problem Set', xlabel='Problem Set', ylabel_name='Makespan', log=False, scale_labels=None, log_scale=False, normalized=False, key='mean'):
    """Create combined plots for the given data.
    key: [mean, median]
    
    For each data_type with multiple seeds (10, 11, 12), create a combined plot showing the mean/median across seeds.
    """
    
    
    processed_data = {}
    for model, seed_names in seed_map.items():
        processed_data[model] = {}
        for scale, scale_data in data.items():
            processed_data[model][scale] = {}
            means = []
            stds = []
            for seed_name in seed_names:
                if seed_name in scale_data:
                    mean, std = scale_data[seed_name]
                    means.append(mean)
                    stds.append(std)
                    
            if len(means) == 1:
                processed_data[model][scale]['mean'] = means[0]
                processed_data[model][scale]['std'] = stds[0]
            elif len(means) > 1:
                if key == 'mean':
                    processed_data[model][scale]['mean'] = np.mean(means)
                    processed_data[model][scale]['std'] = np.std(means)
                elif key == 'median':
                    processed_data[model][scale]['mean'] = np.median(means)
                    processed_data[model][scale]['std'] = np.std(means)
                elif key == 'max':
                    max_index = np.argmax(means)
                    processed_data[model][scale]['mean'] = np.max(means)
                    processed_data[model][scale]['std'] = stds[max_index]
                else:
                    raise ValueError(f"Invalid key: {key}")
            else:
                processed_data[model][scale]['mean'] = None
                processed_data[model][scale]['std'] = None
    
    # pp.pprint(processed_data)
    
    combined_order = [
    'milp_solver',
    'edf',
    'improved_edf',
    'gen_random',
    'gen_edf',
    'gen_random_3',
    'gen_edf_3',
    # 'gen_random_10',
    # 'gen_edf_10',
    'hetgat',
    'hetgat_resnet',
    'hgt',
    'hgt_resnet',
    'hgt_edge',
    'hgt_edge_resnet',
    'simultaneous_hgt',
    'simultaneous_hgt_resnet',
    'simultaneous_hgt_edge',
    'simultaneous_hgt_edge_resnet',
    # 'simultaneous_hgt_batch_8',
    # 'simultaneous_hgt_edge_batch_8',
    # 'simultaneous_hgt_edge_resnet_batch_8',
    ]

    combined_label_keys = {
    'edf': "EDF",
    'improved_edf': "CA-EDF",
    'milp_solver': "MILP Solver",
    'gen_random': "Gen-Random 1",
    "gen_edf": "Gen-EDF 1",
    'gen_random_3': "Gen-Random 3",
    'gen_edf_3': "Gen-EDF 3",
    # 'gen_random_10': "Gen-Random 10",
    # 'gen_edf_10': "Gen-EDF 10",
    'hetgat': "HetGAT",
    'hetgat_resnet': "Res-HetGAT",
    'hgt': "Seq-TARGETNET\\ER",
    'hgt_resnet': "Seq-TARGETNET\\E",
    'hgt_edge': "Seq-TARGETNET\\R",
    'hgt_edge_resnet': "Seq-TARGETNET",
    'simultaneous_hgt': "TARGETNET\\ER",
    'simultaneous_hgt_resnet': "TARGETNET\\E",
    'simultaneous_hgt_edge': "TARGETNET\\R",
    'simultaneous_hgt_edge_resnet': "TARGETNET (Ours)",
    # 'simultaneous_hgt_batch_8': "Sim-HGT-8",
    # 'simultaneous_hgt_edge_batch_8': "Sim-HGT-Edge-8",
    # 'simultaneous_hgt_edge_resnet_batch_8': "Sim-Res-HGT-Edge-8",
    }

    x_axis_labels = [scales, sensitivity_scales][i]
    # print(x_axis_labels, i, data.keys())
    # print('--' * 20)
    # print(data[x_axis_labels[0]].keys())
    # print(data[scales[0]].keys() if i == 0 else data[sensitivity_scales[0]].keys())
    
    # colors20 = plt.colormaps['tab20'].colors
    # colors20b = plt.colormaps['tab20b'].colors
    # # remove indices 1, 4,, 9, 15
    # colors = colors20[:1] + colors20[2:4] + colors20b[4:8] + colors20b[9:14] + colors20b[17:19] + colors20[6:7]
    
    # # colors = colors20[0, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 16, 17, 19]
    # colors = colors20[18:19] + colors20[2:8] + colors20[10:15] + colors20[16:18] + colors20[0:1]
    
    # use tab10, add texture
    colors = plt.colormaps['tab10'].colors
    
    color_indices = [ 0,     1,   1,    2,   2,    2,   2,   4,     4,     9,   9,   9,    9,    3,   3,   3,   3]
    color_textures = [None, '/', None, '/', '\\', 'o', None, '\\', None,  'o', '/', '\\', None, 'o', '/', '\\', None]
    colors = [colors[i] for i in color_indices]
    
    # increase contrast by spllitting the colors into two sets and alternating them
    # print(len(colors))
    # color_first= colors[:len(labels)//2+1].copy()
    # color_second = colors[len(labels)//2+1:].copy()
    # colors = []
    # print(len(color_first), len(color_second))
    
    # i = 0
    # while len(colors)< len(labels):
    #     if i < len(color_first):
    #         colors.append(color_first[i])
    #     if i < len(color_second):
    #         colors.append(color_second[i])
    #     i += 1
    #     print(i, len(labels), len(colors), len(color_first), len(color_second))
    if i == 0:
        plt.figure(figsize=(30, 15))
    else:
        plt.figure(figsize=(40, 15))
    if log: # log scale
        plt.yscale('log')
        # plt.ylim(1e-2, 1e2)
    # change font to be bigger
    plt.rcParams.update({'font.size': 38})
    
    width = 0.05
    linewidth = width * 0.9
    
    label_ticks = [[], []]
    for k, label in enumerate(combined_order):
        # if normalized and label in ['milp_solver']:
            # continue
        for j, scale in enumerate(x_axis_labels):
            if combined_label_keys[label] not in processed_data.keys():
                continue
            mean, std = processed_data[combined_label_keys[label]][scale]['mean'], processed_data[combined_label_keys[label]][scale]['std']
            label_key = combined_label_keys[label]
            # print(f"{label_key}: {mean} ± {std}")
            if color_textures[k] is not None:
                plt.bar(j + k * width, mean, label=label_key, color=colors[k], hatch=color_textures[k], width=linewidth)
            else:
                plt.bar(j + k * width, mean, label=label_key, color=colors[k], width=linewidth)
            # y_max = min(1.0, means[j] + stds[j])
            # y_min = max(0.0, means[j] - stds[j])
            y_max = mean + std
            y_min = mean - std
            # if infeasible limit y_max to 100
            if 'infeasible' in ylabel_name:
                y_max = min(100.0, y_max)
                y_min = max(0.0, y_min)
            plt.errorbar(j + k * width, mean, yerr=[[mean - y_min], [y_max - mean]], color='k', lw=2, capsize=5, capthick=2)
            
            # plt.text(j + k * width, y_max + 0.02, label_key, ha='center', va='bottom', fontsize=8, rotation=90)
            # x-tick the labels at the bottom center of the bar
            # ticks for each label beneath the bars
            label_ticks[0].append(j + k * width)
            label_ticks[1].append(label_key)
              
    # dashed line on milp_solver
    if normalized and 'milp_solver' in order:
        plt.axhline(y=100.0, color='k', linestyle='--', linewidth=2)
    # elif 'infeasible' in ylabel_name:
    #     plt.axhline(y=100.0, color='k', linestyle='--', linewidth=2)
    # ylabel
    # pretty print data
    # pp.pprint(data)
    # x-axis labels are the scales from the x_axis_labels, slightly below the bars to give space for the data type labels
    # plt.xticks(np.arange(len(x_axis_labels)) + width * (len(labels)) / 2, x_axis_labels, rotation=45)
    # if i == 0:
    
    ## Uncomment this for specific type in text form on x-axis
    # plt.xticks(label_ticks[0], label_ticks[1], rotation=90, font={'size': 18})
    plt.xticks([], [])
    # Add the scales beneath the xticks
    if x_axis_labels is not None:
        print(f"x_axis_labels: {x_axis_labels}")
        
        num_labels = len(x_axis_labels)
        
        step_size = 1.0 / num_labels
        half_step_size = step_size / 2.0
        # use text to add the scale labels beneath the xticks
        for j, scale in enumerate(x_axis_labels):
            # plt.text(half_step_size + j * step_size, -0.35, scale, ha='center', va='top', fontsize=24, transform=plt.gca().transAxes)
            index_of_scale = j % len(scales)
            plt.text(half_step_size + j * step_size, -0.01, scale, ha='center', va='top', fontsize=48, transform=plt.gca().transAxes)
            subtitles = ['10 Agents-20 Tasks', '10 Agents-50 Tasks', '20 Agents-100 Tasks', '40 Agents-200 Tasks']
            subtitle = subtitles[index_of_scale].split('-')
            plt.text(half_step_size + j * step_size, -0.11, subtitle[0], ha='center', va='top', fontsize=48, transform=plt.gca().transAxes)
            plt.text(half_step_size + j * step_size, -0.21, subtitle[1], ha='center', va='top', fontsize=48, transform=plt.gca().transAxes)
    if ylabel_name in data_labels:
        plt.ylabel(data_labels[ylabel_name], fontsize=48)
    else:
        plt.ylabel(ylabel_name, fontsize=48)
    # set yticks to be 40pt
    plt.yticks(fontsize=38)
    handles, labels = plt.gca().get_legend_handles_labels()
    # print(handles)
    # print(labels)
    # remove duplicates by converting to dict and back to list
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc='upper left', bbox_to_anchor=(1, 1))
    return plt

import pandas as pd
def get_full_data():
        
    ret = {}
    for data_set, title, sizes, scale in zip([scale_data_set, sensitivity_data_set], ["Scale", "Sensitivity"], [num_problems, sensitivity_num_problems], [scales, sensitivity_scales]):
        if title not in ret:
            ret[title] = {}
        for data_type in data_types: # makespan, infeasible...
            if data_type not in ret[title]:
                ret[title][data_type] = {}
            for i, (directory, size, problem_scale) in enumerate(zip(data_set, sizes, scale)): # scale
                if problem_scale not in ret[title][data_type]:
                    ret[title][data_type][problem_scale] = {}
                for folder, prefix in zip([folders] * len(files), files): # evaluation and evaluation_simultaneous
                    file_name = f"{prefix}__{'_'.join(directory.split('/'))}"
                    file_path = os.path.join(folder, file_name)
                    
                    # print(file_path)
                    data_file = f"{file_path}_{size}_{data_type}_detailed.csv"
                    if os.path.exists(data_file):
                        df = pd.read_csv(data_file)
                        # first row is the header
                        # first column is the index keys for the models and ignored
                        # remaining columns are the the model: [performance for each problem instance]
                        for index, row in df.iterrows():
                            key = row[0]
                            values = row[1:].tolist()
                            if 'simultaneous' in prefix:
                                key = f"simultaneous_{key}"
                            if data_type == 'infeasible':
                                if 'Scale' in title:
                                    values = [(1.0 - v / scale_nums[i]) * 100 for v in values]
                                else:
                                    values = [(1.0 - v / 20) * 100 for v in values]
                            ret[title][data_type][problem_scale][key] = values
                    else:
                        # print(f"Data file not found: {data_file}")
                        pass
    for data_set, title, sizes, scale in zip([scale_data_set, sensitivity_data_set], ["Scale", "Sensitivity"], [num_problems, sensitivity_num_problems], [scales, sensitivity_scales]):
        for data_type in ['makespan_optimality_rate']:
            for i, (directory, size, problem_scale) in enumerate(zip(data_set, sizes, scale)): # scale
                # ret[title][data_type][problem_scale] = {}
                milp_data = np.array(ret[title]['makespan'][problem_scale]['milp_solver'])
                for model in ret[title]['makespan'][problem_scale].keys():
                    d = np.array(ret[title]['makespan'][problem_scale][model])
                    if data_type == 'makespan_optimality_rate':
                        # percentage optimal per problem
                        # print(f"Calculating optimality rate for {model} at {problem_scale} in {title}")
                        rate = d/milp_data * 100.0
                    elif data_type == 'makespan_optimality_gap':
                        rate = (d - milp_data)/milp_data * 100.0
                    ret[title][data_type][problem_scale][model] = rate.tolist()
                    # ret[title][data_type][problem_scale][model] = 
    return ret

def make_combined_box_plots(data, i, figure_name = "Scale", title='Makespan vs Problem Set', xlabel='Problem Set', ylabel_name='Makespan', log=False, scale_labels=None, log_scale=False, normalized=False, key='mean'):
    """Create combined plots for the given data.
    key: [mean, median]
    
    For each data_type with multiple seeds (10, 11, 12), create a combined plot showing the mean/median across seeds.
    """
    data_presentation_key = key
    detailed_data = get_full_data()
    
    processed_data = {}
    for model, seed_names in seed_map.items():
        processed_data[model] = {}
        for scale, scale_data in detailed_data[figure_name][ylabel_name.lower()].items():
            processed_data[model][scale] = []
            for seed_name in seed_names:
                if seed_name in scale_data:
                    data = scale_data[seed_name]
                    processed_data[model][scale].extend(data)
            else:
                pass

    # pp.pprint(processed_data)
    
    combined_order = [
    'milp_solver',
    'edf',
    'improved_edf',
    'gen_random',
    'gen_edf',
    'gen_random_3',
    'gen_edf_3',
    # 'gen_random_10',
    # 'gen_edf_10',
    'hetgat',
    'hetgat_resnet',
    'hgt',
    'hgt_resnet',
    'hgt_edge',
    'hgt_edge_resnet',
    'simultaneous_hgt',
    'simultaneous_hgt_resnet',
    'simultaneous_hgt_edge',
    'simultaneous_hgt_edge_resnet',
    # 'simultaneous_hgt_batch_8',
    # 'simultaneous_hgt_edge_batch_8',
    # 'simultaneous_hgt_edge_resnet_batch_8',
    ]
    
    non_learning_methods = {
    'milp_solver',
    'edf',
    'improved_edf',
    'gen_random',
    'gen_edf',
    'gen_random_3',
    'gen_edf_3',
    # 'gen_random_10',
    # 'gen_edf_10',
    }

    combined_label_keys = {
    # 'milp_solver': "MILP Solver",
    'edf': "EDF",
    'improved_edf': "CA-EDF",
    'gen_random': "Gen-Random 1",
    "gen_edf": "Gen-EDF 1",
    'gen_random_3': "Gen-Random 3",
    'gen_edf_3': "Gen-EDF 3",
    # 'gen_random_10': "Gen-Random 10",
    # 'gen_edf_10': "Gen-EDF 10",
    'hetgat': "HetGAT",
    'hetgat_resnet': "Res-HetGAT",
    'hgt': "Seq-TARGETNET\\ER",
    'hgt_resnet': "Seq-TARGETNET\\E",
    'hgt_edge': "Seq-TARGETNET\\R",
    'hgt_edge_resnet': "Seq-TARGETNET",
    'simultaneous_hgt': "TARGETNET\\ER",
    'simultaneous_hgt_resnet': "TARGETNET\\E",
    'simultaneous_hgt_edge': "TARGETNET\\R",
    'simultaneous_hgt_edge_resnet': "TARGETNET (Ours)",
    # 'simultaneous_hgt_batch_8': "Sim-HGT-8",
    # 'simultaneous_hgt_edge_batch_8': "Sim-HGT-Edge-8",
    # 'simultaneous_hgt_edge_resnet_batch_8': "Sim-Res-HGT-Edge-8",
    }

    x_axis_labels = [scales, sensitivity_scales][i]
    # print(x_axis_labels, i, data.keys())
    # print('--' * 20)
    # print(data[x_axis_labels[0]].keys())
    # print(data[scales[0]].keys() if i == 0 else data[sensitivity_scales[0]].keys())
    
    # colors20 = plt.colormaps['tab20'].colors
    # colors20b = plt.colormaps['tab20b'].colors
    # # remove indices 1, 4,, 9, 15
    # colors = colors20[:1] + colors20[2:4] + colors20b[4:8] + colors20b[9:14] + colors20b[17:19] + colors20[6:7]
    
    # # colors = colors20[0, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 16, 17, 19]
    # colors = colors20[18:19] + colors20[2:8] + colors20[10:15] + colors20[16:18] + colors20[0:1]
    
    # use tab10, add texture
    colors = plt.colormaps['tab10'].colors
    
    # color_indices = [  4,     4,     9,   9,   9,    9,    3,   3,   3,   3]
    # color_textures = ['\\', None,  'o', '/', '\\', None, 'o', '/', '\\', None]
    # colors = [colors[i] for i in color_indices]
    color_indices = [ 0,     1,   1,    2,   2,    2,   2,    4,    4,     9,   9,   9,    9,    3,   3,   3,   3]
    color_textures = [None, '/', None, '/', '\\', 'o', None, '\\', None , 'o', '/', '\\', None, 'o', '/', '\\', None]
    colors = [colors[i] for i in color_indices]
    
    
    # increase contrast by spllitting the colors into two sets and alternating them
    # print(len(colors))
    # color_first= colors[:len(labels)//2+1].copy()
    # color_second = colors[len(labels)//2+1:].copy()
    # colors = []
    # print(len(color_first), len(color_second))
    
    # i = 0
    # while len(colors)< len(labels):
    #     if i < len(color_first):
    #         colors.append(color_first[i])
    #     if i < len(color_second):
    #         colors.append(color_second[i])
    #     i += 1
    #     print(i, len(labels), len(colors), len(color_first), len(color_second))
    if i == 0:
        plt.figure(figsize=(30, 15))
    else:
        plt.figure(figsize=(40, 15))
    if log: # log scale
        plt.yscale('log')
        # plt.ylim(1e-2, 1e2)
    # change font to be bigger
    plt.rcParams.update({'font.size': 38})
    
    width = 0.05
    linewidth = width * 0.9
    
    label_ticks = [[], []]
    for k, label in enumerate(combined_order):
        # if normalized and label in ['milp_solver']:
            # continue
        for j, scale in enumerate(x_axis_labels):
            if label not in combined_label_keys or combined_label_keys[label] not in processed_data.keys():
                continue
            # we are going to make a box plot instead of a bar plot using the 3 seeds
            if scale not in processed_data[combined_label_keys[label]]:
                continue
            data_to_plot = processed_data[combined_label_keys[label]][scale]
            if len(data_to_plot) == 0:
                continue
            box = plt.boxplot(data_to_plot, positions=[j + k * width], widths=linewidth, patch_artist=True, showfliers=False, manage_ticks=False, boxprops=dict(facecolor=colors[k], color='k', linewidth=2), medianprops=dict(color='k', linewidth=4), whiskerprops=dict(color='k', linewidth=2), capprops=dict(color='k', linewidth=2), notch=True)
            # make the mark on the mean thicker, since it is hard to see on the box plot if std is small
            for bp in box['boxes']:
                bp.set(hatch=color_textures[k])
            label_key = combined_label_keys[label]
            # # print(f"{label_key}: {mean} ± {std}")
            # if color_textures[k] is not None:
            #     plt.bar(j + k * width, mean, label=label_key, color=colors[k], hatch=color_textures[k], width=linewidth)
            # else:
            #     plt.bar(j + k * width, mean, label=label_key, color=colors[k], width=linewidth)
            # # y_max = min(1.0, means[j] + stds[j])
            # # y_min = max(0.0, means[j] - stds[j])
            # y_max = mean + std
            # y_min = mean - std
            # if infeasible limit y_max to 100
            # if 'infeasible' in ylabel_name:
            #     y_max = min(100.0, y_max)
            #     y_min = max(0.0, y_min)
            # plt.errorbar(j + k * width, mean, yerr=[[mean - y_min], [y_max - mean]], color='k', lw=2, capsize=5, capthick=2)
            
            # plt.text(j + k * width, y_max + 0.02, label_key, ha='center', va='bottom', fontsize=8, rotation=90)
            # x-tick the labels at the bottom center of the bar
            # ticks for each label beneath the bars
            label_ticks[0].append(j + k * width)
            label_ticks[1].append(label_key)
              
    # dashed line on milp_solver
    if normalized and 'milp_solver' in order:
        plt.axhline(y=100.0, color='k', linestyle='--', linewidth=2)
    # elif 'infeasible' in ylabel_name:
    #     plt.axhline(y=100.0, color='k', linestyle='--', linewidth=2)
    # ylabel
    # pretty print data
    # pp.pprint(data)
    # x-axis labels are the scales from the x_axis_labels, slightly below the bars to give space for the data type labels
    # plt.xticks(np.arange(len(x_axis_labels)) + width * (len(labels)) / 2, x_axis_labels, rotation=45)
    # if i == 0:
    
    ## Uncomment this for specific type in text form on x-axis
    # plt.xticks(label_ticks[0], label_ticks[1], rotation=90, font={'size': 18})
    plt.xticks([], [])
    # Add the scales beneath the xticks
    if x_axis_labels is not None:
        print(f"x_axis_labels: {x_axis_labels}")
        
        num_labels = len(x_axis_labels)
        
        step_size = 1.0 / num_labels
        half_step_size = step_size / 2.0
        # use text to add the scale labels beneath the xticks
        if figure_name == "Scale":
            for j, scale in enumerate(x_axis_labels):
                # plt.text(half_step_size + j * step_size, -0.35, scale, ha='center', va='top', fontsize=24, transform=plt.gca().transAxes)
                index_of_scale = j % len(scales)
                
                plt.text(half_step_size + j * step_size, -0.01, scale, ha='center', va='top', fontsize=48, transform=plt.gca().transAxes)
                subtitles = ['10 Agents-20 Tasks', '10 Agents-50 Tasks', '20 Agents-100 Tasks', '40 Agents-200 Tasks']
                subtitle = subtitles[index_of_scale].split('-')
                plt.text(half_step_size + j * step_size, -0.08, subtitle[0], ha='center', va='top', fontsize=48, transform=plt.gca().transAxes)
                plt.text(half_step_size + j * step_size, -0.15, subtitle[1], ha='center', va='top', fontsize=48, transform=plt.gca().transAxes)
        elif figure_name == "Sensitivity":
            for j, scale in enumerate(x_axis_labels):
                # plt.text(half_step_size + j * step_size, -0.35, scale, ha='center', va='top', fontsize=24, transform=plt.gca().transAxes)
                index_of_scale = j % len(sensitivity_scales)
                plt.text(half_step_size + j * step_size, -0.01, scale, ha='center', va='top', fontsize=48, transform=plt.gca().transAxes)
                plt.text(half_step_size + j * step_size, -0.08, '10 Agents', ha='center', va='top', fontsize=48, transform=plt.gca().transAxes)
                plt.text(half_step_size + j * step_size, -0.15, '20 Tasks', ha='center', va='top', fontsize=48, transform=plt.gca().transAxes)
        else:
            raise ValueError(f"Invalid figure_name: {figure_name}")
    if ylabel_name in data_labels:
        plt.ylabel(data_labels[ylabel_name], fontsize=48)
    else:
        plt.ylabel(ylabel_name, fontsize=48)
    # set yticks to be 40pt
    plt.yticks(fontsize=38)
    handles, labels = plt.gca().get_legend_handles_labels()
    global_by_label = dict(zip(global_labels, global_handles))
    by_label = {}
    for v in combined_label_keys.values():
        if v in global_by_label:
            key = v
        elif f'{v}-10' in global_by_label:
            key = f'{v}-10'
        else:
            continue
        by_label[v] = global_by_label[key]
    # remove duplicates by converting to dict and back to list
    plt.legend(by_label.values(), by_label.keys(), loc='upper left', bbox_to_anchor=(1, 1.))
    
    # create a csv file with the data used for the box plot for mean and median
    with open(f'evaluation/{figure_name}_{ylabel_name}_boxplot_values_{data_presentation_key}.csv', 'w') as f:
        # write the header
        f.write('Model,Problem Scale,Values\n')
        for model in processed_data.keys():
            for scale in processed_data[model].keys():
                values = processed_data[model][scale]
                if data_presentation_key == 'mean':
                    values = [np.mean(values)]
                elif data_presentation_key == 'median':
                    values = [np.median(values)]
                elif data_presentation_key == 'max':
                    values = [np.max(values)]
                else:
                    raise ValueError(f"Invalid data_presentation_key: {data_presentation_key}")
                values_str = ','.join([str(v) for v in values])
                f.write(f"{model},{scale},{values_str}\n")
    
    return plt

    
    
    
def get_bar_plots():
    data = get_data()
    # pp.pprint(data)
    
    # for each of scale and sensitivity,
    for i, (title, data_set) in enumerate(data.items()):
        # for each data_type [makespan, infeasible, makespan_optimality_rate, makespan_optimality_gap]
        for j, (data_type, data_type_set) in enumerate(data_set.items()):
            # scale is the x axis
            normalized = False
            if 'optimality_rate' in data_type or 'feasible' in data_type:
                normalized = True
                
            # with each scale, we have labels -> [mean, standard_deviation]
            plt = make_bar_plots(data_type_set, i, title=data_type, xlabel='Problem Set', ylabel_name=data_type, log=False, normalized=normalized)          
            plt.savefig(f"figures/meta_analysis/{title}_{data_type}_seedwise.png", bbox_inches='tight')

def get_combined_plots():
    data = get_data()
    # pp.pprint(data)
    
    # for each of scale and sensitivity,
    for i, (title, data_set) in enumerate(data.items()):
        # for each data_type [makespan, infeasible, makespan_optimality_rate, makespan_optimality_gap]
        for j, (data_type, data_type_set) in enumerate(data_set.items()):
            # scale is the x axis
            normalized = False
            if 'optimality_rate' in data_type or 'feasible' in data_type:
                normalized = True
                
            # with each scale, we have labels -> [mean, standard_deviation]
            plt = make_combined_plots(data_type_set, i, title=data_type, xlabel='Problem Set', ylabel_name=data_type, log=False, normalized=normalized, key='mean')          
            plt.savefig(f"figures/meta_analysis/{title}_{data_type}_seedwise_combined_mean.png", bbox_inches='tight')
            
            plt = make_combined_plots(data_type_set, i, title=data_type, xlabel='Problem Set', ylabel_name=data_type, log=False, normalized=normalized, key='median')          
            plt.savefig(f"figures/meta_analysis/{title}_{data_type}_seedwise_combined_median.png", bbox_inches='tight')
            
            plt = make_combined_plots(data_type_set, i, title=data_type, xlabel='Problem Set', ylabel_name=data_type, log=False, normalized=normalized, key='max')          
            plt.savefig(f"figures/meta_analysis/{title}_{data_type}_seedwise_combined_max.png", bbox_inches='tight')

            plt = make_combined_box_plots(data_type_set, i, figure_name=title, title=data_type, xlabel='Problem Set', ylabel_name=data_type, log=False, normalized=normalized)
            plt.savefig(f"figures/meta_analysis/{title}_{data_type}_seedwise_combined_box_all.png", bbox_inches='tight')
            
            
def get_time_data(): 
    # do the same with time
    time_data = {}
    for j, scale in enumerate(scale_data_set):
        # location is in final_results/time__{problem_set}.txt, final_results/time__simultaneous_{problem_set}.txt, final_results/time__simultaneous_{problem_set}_batch_8.txt
        problem_set = scale.split('/')[-1]
        locations = [
            os.path.join('final_results', f"time__{problem_set}.txt"),
            os.path.join('final_results', f"time__simultaneous_{problem_set}.txt"),
            # os.path.join('final_results', f"time__simultaneous_{problem_set}_batch_8.txt"),
        ]
        prefixes = [
            "",
            "simultaneous_",
            # "simultaneous_"
        ]
        postfixes = [
            "",
            "",
            # "_batch_8"
        ]
        xlabel = scales[j]
        time_data[xlabel] = {}
        for i, location in enumerate(locations):
            with open(location, 'r') as f:
                lines = f.readlines()
                if len(lines) == 0:
                    print(f"File {location} is empty")
                    continue
                for line in lines:    
                    if line.startswith('#') or line == '\n':
                        continue
                    key, data = line.strip().split(':')
                    # if key not in label_keys:
                    #     print(f"Key {key} not in label_keys")
                    if f"{prefixes[i]}{key}{postfixes[i]}" not in label_keys:
                        continue
                    mean, standard_deviation = data.split(',')
                    mean = float(mean)
                    standard_deviation = float(standard_deviation)
                    time_data[xlabel][f"{prefixes[i]}{key}{postfixes[i]}"] = [mean, standard_deviation]
    return time_data

def get_time_plots():
    time_data = get_time_data()
    # pp.pprint(time_data)
    
    # make a bar plot for time
    plt = make_bar_plots(time_data, 0, title='Time vs Problem Set', xlabel='Problem Set', ylabel_name='Time (s)', log=True)
    plt.savefig(f"figures/meta_analysis/time_seedwise.png", bbox_inches='tight')
            
            
def get_entropy_and_training_stability():
    data = get_data()
    
    # get the entropy and training stability data
    entropy_data = {}
    training_stability_data = {}
    
            
def meta_policy_analysis(meta_policies, data_set):
    # create a line graph for the meta policies
    # using the same data as the bar plots, for makespan
    for data_type in ['makespan', 'makespan_optimality_rate']:
        d_set = data_set['Scale'][data_type]
        # pp.pprint(d_set)
        plt.figure(figsize=(20, 10))
        plt.rcParams.update({'font.size': 24})
        # colors = plt.cm.rainbow(np.linspace(0, 1, len(meta_policies)))
        colors20 = plt.colormaps['tab20'].colors
        colors20b = plt.colormaps['tab20b'].colors
        # remove indices 1, 4,, 9, 15
        colors = colors20[:1] + colors20[2:4] + colors20b[4:8] + colors20b[9:14] + colors20b[17:19] + colors20[6:7]
        
        # colors = colors20[0, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 16, 17, 19]
        colors = colors20[18:19] + colors20[2:8] + colors20[10:15] + colors20[16:18] + colors20[0:1]
        
        for i, meta_policy in enumerate(meta_policies):
            # get the data for the meta policy
            data = {}
            for scale in d_set.keys():
                data[scale] = d_set[scale][meta_policy]
                
            # make a line graph
            plt.plot(data.keys(), [d[0] for d in data.values()], label=label_keys[meta_policy], color=colors[i], linewidth=4)
            # add error bars
            plt.errorbar(data.keys(), [d[0] for d in data.values()], yerr=[[d[0] - d[1] for d in data.values()]], lw=2, capsize=5, capthick=2, color=colors[i])
            # include the mean +/- std on top of the bar as text
            # plt.text(j + i * width, [d[0] + d[1] + 0.02 for d in data.values()], label_keys[meta_policy], ha='center', va='bottom', fontsize=8, rotation=90)

        # label
        plt.title('Meta-Policy Analysis')
        plt.xlabel('Problem Set')
        plt.ylabel(data_labels[data_type])
        # plt.xticks(rotation=45)
        # add legend
        handles, labels = plt.gca().get_legend_handles_labels()
        # print(handles)
        # print(labels)
        # remove duplicates by converting to dict and back to list
        by_label = dict(zip(labels, handles))
        plt.legend(by_label.values(), by_label.keys(), loc='upper left', bbox_to_anchor=(1, 1.05))
        # change font to be bigger
        plt.savefig(f"figures/meta_analysis/meta_policy_{data_type}_{meta_policies[0]}_seedwise.png", bbox_inches='tight')
        
def get_meta_plots():
    pass
    # # Meta-policy Analysis
    # # A line graph for Res-HGT-Edge and Sim-Res-HGT-Edge and Sim-HGT-Edge_batch_8
    # main_policy_name = 'hgt_edge_resnet'
    # meta_policies = [
    #     'hgt_edge_resnet',
    #     'simultaneous_hgt_edge_resnet',
    #     # 'simultaneous_hgt_edge_resnet_batch_8'
    # ]
    
    
    # meta_policy_analysis(['hgt', 'simultaneous_hgt'], get_data())
    # meta_policy_analysis(['hgt_edge', 'simultaneous_hgt_edge'], get_data())
    # meta_policy_analysis(meta_policies, get_data())
    
    # # meta_policy_analysis(['hgt', 'simultaneous_hgt', 'simultaneous_hgt_batch_8'], get_data())
    # # meta_policy_analysis(['hgt_edge', 'simultaneous_hgt_edge', 'simultaneous_hgt_edge_batch_8'], get_data())
    
def get_meta_analysis():
    # Actual Meta-Policy Performance:
    data = get_data()
    # pp.pprint(data)
    # meta_policies = {
    #     'hgt': ['hgt', 'simultaneous_hgt', 'simultaneous_hgt_batch_8'],
    #     'hgt_edge': ['hgt_edge', 'simultaneous_hgt_edge', 'simultaneous_hgt_edge_batch_8'],
    #     'hgt_edge_resnet': ['hgt_edge_resnet', 'simultaneous_hgt_edge_resnet', 'simultaneous_hgt_edge_resnet_batch_8'],
    # }
    
    meta_policies = {
        'hgt': ['hgt', 'simultaneous_hgt'],
        'hgt_resnet': ['hgt_resnet', 'simultaneous_hgt_resnet'],
        'hgt_edge': ['hgt_edge', 'simultaneous_hgt_edge'],
        'hgt_edge_resnet': ['hgt_edge_resnet', 'simultaneous_hgt_edge_resnet'],
    }
    
    scale_to_policy = {
        # '10R20T': 1, # simultaneous_hgt_batch_8
        # '10R50T': 1, # simultaneous_hgt_batch_8
        # '20R100T': 1, # hgt
        # '40R200T': 0, # hgt
        'Small': 1, # simultaneous_hgt_batch_8
        'Medium': 1, # simultaneous_hgt_batch_8
        'Large': 1, # hgt
        'XLarge': 0, # hgt
    }
    
    meta_scores = {} # scale -> policy -> [mean, std]
    
    for data_type in data_types:
        meta_scores[data_type] = {}
        for scale in scales:
            meta_scores[data_type][scale] = {}
            for policy in meta_policies.keys():
                meta_policy = meta_policies[policy][scale_to_policy[scale]]
                # print(policy, scale, meta_policy)
                meta_policy_performance = data['Scale'][data_type][scale][meta_policy]
                
                pp.pprint(meta_policy_performance)
                meta_scores[data_type][scale][policy] = meta_policy_performance

    # for scale in scales:
    #     for policy in meta_policies.keys():
    
    # copy all the data to the meta_scores where the policy key does not contain 'hgt'
    for data_type in data_types:
        for scale in scales:
            for policy in data['Scale'][data_type][scale].keys():
                if 'hgt' in policy:
                    continue
            
                # copy the data to the meta_scores
                meta_scores[data_type][scale][policy] = data['Scale'][data_type][scale][policy]
                # print(f"{policy}: {data}")
    pp.pprint(meta_scores)
    
    # get meta bar plots
    # for each data_type in ['makespan', 'infeasible', 'makespan_optimality_rate', 'makespan_optimality_gap']
    for data_type, data_type_set in meta_scores.items():
        # make a bar plot
        plt = make_bar_plots(meta_scores[data_type], 0, title=data_type, xlabel='Problem Set', ylabel_name=data_type, log=False, normalized=('optimality_rate' in data_type))
        plt.savefig(f"figures/meta_analysis/meta_policy_{data_type}_seedwise.png", bbox_inches='tight')
    
    # data['Scale'][data_type][scale][policy]
    # now do the same for time
    meta_time_data = {}
    time_data = get_time_data()
    
    # pp.pprint(time_data)
    for scale in scales:
        meta_time_data[scale] = {}        
        for policy in meta_policies.keys():
            meta_policy = meta_policies[policy][scale_to_policy[scale]]
            print(f"Time {policy} {scale} {meta_policy} - {time_data.keys()}")
            meta_time_data[scale][policy] = time_data[scale][meta_policy]
        
        for policy in time_data[scale].keys():
            if 'hgt' in policy:
                continue
            if policy in ['gen_random_10', 'gen_edf_10']:
                continue
            meta_time_data[scale][policy] = time_data[scale][policy]
    
    plt = make_bar_plots(meta_time_data, 0, title='Time vs Problem Set', xlabel='Problem Set', ylabel_name='Time (s)', log=True)
    plt.savefig(f"figures/meta_analysis/meta_time_seedwise.png", bbox_inches='tight')
    
    
def get_optimality_rate_vs_time_given_set(data, time_data, label_order, location="figures/meta_analysis/dummy"):
    optimality_rate_data = data['Scale']['infeasible']
    
    # colors = plt.cm.rainbow(np.linspace(0, 1, len(label_order)))
    colors20 = plt.colormaps['tab20'].colors
    colors20b = plt.colormaps['tab20b'].colors
    # remove indices 1, 4,, 9, 15
    colors = colors20[:1] + colors20[2:4] + colors20b[4:8] + colors20b[9:14] + colors20b[17:19] + colors20[6:7]
    
    # colors = colors20[0, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 16, 17, 19]
    colors = colors20[18:19] + colors20[2:8] + colors20[10:15] + colors20[16:18] + colors20[0:1]
    
    key = ['S', 'M', 'L', 'XL']
    
    # add a secondary key for small, medium, large, xlarge
    # small -> point
    # medium -> triangle
    # large -> square
    # xlarge -> star
    scale_keys = ['o', 'X', '^', 's'] #, 'p']
    
    plts = []
    # iterate through scales
    for last_scale_id in range(1, len(scales) + 1):
        
        plt.cla()
        fig, ax = plt.subplots(figsize=(20, 15))
        # x in log scale
        # plt.xscale('log')
        plt.rcParams.update({'font.size': 24})
        for i, label in enumerate(label_order):
            if label not in optimality_rate_data[scales[0]].keys():
                continue
            # get the optimality rate data
            optimality_rate = []
            time = []
            
            points = []
            
            for j, scale in zip(range(0, last_scale_id), scales[0:last_scale_id]):
                if label not in optimality_rate_data[scale].keys():
                    continue
                mean_optimality_rate, _ = optimality_rate_data[scale][label]
                if scale not in time_data.keys() or label not in time_data[scale].keys():
                    continue
                mean_time, _ = time_data[scale][label]
                optimality_rate.append(mean_optimality_rate)
                # time.append(mean_time / poly_scale[j])
                
                # the time divided by |A|^|T| in log scale is
                # log_time = np.log10(mean_time) - (task_sizes[j] * np.log10(agent_sizes[j]))
                # log_time = np.log10(mean_time) - (log_factorial(task_sizes[j]))
                # log_time = np.log10(mean_time) - (2*np.log10(task_sizes[j]) + np.log10(agent_sizes[j]))
                # time.append(log_time)
                
                log_time = np.log10(task_sizes[j] * np.log10(agent_sizes[j]))
                time.append(log_time)
                
                # points.append([mean_time, mean_optimality_rate])
                points.append([log_time, mean_optimality_rate])
            # from matplotlib.patches import Ellipse
            
            points = np.array(points)
            # mean = np.mean(points, axis=0)
            # std_x = 3*np.std(points[:, 0])
            # std_y = 3*np.std(points[:, 1])
            
            # # create a region of interest (ROI) ellipse
            # ellipse = Ellipse(mean, width=2*std_x, height=2*std_y, edgecolor=colors[i], facecolor=colors[i], linestyle='--', linewidth=2, alpha=0.2)
            # ax.add_patch(ellipse)
            
            if len(optimality_rate) == 0 or len(time) == 0:
                continue
            
            # plt.scatter(time, optimality_rate, label=label_keys[label], color=colors[i], s=100)
            # replace the above code with different markers for different scales
            # for j, t, o in zip(range(len(time)), time, optimality_rate):
            #     plt.scatter(t, o, label=label_keys[label], color=colors[i], s=100, marker=scale_keys[j])
            # error bars
            xerr = [d[1] / poly_scale[j] for j, scale in zip(range(0, last_scale_id), scales[0:last_scale_id]) if label in time_data[scale].keys() for d in [time_data[scale][label]]]
            yerr = [d[1] for scale in scales if label in optimality_rate_data[scale].keys() for d in [optimality_rate_data[scale][label]]]

            yerr_max = [min(100.0 - d[0], d[1]) for d in [optimality_rate_data[scale][label] for scale in scales[0:last_scale_id] if label in optimality_rate_data[scale].keys()]]
            yerr_min = [min(d[0] - 0.0, d[1]) for d in [optimality_rate_data[scale][label] for scale in scales[0:last_scale_id] if label in optimality_rate_data[scale].keys()]]
            
            for j, t, o in zip(range(0, last_scale_id), time[:last_scale_id], optimality_rate[:last_scale_id]):
                # print(yerr_min[j], yerr_max[j], xerr[j])
                # plt.errorbar(t, o, xerr=xerr[j], yerr=[[yerr_min[j]], [yerr_max[j]]], fmt=scale_keys[j], color=colors[i], capsize=5, capthick=2)
                # make the points larger
                plt.errorbar(t, o, xerr=xerr[j], yerr=[[yerr_min[j]], [yerr_max[j]]], fmt=scale_keys[j], color=colors[i], capsize=5, capthick=2, markersize=14)
            # plt.errorbar(time, optimality_rate, xerr=xerr, yerr=yerr, fmt='o', color=colors[i], capsize=5, capthick=2)
            # plt.errorbar(time, optimality_rate, xerr=xerr, yerr=[yerr_min, yerr_max], fmt='o', color=colors[i], capsize=5, capthick=2)
            # dashed line for all
            # plt.plot(time, optimality_rate, color=colors[i], linewidth=2, linestyle='->', alpha=0.5)
            # plt.arrow(time[0], optimality_rate[0], time[-1] - time[0], optimality_rate[-1] - optimality_rate[0], 
            #           color=colors[i], linewidth=2, linestyle='--',
            #           length_includes_head=True, head_width=0.5)
            
            # end 0.05th of the length before
            
            for j in range(last_scale_id-1):
                delta = [time[j+1] - time[j], optimality_rate[j+1] - optimality_rate[j]]
                
                # plt.quiver(time[j], optimality_rate[j], time[j+1] - time[j], optimality_rate[j+1] - optimality_rate[j],
                #               angles='xy', scale_units='xy', scale=1, color=colors[i], width=0.002, headwidth=5, alpha=0.5)
                plt.quiver(time[j], optimality_rate[j], delta[0]*0.95, delta[1]*0.95, 
                            angles='xy', scale_units='xy', scale=1, color=colors[i], width=0.002, headwidth=5, alpha=0.5)
            # plt.quiver(time[0], optimality_rate[0],time[-1] - time[0], optimality_rate[-1] - optimality_rate[0],
            #            angles='xy', scale_units='xy', scale=1, color=colors[i], width=0.002, headwidth=5, alpha=0.5)
            
            # add the keys on top of the points
        # The above code is using a for loop to iterate over the elements in the "key" variable. The
        # enumerate() function is used to get both the index (i) and the value (text) of each element in the
        # "key" variable.
            # for i, text in enumerate(key):
            #     plt.text(time[i], optimality_rate[i] - 0.02, text, ha='center', va='bottom', fontsize=10, rotation=0)
        
        # set y limits to [0, 100]
        plt.ylim(0, 105)
        # plt.xlim(-0.005, 0.05)
        # plt.title('Time vs Feasibility')
        plt.xlabel('Complexity $O(|A|^{|T|})$')
        plt.ylabel('Feasibility (%)')
        
        # xticks replace with 10^x instead of x
        ## get the x ticks
        x_ticks = plt.xticks()[0]
        # print(x_ticks)
        # use 2 decimal places
        x_ticks = [round(x, 2) for x in x_ticks]
        exp_x_ticks = ["$10^{" + str(round(x, 2)) + "}$" for x in x_ticks]
        # print(exp_x_ticks)
        plt.xticks(x_ticks, exp_x_ticks)
        
        # add legend
        # handles, labels = plt.gca().get_legend_handles_labels()
        # print(handles)
        # print(labels)
        # remove duplicates by converting to dict and back to list
        # by_label = dict(zip(labels, handles))
        # plt.legend(by_label.values(), by_label.keys(), loc='upper left', bbox_to_anchor=(1, 1.05))
        
        # Legend should have 2 components, colors to denote the policy and markers (in black) to denote the scale
        
        # create a custom legend
        from matplotlib.lines import Line2D
        legend_elements = []
    
        # add section title to the legend, that is not a part of the legend and unindented
        legend_elements.append(Line2D([0], [0], color='w', label='', markerfacecolor='w', markersize=0, antialiased=True))
        legend_elements.append(Line2D([0], [0], color='w', label='', markerfacecolor='w', markersize=0, antialiased=True))
        
        for i, label in enumerate(label_order):
            if label not in optimality_rate_data[scales[0]].keys():
                continue
            legend_elements.append(Line2D([0], [0], marker='o', color='w', label=label_keys[label],
                                          markerfacecolor=colors[i], markersize=10))
    
        legend_elements.append(Line2D([0], [0], color='w', label='', markerfacecolor='w', markersize=0, antialiased=True))
        legend_elements.append(Line2D([0], [0], color='w', label='', markerfacecolor='w', markersize=0, antialiased=True))
        for j, scale in zip(range(0, last_scale_id), scales[0:last_scale_id]):
            legend_elements.append(Line2D([0], [0], marker=scale_keys[j], color='k', label=scales[j],
                                          markersize=10, linestyle='None'))
        plt.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1, 1.05))
        
        
        
        
        plt.savefig(f"{location}{last_scale_id}_seedwise.png", bbox_inches='tight')
    #     plts.append(plt)
    # return plts

def get_optimality_rate_vs_time():
        
    # Optimality Rate and Time  Piecewise Pareto Curve
    data = get_data()
    time_data = get_time_data()
    get_optimality_rate_vs_time_given_set(data, time_data, order, location="figures/meta_analysis/optimality_rate_vs_complexity_full_")
    
    # plt.cla()
    # plt = get_optimality_rate_vs_time_given_set(data, time_data, ['milp_solver'])
    # for i, p in enumerate(plt):
    #     p.savefig(f"figures/meta_analysis/optimality_rate_vs_time_0_milp_seedwise.png", bbox_inches='tight')
    
    # plt.cla()
    # plt = get_optimality_rate_vs_time_given_set(data, time_data, ['milp_solver', 'edf', 'improved_edf'])
    # plt.savefig(f"figures/meta_analysis/optimality_rate_vs_time_2_milp_edf_seedwise.png", bbox_inches='tight')
    
    # plt.cla()
    # plt = get_optimality_rate_vs_time_given_set(data, time_data, ['milp_solver', 'edf', 'improved_edf', 'gen_random', 'gen_edf', 'gen_random_3', 'gen_edf_3'])
    # plt.savefig(f"figures/meta_analysis/optimality_rate_vs_time_3_milp_edf_gen_seedwise.png", bbox_inches='tight')
    
    # plt.cla()
    # plt = get_optimality_rate_vs_time_given_set(data, time_data, ['milp_solver', 'edf', 'improved_edf', 'gen_random', 'gen_edf', 'gen_random_3', 'gen_edf_3', 'hetgat', 'hetgat_resnet'])
    # plt.savefig(f"figures/meta_analysis/optimality_rate_vs_time_4_milp_edf_gen_hetgat_seedwise.png", bbox_inches='tight')
    
    # plt.cla()
    # plt = get_optimality_rate_vs_time_given_set(data, time_data, ['milp_solver', 'edf', 'improved_edf', 'gen_random', 'gen_edf', 'gen_random_3', 'gen_edf_3', 'hetgat', 'hetgat_resnet', 'hgt_edge_resnet'])
    # plt.savefig(f"figures/meta_analysis/optimality_rate_vs_time_5_milp_edf_gen_hetgat_sim_seedwise.png", bbox_inches='tight')
    
    get_optimality_rate_vs_time_given_set(data, time_data, ['milp_solver', 'edf', 'improved_edf', 'gen_random', 'gen_edf', 'gen_random_3', 'gen_edf_3', 'hetgat', 'hetgat_resnet', 'hgt_edge_resnet', 'simultaneous_hgt_edge_resnet'], f"figures/meta_analysis/optimality_rate_vs_complexity_6_milp_edf_gen_hetgat_sim_resnet_")
    
    
    # optimality_rate_data = data['Scale']['makespan_optimality_rate']
    # plt.cla()
    # plt.figure(figsize=(20, 10))
    # # x in log scale
    # plt.xscale('log')
    # plt.rcParams.update({'font.size': 24})
    # colors = plt.cm.rainbow(np.linspace(0, 1, len(order)))
    # for i, label in enumerate(order):
    #     if label not in optimality_rate_data[scales[0]].keys():
    #         continue
    #     # get the optimality rate data
    #     optimality_rate = []
    #     time = []
    #     for scale in scales:
    #         if label not in optimality_rate_data[scale].keys():
    #             continue
    #         mean_optimality_rate, _ = optimality_rate_data[scale][label]
    #         if scale not in time_data.keys() or label not in time_data[scale].keys():
    #             continue
    #         mean_time, _ = time_data[scale][label]
    #         optimality_rate.append(mean_optimality_rate)
    #         time.append(mean_time)
        
    #     if len(optimality_rate) == 0 or len(time) == 0:
    #         continue
        
    #     plt.scatter(time, optimality_rate, label=label_keys[label], color=colors[i], s=100)
    #     # error bars
    #     xerr = [d[1] for scale in scales if label in time_data[scale].keys() for d in [time_data[scale][label]]]
    #     yerr = [d[1] for scale in scales if label in optimality_rate_data[scale].keys() for d in [optimality_rate_data[scale][label]]]
    #     plt.errorbar(time, optimality_rate, xerr=xerr, yerr=yerr, fmt='o', color=colors[i], capsize=5, capthick=2)
    #     # fit it to a curve using scipy's curve_fit
    #     from scipy.optimize import curve_fit
    #     # Define a function to fit the data (e.g., exponential decay)
    #     def func(x, a, b, c):
    #         return a * x**3 + b * x + c
    #         # return a * x**5 + b * x**4 + c * x**3 + d * x**2 + e * x + f

    #     # Fit the curve
    #     try:
    #         popt, pcov = curve_fit(func, time, optimality_rate)
    #         # Generate fitted data
    #         fitted_time = np.linspace(min(time), max(time), 500)
    #         fitted_optimality_rate = func(fitted_time, *popt)
    #         # Plot the fitted curve
    #         plt.plot(fitted_time, fitted_optimality_rate, color=colors[i], linewidth=2, linestyle='--', alpha=0.5)
    #     except Exception as e:
    #         print(f"Curve fitting failed for {label}: {e}")
        
        
    # plt.title('Time vs Optimality Rate')
    # plt.xlabel('Time (s)')
    # plt.ylabel('Optimality Rate')
    # # add legend
    # handles, labels = plt.gca().get_legend_handles_labels()
    # # print(handles)
    # # print(labels)
    # # remove duplicates by converting to dict and back to list
    # by_label = dict(zip(labels, handles))
    # plt.legend(by_label.values(), by_label.keys(), loc='upper left', bbox_to_anchor=(1, 1.05))
    # plt.savefig(f"figures/meta_analysis/optimality_rate_vs_time_2_seedwise.png", bbox_inches='tight')
    
    
    # # Pareto Curve with Time as bar graph and Optimality Rate as line graph
    # plt.cla()
    # plt.figure(figsize=(20, 10))
    # plt.rcParams.update({'font.size': 24})
    # colors = plt.cm.rainbow(np.linspace(0, 1, len(order)))
    # # y1 in log scale for time
    # # y2 in linear scale for optimality rate
    # ax1 = plt.gca()
    # ax1.set_yscale('log')
    # a2x2 = ax1.twinx()
    
def save_data_as_table():
    data = get_data()
    # pp.pprint(data)
    time_data = get_time_data()
    # pp.pprint(time_data)
    
    for i, exp_type in enumerate(['Scale', 'Sensitivity']):
        # create a csv file with rows as scales, subrows for [optimality rate, feasibility percentage, computation time] and columns as policy type
        # for each scale, we have labels -> [mean, standard_deviation], in mean +/- std format
        data_set = data[exp_type]
        # data type, scale, policy, (mean, std)
        
        # swap inner and outer keys, such that it is scale, data_type, policy
        d = {}
        for d_type in data_set.keys():
            for scale in data_set[d_type].keys():
                if scale not in d.keys():
                    d[scale] = {}
                if d_type not in d[scale].keys():
                    d[scale][d_type] = {}
                for policy in data_set[d_type][scale].keys():
                    if policy not in d[scale][d_type].keys():
                        d[scale][d_type][policy] = []
                    mean, std = data_set[d_type][scale][policy]
                    d[scale][d_type][policy].append([mean, std])
        
        file_name = f"figures/meta_analysis/{exp_type}_seedwise.csv"
        with open(file_name, 'w') as f:
            # write the header
            # o
            f.write(f"Scale,Data Type,{','.join([label_keys[o] for o in order])}\n")
            for scale in d.keys():
                for d_type in d[scale].keys():
                    txt = ""
                    for o in order:
                        if o not in d[scale][d_type].keys():
                            continue
                        mean, std = d[scale][d_type][o][0]
                        if d_type in ['optimality_rate']:
                            mean = 100 * mean
                            std = 100 * std
                        value = f"{mean:.2f} ± {std:.2f}"
                        txt += f"{value},"
                    # remove the last comma
                    txt = txt[:-1]
                    f.write(f"{scale},{data_labels[d_type]},{txt}\n")
                    # for policy in d[scale][d_type].keys():
                    #     mean, std = d[scale][d_type][policy][0]
                    #     value = f"{mean:.2f} ± {std:.2f}"
                    #     f.write(f"{scale},{d_type},{policy},{value}\n")
                    
                if i > 0:
                    continue
                # For the scale, also add the time data
                # pp.pprint(time_data[scale])
                txt = ""
                for o in order:
                    if o not in time_data[scale].keys():
                        continue
                    mean, std = time_data[scale][o]
                    value = f"{mean:.2f} ± {std:.2f}"
                    txt += f"{value},"
                # remove the last comma
                txt = txt[:-1]
                f.write(f"{scale},Computation Time,{txt}\n")    
                
        print(f"Data written to {file_name}")
                        

if __name__ == "__main__":
    get_bar_plots()        
    get_time_plots()
    get_combined_plots()
    # get_meta_plots()
    # get_meta_analysis()
    # get_optimality_rate_vs_time()
    # get_2d_pareto_curve()
    # get_3d_pareto_curve(connect_scale=False)
    #                     )
    save_data_as_table()
    
