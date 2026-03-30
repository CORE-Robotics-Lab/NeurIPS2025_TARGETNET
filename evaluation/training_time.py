import numpy as np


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
'Sequential_hetgat': "HetGAT",
'Sequential_hetgat_resnet': "Res-HetGAT",
'Sequential_hgt': "Seq-TARGETNET\\ER",
'Sequential_hgt_resnet': "Seq-TARGETNET\\E",
'Sequential_hgt_edge': "Seq-TARGETNET\\R",
'Sequential_hgt_edge_resnet': "Seq-TARGETNET",
'Simultaneous_hgt': "TARGETNET\\ER",
'Simultaneous_hgt_resnet': "TARGETNET\\E",
'Simultaneous_hgt_edge': "TARGETNET\\R",
'Simultaneous_hgt_edge_resnet': "TARGETNET (Ours)",
# 'simultaneous_hgt_batch_8': "Sim-HGT-8",
# 'simultaneous_hgt_edge_batch_8': "Sim-HGT-Edge-8",
# 'simultaneous_hgt_edge_resnet_batch_8': "Sim-Res-HGT-Edge-8",
}

order = [
    'HetGAT', "Res-HetGAT", "Seq-TARGETNET\\ER", "Seq-TARGETNET\\E", "Seq-TARGETNET\\R", "Seq-TARGETNET",
    "TARGETNET\\ER", "TARGETNET\\E", "TARGETNET\\R", "TARGETNET (Ours)"
]


scale_time_data_set = [
    "data/problem_set_r10_t20_s0_f10_w25_euc_2000_test",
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

def get_training_time(file, size=100):
    # csv file, name, id, time in seconds
    import pandas as pd
    df = pd.read_csv(file, header=None)
    df.columns = ["Model Name", "Epoch", "Time (s)"]
    time_dict = {}
    for index, row in df.iterrows():
        name = row['Model Name']
        if name not in label_keys:
            continue
        if label_keys[name] not in time_dict:
            time_dict[label_keys[name]] = np.zeros(size, dtype=np.float32)
        id = int(row['Epoch'])
        # print(id)
        if id >= size:
            continue
        if id < 0:
            continue
        time_dict[label_keys[name]][id] = row['Time (s)']
        # time = row['time']
        # time_dict[name].append((id, time))
    return time_dict

time_file = "final_results/training_time.csv"

time_dict = get_training_time(time_file, size=100)
print("Training Time Dictionary:")

# create a bar plot with error bars
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10, 6))

# use tab10, add texture
colors = plt.colormaps['tab10'].colors

color_indices = [4,   4,    9,   9,   9,    9,    3,   3,    3,   3]
color_textures = ['\\', None, 'o', '/', '\\', None, 'o', '/', '\\', None]
colors = [colors[i] for i in color_indices]
for key in order:
    if key not in time_dict:
        continue
    value = time_dict[key]
    print(f"{key}, {np.mean(value):.2f} $\pm$ {np.std(value):.2f}")
    mean = np.mean(value)
    std = np.std(value)
    index = order.index(key)
    ax.bar(index, mean, yerr=std, color=colors[index], hatch=color_textures[index], capsize=5, label=key)

legend_handles = []
for index, key in enumerate(order):
    if key not in time_dict:
        continue
    patch = plt.Rectangle((0, 0), 1, 1, color=colors[index], hatch=color_textures[index])
    legend_handles.append((patch, key))
ax.legend(*zip(*legend_handles), loc='upper left', bbox_to_anchor=(1, 1))
# ax.set_xticks(range(len(order)))
# ax.set_xticklabels(order, rotation=45, ha='right')
ax.set_ylabel('Training Time (s/episode)', fontsize=48)
# set x ticks to be empty
ax.set_xticks([])
# ax.set_title('Training Time Comparison Across Models')
plt.tight_layout()
plt.savefig("figures/meta_analysis/training_time_comparison.png", bbox_inches='tight')
# plt.show()
# save a version without the legend
fig, ax = plt.subplots(figsize=(7.5, 15))

width = 0.95
linewidth = width * 0.9

# change font to be bigger
plt.rcParams.update({'font.size': 38})
for key in order:
    if key not in time_dict:
        continue
    value = time_dict[key]
    mean = np.mean(value)
    std = np.std(value)
    index = order.index(key)
    ax.bar(index, mean, yerr=std, color=colors[index], hatch=color_textures[index], capsize=5, label=key, width=width, linewidth=linewidth)
# ax.set_xticks(range(len(order)))
# ax.set_xticklabels(order, rotation=45, ha='right')
# set y label to start lower and be bigger
ax.set_ylabel('Training Time (s / episode)', fontsize=68)
ax.yaxis.set_label_coords(-0.3, 0.4)
ax.tick_params(axis='y', labelsize=38)
# set x ticks to be empty
ax.set_xticks([])

scale = "Small"
actual_scale = ['10 Agents', '20 Tasks']

# training is done on small scale only, so have this figure x-axis hold scale and actual scale in the middle of the bars
plt.text(0.5, -0.01, scale, ha='center', va='top', fontsize=68, transform=plt.gca().transAxes)
plt.text(0.5, -0.11, actual_scale[0], ha='center', va='top', fontsize=68, transform=plt.gca().transAxes)
plt.text(0.5, -0.21, actual_scale[1], ha='center', va='top', fontsize=68, transform=plt.gca().transAxes)

# ax.set_title('Training Time Comparison Across Models')
plt.tight_layout()
plt.savefig("figures/meta_analysis/training_time_comparison_nolegend.png", bbox_inches='tight')
plt.close()



# scales = [
#     # '10R20T',
#     # '10R50T',
#     # '20R100T',
#     # '40R200T',
#     'Small',
#     'Medium',
#     'Large',
#     'XLarge',
# ]

# data_labels = {
#     'makespan': 'Reward',
#     'infeasible': 'Feasible (%)',
#     'makespan_optimality_rate': 'Optimality Rate (%)',
#     'makespan_optimality_gap': 'Optimality Gap'
# }


# sensitivity_data_set = [
#     "data/problem_set_r10_t20_s0_f5_w25_euc_2000",
#     "data/problem_set_r10_t20_s5_f10_w25_euc_2000",
#     "data/problem_set_r10_t20_s0_f10_w0_euc_2000",
#     "data/problem_set_r10_t20_s0_f10_w50_euc_2000",
#     "data/problem_set_r10_t20_s0_f10_w25_euc_2000_test_slow",
#     "data/problem_set_r10_t20_s0_f10_w25_euc_2000_test_fast"
# ]


# sensitivity_scales = [
#     '0%S - 5%F',
#     '5%S - 10%F',
#     'W 0%',
#     'W 50%',
#     'Slow',
#     'Fast'
# ]

# sensitivity_num_problems = [200] * 6

# def get_time_data(): 
#     # do the same with time
#     time_data = {}
#     for j, scale in enumerate(scale_time_data_set):
#         # location is in final_results/time__{problem_set}.txt, final_results/time__simultaneous_{problem_set}.txt, final_results/time__simultaneous_{problem_set}_batch_8.txt
#         problem_set = scale.split('/')[-1]
#         locations = [
#             os.path.join('final_results', f"time__{problem_set}.txt"),
#             os.path.join('final_results', f"time__simultaneous_{problem_set}.txt"),
#             # os.path.join('final_results', f"time__simultaneous_{problem_set}_batch_8.txt"),
#         ]
#         prefixes = [
#             "",
#             "simultaneous_",
#             # "simultaneous_"
#         ]
#         postfixes = [
#             "",
#             "",
#             # "_batch_8"
#         ]
#         xlabel = scales[j]
#         time_data[xlabel] = {}
#         for i, location in enumerate(locations):
#             with open(location, 'r') as f:
#                 lines = f.readlines()
#                 if len(lines) == 0:
#                     print(f"File {location} is empty")
#                     continue
#                 for line in lines:    
#                     if line.startswith('#') or line == '\n':
#                         continue
#                     key, data = line.strip().split(':')
#                     # if key not in label_keys:
#                     #     print(f"Key {key} not in label_keys")
#                     if f"{prefixes[i]}{key}{postfixes[i]}" not in label_keys:
#                         continue
#                     mean, standard_deviation = data.split(',')
#                     mean = float(mean)
#                     standard_deviation = float(standard_deviation)
#                     time_data[xlabel][f"{prefixes[i]}{key}{postfixes[i]}"] = [mean, standard_deviation]
#     return time_data

# import matplotlib.pyplot as plt
# import numpy as np
# from scipy.optimize import curve_fit

# def make_bar_plots(data, i, title='Makespan vs Problem Set', xlabel='Problem Set', ylabel_name='Makespan', log=False, scale_labels=None, log_scale=False, normalized=False):
    
#     x_axis_labels = [scales, sensitivity_scales][i]
#     # print(x_axis_labels, i, data.keys())
#     # print('--' * 20)
#     # print(data[x_axis_labels[0]].keys())
#     # print(data[scales[0]].keys() if i == 0 else data[sensitivity_scales[0]].keys())
#     labels = data[x_axis_labels[0]].keys() # This is wrong, use data
#     # labels = data[scales[0]].keys() if i == 0 else data[sensitivity_scales[0]].keys()
#     # colors = plt.cm.rainbow(np.linspace(0, 1, len(labels)))
    
    
#     # colors20 = plt.colormaps['tab20'].colors
#     # colors20b = plt.colormaps['tab20b'].colors
#     # # remove indices 1, 4,, 9, 15
#     # colors = colors20[:1] + colors20[2:4] + colors20b[4:8] + colors20b[9:14] + colors20b[17:19] + colors20[6:7]
    
#     # # colors = colors20[0, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 16, 17, 19]
#     # colors = colors20[18:19] + colors20[2:8] + colors20[10:15] + colors20[16:18] + colors20[0:1]
    
#     # use tab10, add texture
#     colors = plt.colormaps['tab10'].colors
    
#     color_indices = [ 0,     1,   1,    2,   2,    2,   2,    4,    4,     9,   9,   9,    9,    3,   3,   3,   3]
#     color_textures = [None, '/', None, '/', '\\', 'o', None, '\\', None , 'o', '/', '\\', None, 'o', '/', '\\', None]
#     colors = [colors[i] for i in color_indices]
    
#     # increase contrast by spllitting the colors into two sets and alternating them
#     # print(len(colors))
#     # color_first= colors[:len(labels)//2+1].copy()
#     # color_second = colors[len(labels)//2+1:].copy()
#     # colors = []
#     # print(len(color_first), len(color_second))
    
#     # i = 0
#     # while len(colors)< len(labels):
#     #     if i < len(color_first):
#     #         colors.append(color_first[i])
#     #     if i < len(color_second):
#     #         colors.append(color_second[i])
#     #     i += 1
#     #     print(i, len(labels), len(colors), len(color_first), len(color_second))
#     if i == 0:
#         plt.figure(figsize=(30, 15))
#     else:
#         plt.figure(figsize=(40, 15))
#     if log: # log scale
#         plt.yscale('log')
#         # plt.ylim(1e-2, 1e2)
#     # change font to be bigger
#     plt.rcParams.update({'font.size': 38})
    
#     width = 0.05
#     linewidth = width * 0.9
    
#     label_ticks = [[], []]
#     for k, label in enumerate(order):
#         # if normalized and label in ['milp_solver']:
#             # continue
#         for j, scale in enumerate(x_axis_labels):
#             if label not in data[scale].keys():
#                 continue
#             mean, std = data[scale][label]
#             label_key = label_keys[label]
#             # print(f"{label_key}: {mean} ± {std}")
#             if color_textures[k] is not None:
#                 plt.bar(j + k * width, mean, label=label_key, color=colors[k], hatch=color_textures[k], width=linewidth)
#             else:
#                 plt.bar(j + k * width, mean, label=label_key, color=colors[k], width=linewidth)
#             # y_max = min(1.0, means[j] + stds[j])
#             # y_min = max(0.0, means[j] - stds[j])
#             y_max = mean + std
#             y_min = mean - std
#             # if infeasible limit y_max to 100
#             if 'infeasible' in ylabel_name:
#                 y_max = min(100.0, y_max)
#                 y_min = max(0.0, y_min)
#             plt.errorbar(j + k * width, mean, yerr=[[mean - y_min], [y_max - mean]], color='k', lw=2, capsize=5, capthick=2)
            
#             # plt.text(j + k * width, y_max + 0.02, label_key, ha='center', va='bottom', fontsize=8, rotation=90)
#             # x-tick the labels at the bottom center of the bar
#             # ticks for each label beneath the bars
#             label_ticks[0].append(j + k * width)
#             label_ticks[1].append(label_key)
              
#     # dashed line on milp_solver
#     if normalized and 'milp_solver' in order:
#         plt.axhline(y=100.0, color='k', linestyle='--', linewidth=2)
#     # elif 'infeasible' in ylabel_name:
#     #     plt.axhline(y=100.0, color='k', linestyle='--', linewidth=2)
#     # ylabel
#     # pretty print data
#     # pp.pprint(data)
#     # x-axis labels are the scales from the x_axis_labels, slightly below the bars to give space for the data type labels
#     # plt.xticks(np.arange(len(x_axis_labels)) + width * (len(labels)) / 2, x_axis_labels, rotation=45)
#     # if i == 0:
    
#     ## Uncomment this for specific type in text form on x-axis
#     # plt.xticks(label_ticks[0], label_ticks[1], rotation=90, font={'size': 18})
#     plt.xticks([], [])
#     # Add the scales beneath the xticks
#     if x_axis_labels is not None:
#         print(f"x_axis_labels: {x_axis_labels}")
        
#         num_labels = len(x_axis_labels)
        
#         step_size = 1.0 / num_labels
#         half_step_size = step_size / 2.0
#         # use text to add the scale labels beneath the xticks
#         for j, scale in enumerate(x_axis_labels):
#             # plt.text(half_step_size + j * step_size, -0.35, scale, ha='center', va='top', fontsize=24, transform=plt.gca().transAxes)
#             index_of_scale = j % len(scales)
#             plt.text(half_step_size + j * step_size, -0.01, scale, ha='center', va='top', fontsize=38, transform=plt.gca().transAxes)
#             plt.text(half_step_size + j * step_size, -0.07, ['10 Agents-20 Tasks', '10 Agents-50 Tasks', '20 Agents-100 Tasks', '40 Agents-200 Tasks'][index_of_scale], ha='center', va='top', fontsize=34, transform=plt.gca().transAxes)
#     if ylabel_name in data_labels:
#         plt.ylabel(data_labels[ylabel_name], fontsize=38)
#     else:
#         plt.ylabel(ylabel_name, fontsize=38)
#     # set yticks to be 40pt
#     plt.yticks(fontsize=38)
#     handles, labels = plt.gca().get_legend_handles_labels()
#     # print(handles)
#     # print(labels)
#     # remove duplicates by converting to dict and back to list
#     by_label = dict(zip(labels, handles))
#     plt.legend(by_label.values(), by_label.keys(), loc='upper left', bbox_to_anchor=(1, 1.05))
#     return plt

# import pprint as pp
# import os

# def get_time_plots():
#     time_data = get_time_data()
#     pp.pprint(time_data)
    
#     # make a bar plot for time
#     plt = make_bar_plots(time_data, 0, title='Time vs Problem Set', xlabel='Problem Set', ylabel_name='Time (s)', log=True)
#     plt.savefig(f"figures/meta_analysis/time.png", bbox_inches='tight')
            
# get_time_plots()
