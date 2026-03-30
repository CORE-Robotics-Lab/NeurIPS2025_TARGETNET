"""
author: Anonymous
"""

import os
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)

import numpy as np
import torch
import torch.nn as nn

from scheduling.environment import SchedulingEnvironment
from scheduling.agent import Agent
from scheduling.task import Task

class EarliestDeadlineFirstAgent():
    def __init__(self):
        self.name = "EDF"
        
    def set_environment(self, environment, rerun=False):
        pass
    
    def get_action(self, observation, greedy=False):
        """
        Args:
            observation (dgl.DGLGraph): Observation graph
        Returns:
            int: Action
        """
        agent_times = observation['agent'][:, Agent.agent_current_makespan_index()]
        agent_id = np.argmin(agent_times)
        # EdgeInstance: agent_to_task_assignments with source_nodes, target_nodes, edge_features
        agent_to_task_assignments = observation['agent_to_task_assignment']
        # indices of the source nodes that are equal to agent id
        task_indices = np.where(agent_to_task_assignments.source_nodes == agent_id)[0]
        # the target nodes of the tasks that are assigned to the agent
        tasks = agent_to_task_assignments.target_nodes[task_indices]
        
        unassigned_tasks = observation['task_to_task_select'].source_nodes
        task_assignment_indices = tasks[unassigned_tasks]
        try:
            deadlines = observation['task'][:, 1][agent_to_task_assignments]
            task_assignment_id = np.argmin(deadlines)
        except:
            completion_times = agent_to_task_assignments.edge_features[task_assignment_indices] + observation['task_assignment'][task_assignment_indices]
            task_assignment_id = np.argmin(completion_times)
        task_id = unassigned_tasks[task_assignment_id]
        
        return (task_id, agent_id), None, None, None
        
    def get_agent(self, observation, greedy=False):
        """
        Args:
            observation (dgl.DGLGraph): Observation graph
        Returns:
            int: Agent
        """
        agent_times = observation['agent'][:, Agent.agent_current_makespan_index()]
        agent_id = np.argmin(agent_times)
        return agent_id, None, None, None
        
class EarliestDeadlineFirstAgentScheduler():
    def __init__(self):
        # super().init()
        self.name = "EDF_Agent"
        
    def forward(self, observation, memory=False):
        agent_times = observation['agent'][:, Agent.agent_current_makespan_index()]
        agent_id = np.argmin(agent_times)
        probability = np.zeros(len(agent_times))
        probability[agent_id] = 1.0
        return torch.tensor(probability), None, None, None
        # return agent_id, None, None, None
    
    def replay(self, g, nf, ef, mode):
        return None