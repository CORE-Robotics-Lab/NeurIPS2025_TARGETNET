"""
author: Anonymous

Earliest Deadline First (EDF) is a scheduling algorithm that assigns tasks to agents based on the earliest deadline. The Improvement is that the agent will not be assigned to a task if the prerequisite task is not completed. This is a simple heuristic improvement that is meant to check how effective the learning models are.
"""
import sys
sys.path.append("..")

import numpy as np
import torch

from scheduling.environment import SchedulingEnvironment
from scheduling.agent import Agent
from scheduling.task import Task

class ImprovedEarliestDeadlineFirstAgent():
    def __init__(self):
        self.name = "Improved EDF"
        
    def set_environment(self, environment, rerun=False):
        pass
        
    def get_action(self, observation, greedy = True):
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
        prerequisite_tasks = observation['wait_time'].source_nodes
        dependent_tasks = observation['wait_time'].target_nodes
        # remove the dependent tasks from the unassigned tasks if the prerequisite is in the unassigned tasks
        feasible_tasks = [task for task in unassigned_tasks if task not in dependent_tasks or prerequisite_tasks[np.where(dependent_tasks == task)[0][0]] not in unassigned_tasks]
        
        task_assignment_indices = tasks[feasible_tasks]
        
        try:
            deadlines = observation['task'][:, 1][agent_to_task_assignments]
            task_assignment_id = np.argmin(deadlines)
        except:
            completion_times = agent_to_task_assignments.edge_features[task_assignment_indices] + observation['task_assignment'][task_assignment_indices]
            task_assignment_id = np.argmin(completion_times)
        task_id = feasible_tasks[task_assignment_id]
        
        return (task_id, agent_id), None, None, None
    