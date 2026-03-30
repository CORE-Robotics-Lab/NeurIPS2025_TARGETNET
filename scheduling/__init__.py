
import gym

gym.envs.register(
     id='SchedulingEnvironment-v4',
     entry_point='scheduling.environment:SchedulingEnvironment',
     max_episode_steps=1000,
)