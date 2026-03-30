# -*- coding: utf-8 -*-
"""
config for initializing hyperparameters 
"""
#%%
import numpy as np
#%%
#all hyperparameters
#state_dim [rcvd_pkt 6, estimates 4, age 1]
state_dim = 11
num_actions = 2
n = 1
batch_size = 64
episodes = 1000

#%%load orbit data
base_file = 'G:/My Drive/Offline_RL/ORBIT_RL/'
# orbit_read_data  = [base_file + '1nov/45_policy_ver2',\
#                         base_file + '1nov/45_always_ver2',\
#                             base_file + 'Experiment_set4/6Nov/45_3threshold_ver1',\
#                                 base_file + 'Experiment_set4/6Nov/45_2threshold_ver1',\
#                                 base_file + 'Experiment_set4/6Nov/45_1threshold',\
#                                    base_file + 'Experiment_set4/20Nov/45_5threshold',\
#                                      base_file +  'Experiment_set4/20Nov/45_25threshold']
    
orbit_read_data  = [base_file + '1nov/45_policy_ver2']
#%%
#start to see
start_real = 100

#end to see
end_real = 4000
#%%
#number of nodes to read data from ORBIT
nodes = list((45*np.ones(len(orbit_read_data))))
number_of_nodes = [int(x) for x in nodes]
#%% parameters for accessing data
load_data = base_file + '5oct/5_alwaysquery'
num_agents = 5
save_file = '/mnt/user-data/outputs/sorted_events_final.pickle'










