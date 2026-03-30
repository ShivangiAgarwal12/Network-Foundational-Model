# -*- coding: utf-8 -*-
"""
load files/data
"""
#%%
import numpy as np
import pandas as pd
import pickle5 as pickle
import math
import matplotlib.pyplot as plt
import torch
import pdb
import os
import util as ut
# import seaborn as sns
import config 
import torch.nn as nn
import random
from copy import deepcopy
use_cuda = torch.cuda.is_available()
device   = torch.device("cuda:0" if use_cuda else "cpu")
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
m = torch.nn.Sigmoid()
import pdb
import h5py
#%%
Number_of_Rows=10000
steps = Number_of_Rows

#%%reward from behavior policy
def test_beh_policy(a, file_name,num_nodes):

    '''
    read policy from ran data and calculate Q(s,a) (expected rewards)
    return : state from ORBIT data, expected reward
    the queries returned have estimates at tracking agent and ground truth of tracked agent
    '''
    
    file_name_load = file_name
    # config.orbit_read_data
    # file_name_load = '30oct/40_always_model_ver1'
    number_nodes = num_nodes
   
    results_dir = file_name_load + '/ground_truth'
    # results_dir = "./new_query/ground_truth"
    exp_set_up_dir = os.listdir(results_dir)
    exp_set_up_dir.sort()
    data_dict = {}
    
    #read files
    for e in exp_set_up_dir:
    # pdb.set_trace()
        data_dict[e] = {"BT": np.empty((steps)),
                        "Model_Output": np.empty(steps),
                        "Module_Picked": np.empty( steps),
                        "ST": np.empty(steps),
                        "TP": np.empty( steps),
                        "TS": np.empty( steps),
                        "Updated_Ground_Truth": np.empty( steps),
                        "received_pkt_client" : np.empty(steps), 
                        "msg_rcvd" : np.empty(steps),
                        "estimates" : np.empty(steps)}
        
    for e in exp_set_up_dir:
        exp_path = results_dir + "/" + e
        exp_data_l = os.listdir(exp_path)
        for d in exp_data_l:
            index_file = exp_path + "/" + d
            with open(index_file, "rb") as input_file:
                data = pickle.load(input_file)
            index_dict = d.split(".")[0]
            # pdb.set_trace()
            data_dict[e][index_dict] = data
            
            
    server_dir =  file_name_load + '/final_logs_'+ str(number_nodes) + '/nodes_' + str(number_nodes) +\
    '_padding_1024'
    exp_set_up_dir_server = os.listdir(server_dir)
    server_node =[]
    
    server_node.sort()
    data_dict_server = {}
    
    
    server_path= server_dir
      
    obj   = pd.read_pickle(server_path + '/Car_IP.pickle')
    
    for i in exp_set_up_dir_server:
        # pdb.set_trace()
        if i!='Car_IP.pickle' and i!= '77.0_server_log.pickle':
            index_file = server_path + "/" + str(i)
            with open(index_file, "rb") as input_file:
                data = pickle.load(input_file)
            # int(i.split("_")[0])
            data_dict_server[int(float(i.split("_")[0]))] = data
            
     #start by reading age  
    # pdb.set_trace()
    
    id_cach = []
    avg_age_hist = []
    tracks_id = []
    
    age_return = []
    action_return = []
    
    for i in range(len(list(data_dict.keys()))):
        # pdb.set_trace()
        lstm_1 = data_dict[list(data_dict.keys())[i]]['Model_Output']
        updated_obj_1 = data_dict[list(data_dict.keys())[i]]['Updated_Ground_Truth']
        pick_model = data_dict[list(data_dict.keys())[i]]['Module_Picked']
        
        b = len(updated_obj_1)
        # pdb.set_trace()
        track_id = int(list(data_dict.keys())[i].split('_')[0])
        age_1, dead_nodes = ut.Age_Calculator(lstm_1, updated_obj_1,track_id,\
                                                                     track_id+1, id_cach, \
                                                                         pick_model[-1],\
                                                                             tracks_id, \
                                                                                 a, b)
     
       
    #this is only to get dead nodes out
    dead_age= ut.calc_estimates(data_dict, data_dict_server, dead_nodes)
        
    
    # calc_estimates(data_dict, data_dict_server, dead_nodes)
    grounds_recalculate, est_recalculate,  action_queried, error_step_recal,\
       rewards_step, rcvd_pkt = \
        ut.error_recalculate(data_dict, data_dict_server, dead_nodes, dead_age)
    
    #dictionary with states and rewards as well
    #queries - estimates and received packet, age_1 - age, 
    #ground truthm estimate, estimation error, age , age from age funct and data dict
    # return gt,est,age_est, age_1, data_dict, estimation_error_full, est_array
    return grounds_recalculate, est_recalculate,  action_queried, error_step_recal,\
        rewards_step, rcvd_pkt
#%%clean data
def clean_data(grounds, estimates_ret,queried_action, rewards_per_step, rcvd_pkts):
    mask = ~(np.all(grounds == -999, axis=(1, 2)))
    grounds_new = grounds[mask]
    estimates_ret_new = estimates_ret[mask]
    queried_action_new = queried_action[mask]
    rewards_per_step_new = rewards_per_step[mask]
    rcvd_pkts_new = rcvd_pkts[mask]
    return grounds_new, estimates_ret_new, queried_action_new, rewards_per_step_new,\
        rcvd_pkts_new
#%%load and save data
#test_beh_policy is in load_data
def load_save_data():
    all_states = []
    all_states_next = []
    all_rewards = []
    all_actions = []
    for i in range(len(config.orbit_read_data)):
        
        #grounds is ground truth, this should be the one used to calculate estimate
        grounds, estimates_ret,  queried_action, \
                estimates_step_realdata, rewards_per_step,\
                    rcvd_pkts = test_beh_policy(config.start_real,\
                                                                  config.orbit_read_data[i],\
                                                                     config.number_of_nodes[i])
        
        #clean rows with -999, function in laod_data
        grounds_new, estimates_ret_new, queried_action_new, rewards_per_step_new,\
        rcvd_pkts_new = clean_data(grounds, estimates_ret,queried_action, rewards_per_step, rcvd_pkts)
        #load data in buffer, n step also
        	# Replay Buffer from trainer 
        states = np.concatenate([rcvd_pkts_new[:,1:,:], \
       		estimates_ret_new[:,1:,:], grounds_new[:,1:,6:]], axis=-1)
        
        states_next = np.concatenate([rcvd_pkts_new[:,1:,:], \
        estimates_ret_new[:,1:,:], grounds_new[:,1:,6:]], axis=-1)
            
        all_states.append(states)          # shape: (N_i, state_dim)
        all_actions.append(queried_action)        # shape: (N_i,)
        all_rewards.append(rewards_per_step)        # shape: (N_i,)
        all_states_next.append(states_next)  # shape: (N_i, state_dim)
        # all_terminals.append(data['terminals']) 
    pdb.set_trace()        
    states      = np.concatenate(all_states, axis=0)
    actions     = np.concatenate(all_actions, axis=0)
    rewards_step     = np.concatenate(all_rewards, axis=0)
    next_states = np.concatenate(all_states_next, axis=0)
        
            
        # state_add = states.reshape(-1, config.state_dim)     # shape: (55000, 10)
        # pdb.set_trace()
        # states_next_add = states_next.reshape(-1, config.state_dim)
        # actions = queried_action.reshape(-1, 1)
        # rewards = rewards_per_step.reshape(-1,1)
        
    #save data
    with h5py.File("final_offline_dataset.hdf5", "w") as f:
        f.create_dataset("states", data=states, compression="gzip")
        f.create_dataset("actions", data=actions, compression="gzip")
        f.create_dataset("rewards", data=rewards_step, compression="gzip")
        f.create_dataset("next_states", data=next_states, compression="gzip")
    return 
    
    	
        

        
    