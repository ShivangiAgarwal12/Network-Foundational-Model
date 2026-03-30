# -*- coding: utf-8 -*-

"""
Event Processor for Centralized Critic - Final Version
Extracts and chronologically sorts network events from log files

Expected folder structure:
data_folder/
├── ground_truth/
│   ├── 0_1024/Updated_Ground_Truth.pickle
│   ├── 1_1024/Updated_Ground_Truth.pickle
│   ├── 2_1024/Updated_Ground_Truth.pickle
│   ├── 3_1024/Updated_Ground_Truth.pickle
│   └── 4_1024/Updated_Ground_Truth.pickle
├── 0_0_server_log.pickle
├── 1_0_server_log.pickle
├── 2_0_server_log.pickle
├── 3_0_server_log.pickle
├── 4_0_server_log.pickle
└── Car_IP.pickle
"""
#%%
import pickle
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Dict
from enum import Enum
import os
import config
import pdb
#%%

class EventType(Enum):
    """Network event types"""
    E1 = "SEND_WITH_QUERY"       # Agent sends message with query bit = 1
    E2 = "SEND_NO_QUERY"         # Agent sends message with query bit = 0  
    E3 = "RECEIVE_WITH_QUERY"    # Server receives message with query bit = 1
    E4 = "RECEIVE_NO_QUERY"      # Server receives message with query bit = 0
    E5 = "SERVER_RESPONSE"       # Server sends response back to agent

#%%
@dataclass
class Event:
    """Single network event with all relevant information"""
    timestamp: float          # When the event occurred (absolute time)
    event_type: EventType     # Type of event (E1-E5)
    agent_id: int            # Which agent (0-4 for 5 agents)
    observation: np.ndarray  # Agent's observation
    action: int              # Action taken (from ground truth if E1/E2)
    query_bit: int           # Query bit (1 or 0)
    sequence_num: int        # Sequence/counter number
    
    def __lt__(self, other):
        """For sorting by timestamp"""
        return self.timestamp < other.timestamp
    
    def __repr__(self):
        return (f"Event(t={self.timestamp:.6f}, type={self.event_type.name}, "
                f"agent={self.agent_id}, query={self.query_bit}, seq={self.sequence_num})")
    
    def to_dict(self):
        """Convert to dictionary for easy serialization"""
        return {
            'timestamp': self.timestamp,
            'event_type': self.event_type.name,
            'agent_id': self.agent_id,
            'observation': self.observation.tolist(),
            'action': self.action,
            'query_bit': self.query_bit,
            'sequence_num': self.sequence_num
        }


class EventExtractor:
    """Extracts events from pickle log files"""
    
    def __init__(self, data_folder: str = config.load_data):
        self.data_folder = data_folder
        self.num_agents = config.num_agents  
        
    def load_ground_truth_per_agent(self) -> Dict[int, List]:
        """
        Load ground truth files for each agent from separate folders
                
        Returns:
            Dictionary mapping agent_id to list of ground truth entries
        """
        ground_truth_data = {}
        
        for agent_id in range(self.num_agents):
            # Construct path: ground_truth/{agent_id}_1024/Updated_Ground_Truth.pickle
            gt_path = os.path.join(
                self.data_folder, 
                'ground_truth', 
                f'{agent_id}_1024', 
                'Updated_Ground_Truth.pickle'
            )
            
            if os.path.exists(gt_path):
                with open(gt_path, 'rb') as f:
                    ground_truth_data[agent_id] = pickle.load(f)
                print(f"  Agent {agent_id}: Loaded {len(ground_truth_data[agent_id])} ground truth entries")
            else:
                print(f"  Agent {agent_id}: WARNING - File not found: {gt_path}")
                ground_truth_data[agent_id] = []
        #pdb.set_trace()
        return ground_truth_data
    
    def load_server_logs(self) -> List[List]:
        """
        Load server log files for each agent
        
        Returns:
            List of server logs (one per agent)
        """
        server_logs = []
        server_log_folder = self.data_folder + '/final_logs_'+ str(self.num_agents) \
            + '/nodes_' + str(self.num_agents) +\
    '_padding_1024/'
        
        for agent_id in range(self.num_agents):
            filename = os.path.join(server_log_folder, f'{agent_id}.0_server_log.pickle')
            
            if os.path.exists(filename):
                with open(filename, 'rb') as f:
                    log = pickle.load(f)
                    server_logs.append(log)
                print(f"  Agent {agent_id}: Loaded {len(log)} server log entries")
            else:
                print(f"  Agent {agent_id}: WARNING - Server log not found: {filename}")
                server_logs.append([])
        #pdb.set_trace()
        return server_logs
    
    def load_car_ips(self) -> Dict:
        """Load agent IP mapping"""
        ip_file = os.path.join(self.data_folder, 'Car_IP.pickle')
        
        if os.path.exists(ip_file):
            with open(ip_file, 'rb') as f:
                car_ips = pickle.load(f)
            return car_ips
        else:
            print(f"  WARNING: Car_IP.pickle not found at {ip_file}")
            return {}
    
    def extract_send_events(self, ground_truth_data: Dict[int, List]) -> List[Event]:
        """
        Extract E1 and E2 events from ground truth (client-side sends)
        
        Ground truth entry structure (12 values):
            [0-5]: observations (RSSI, SNR, etc.)
            [6]: sequence number
            [7]: timestamp
            [8]: flag
            [9]: action
            [10]: query bit (1 = query, 0 = no query)
            [11]: timestamp sent from client
        
        Args:
            ground_truth_data: Dict mapping agent_id to ground truth entries
            
        Returns:
            List of E1/E2 send events
        """
        events = []
        
        for agent_id, entries in ground_truth_data.items():
            for entry in entries:
                # Extract fields
                observation = np.array(entry[0:6])   # First 6 values
                sequence_num = int(entry[6])         # Sequence number
                action = int(entry[9])               # Action
                query_bit = int(entry[10])           # Query bit
                timestamp_sent = float(entry[11])    # Timestamp sent
                
                # Determine event type based on query bit
                if query_bit == 1:
                    event_type = EventType.E1  # Send with query
                else:
                    event_type = EventType.E2  # Send without query
                
                events.append(Event(
                    timestamp=timestamp_sent,
                    event_type=event_type,
                    agent_id=agent_id,
                    observation=observation,
                    action=action,
                    query_bit=query_bit,
                    sequence_num=sequence_num
                ))
        #pdb.set_trace()
        return events
    
    def extract_receive_events(self, server_logs: List[List]) -> List[Event]:
        """
        Extract E3 and E4 events from server logs (server receives)
        
        Server log entry structure (13 values):
            [0-5]: observations
            [6]: sequence number
            [7]: timestamp at server
            [8]: some value
            [9]: flag
            [10]: query bit received (1 = query, 0 = no query)
            [11]: timestamp sent from client
            [12]: timestamp received at server
        
        Args:
            server_logs: List of server logs (one per agent)
            
        Returns:
            List of E3/E4 receive events
        """
        events = []
        
        for agent_id, server_log in enumerate(server_logs):
            for entry in server_log:
                # Extract fields
                observation = np.array(entry[0:6])    # First 6 values
                sequence_num = int(entry[6])          # Sequence number
                query_bit = int(entry[10])            # Query bit
                timestamp_received = float(entry[12]) # Timestamp received at server
                
                # Determine event type based on query bit
                if query_bit == 1:
                    event_type = EventType.E3  # Received with query
                else:
                    event_type = EventType.E4  # Received without query
                
                events.append(Event(
                    timestamp=timestamp_received,
                    event_type=event_type,
                    agent_id=agent_id,
                    observation=observation,
                    action=-1,  # No action at receive
                    query_bit=query_bit,
                    sequence_num=sequence_num
                ))
        pdb.set_trace()
        return events
    
    def extract_all_events(self) -> List[Event]:
        """
        Extract all events (E1, E2, E3, E4, E5) and sort chronologically
        
        Returns:
            Chronologically sorted list of all events
        """
        print("=" * 80)
        print("EXTRACTING NETWORK EVENTS - PER-AGENT GROUND TRUTH")
        print("=" * 80)
        
        print("\n1. Loading ground truth files (per agent)...")
        ground_truth_data = self.load_ground_truth_per_agent()
        total_gt = sum(len(entries) for entries in ground_truth_data.values())
        print(f"   Total ground truth entries: {total_gt}")
        
        print("\n2. Loading server log files...")
        server_logs = self.load_server_logs()
        total_server = sum(len(log) for log in server_logs)
        print(f"   Total server log entries: {total_server}")
        
        print("\n3. Loading agent IP mapping...")
        car_ips = self.load_car_ips()
        print(f"   Agent IPs: {car_ips}")
        
        print("\n4. Extracting send events (E1, E2)...")
        send_events = self.extract_send_events(ground_truth_data)
        print(f"   Extracted {len(send_events)} send events")
        
        print("\n5. Extracting receive events (E3, E4)...")
        receive_events = self.extract_receive_events(server_logs)
        print(f"   Extracted {len(receive_events)} receive events")
        
        # Note: E5 (server response) events would be extracted here if data available
        
        # Combine all events
        all_events = send_events + receive_events
        
        # Sort chronologically
        print("\n6. Sorting events chronologically...")
        all_events.sort()
        
        if len(all_events) > 0:
            print(f"\n   Total events: {len(all_events)}")
            print(f"   Time range: {all_events[0].timestamp:.6f} to {all_events[-1].timestamp:.6f}")
            print(f"   Duration: {all_events[-1].timestamp - all_events[0].timestamp:.2f} seconds")
        else:
            print("\n   WARNING: No events extracted! Check file paths.")
        
        return all_events
    
    def print_event_summary(self, events: List[Event], num_samples: int = 30):
        """Print detailed summary of events"""
        if len(events) == 0:
            print("\nNo events to summarize!")
            return
        
        print("\n" + "=" * 80)
        print("EVENT SUMMARY")
        print("=" * 80)
        
        # Count by type and agent
        event_counts = {}
        agent_counts = {}
        
        for event in events:
            # Count by type
            event_type = event.event_type.name
            event_counts[event_type] = event_counts.get(event_type, 0) + 1
            
            # Count by agent
            agent_counts[event.agent_id] = agent_counts.get(event.agent_id, 0) + 1
        
        print("\nEvent counts by type:")
        for event_type, count in sorted(event_counts.items()):
            print(f"  {event_type:20s}: {count:6d}")
        
        print("\nEvent counts by agent:")
        for agent_id in sorted(agent_counts.keys()):
            print(f"  Agent {agent_id}: {agent_counts[agent_id]:6d}")
        
        # Query bit statistics
        query_bits = [e.query_bit for e in events if e.query_bit >= 0]
        if query_bits:
            print(f"\nQuery bit statistics:")
            print(f"  Query bit = 1: {sum(query_bits)} events")
            print(f"  Query bit = 0: {len(query_bits) - sum(query_bits)} events")
        
        # Action statistics (from E1/E2 events)
        actions = [e.action for e in events if e.action >= 0]
        if actions:
            unique_actions = set(actions)
            print(f"\nAction statistics (from send events):")
            for action in sorted(unique_actions):
                count = actions.count(action)
                print(f"  Action {action}: {count} events")
        
        # Show sample events
        print(f"\nFirst {num_samples} events (chronologically):")
        print("-" * 80)
        for i, event in enumerate(events[:num_samples]):
            print(f"{i:3d}. {event}")
        
        # Time between events
        if len(events) > 1:
            time_diffs = [events[i+1].timestamp - events[i].timestamp 
                         for i in range(min(1000, len(events)-1))]
            print(f"\nTime between events (first 1000):")
            print(f"  Mean: {np.mean(time_diffs):.6f} seconds")
            print(f"  Min:  {np.min(time_diffs):.6f} seconds")
            print(f"  Max:  {np.max(time_diffs):.6f} seconds")
            print(f"  Std:  {np.std(time_diffs):.6f} seconds")
    
    def save_events(self, events: List[Event], output_file: str):
        """Save events to pickle file"""
        with open(output_file, 'wb') as f:
            pickle.dump(events, f)
        print(f"\nSaved {len(events)} events to: {output_file}")


