# Network-Foundational-Model

# Event Processor - Updated for Per-Agent Ground Truth

## Overview

This updated event processor handles the correct folder structure where each agent has its own ground truth file in a separate folder.

## Folder Structure

Your data should be organized as follows:

```
data_folder/
├── ground_truth/
│   ├── 0_1024/
│   │   └── Updated_Ground_Truth.pickle
│   ├── 1_1024/
│   │   └── Updated_Ground_Truth.pickle
│   ├── 2_1024/
│   │   └── Updated_Ground_Truth.pickle
│   ├── 3_1024/
│   │   └── Updated_Ground_Truth.pickle
│   └── 4_1024/
│       └── Updated_Ground_Truth.pickle
├── 0_0_server_log.pickle
├── 1_0_server_log.pickle
├── 2_0_server_log.pickle
├── 3_0_server_log.pickle
├── 4_0_server_log.pickle
└── Car_IP.pickle
```

## What Changed

### Before (Old Version)
- Single `Updated_Ground_Truth.pickle` file
- Required timestamp matching to determine which entries belong to which agent
- Less reliable due to timestamp matching heuristics

### After (New Version)  
- Separate ground truth file for each agent in `ground_truth/{agent_id}_1024/`
- Direct mapping: each file already knows which agent it belongs to
- More reliable - no timestamp matching needed
- Cleaner code

## Usage

### Basic Usage

```python
from event_processor_final import EventExtractor

# Point to your data folder (parent of ground_truth/)
data_folder = '/path/to/your/data'

# Create extractor
extractor = EventExtractor(data_folder)

# Extract and sort all events
events = extractor.extract_all_events()

# Print summary
extractor.print_event_summary(events)

# Save to file
extractor.save_events(events, 'sorted_events.pickle')
```

### Loading Events

```python
import pickle

# Load previously extracted events
with open('sorted_events.pickle', 'rb') as f:
    events = pickle.load(f)

# Access event properties
for event in events[:10]:
    print(f"Time: {event.timestamp}")
    print(f"Type: {event.event_type.name}")  # E1, E2, E3, E4, or E5
    print(f"Agent: {event.agent_id}")        # 0-4
    print(f"Action: {event.action}")         # Agent's action
    print(f"Query bit: {event.query_bit}")   # 1 or 0
    print(f"Observation: {event.observation}") # 6-dim array
    print()
```

## Data Structure

### Ground Truth Entry (12 values)
```python
entry = [
    value_0,  # Observation[0] - e.g., RSSI
    value_1,  # Observation[1] - e.g., SNR
    value_2,  # Observation[2]
    value_3,  # Observation[3]
    value_4,  # Observation[4]
    value_5,  # Observation[5]
    seq_num,  # [6] Sequence number
    timestamp_1,  # [7] Timestamp
    flag,     # [8] Flag
    action,   # [9] Action taken by agent
    query_bit, # [10] Query bit (1=query, 0=no query)
    timestamp_sent  # [11] Timestamp sent from client
]
```

### Server Log Entry (13 values)
```python
entry = [
    value_0,  # Observation[0]
    value_1,  # Observation[1]
    value_2,  # Observation[2]
    value_3,  # Observation[3]
    value_4,  # Observation[4]
    value_5,  # Observation[5]
    seq_num,  # [6] Sequence number
    timestamp_server,  # [7] Timestamp at server
    value_8,  # [8] Some value
    flag,     # [9] Flag
    query_bit, # [10] Query bit received
    timestamp_client,  # [11] Timestamp sent from client
    timestamp_received  # [12] Timestamp received at server
]
```

### Event Class

```python
@dataclass
class Event:
    timestamp: float          # When event occurred
    event_type: EventType     # E1, E2, E3, E4, or E5
    agent_id: int            # 0-4
    observation: np.ndarray  # 6-dim observation
    action: int              # Action taken (-1 for E3/E4)
    query_bit: int           # 1 or 0
    sequence_num: int        # Sequence/counter number
```

## Event Types

- **E1**: Agent sends message WITH query (query_bit=1)
- **E2**: Agent sends message WITHOUT query (query_bit=0)
- **E3**: Server receives message WITH query
- **E4**: Server receives message WITHOUT query
- **E5**: Server response (not available in current data)

## Files

1. **event_processor_final.py**: Main processor with per-agent ground truth support
2. **test_event_processor.py**: Example usage script
3. **README_updated.md**: This file

## Troubleshooting

### No events extracted?

Check:
1. Folder structure matches expected format
2. File paths are correct
3. Ground truth files exist in `ground_truth/{agent_id}_1024/` folders
4. Server log files exist as `{agent_id}_0_server_log.pickle`

### Missing files warning?

The processor will print warnings for any missing files:
```
Agent 0: WARNING - File not found: /path/to/ground_truth/0_1024/Updated_Ground_Truth.pickle
```

Make sure your folder structure exactly matches the expected format.

## Next Steps

Once you have extracted events:

1. **For Critic Network**: Use chronologically sorted events as LSTM input
2. **For Actor Network**: Extract observations at decision instants
3. **For Training**: Combine events with rewards to create training samples

See the main README for more details on using events for training.