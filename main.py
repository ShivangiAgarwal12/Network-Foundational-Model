# -*- coding: utf-8 -*-
"""
Event Processor for Centralized Critic
Extracts and chronologically sorts network events from log files
"""
#%%
import pickle
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Dict
import config
from network_events import EventExtractor
#%%

def main():
    """Main function to extract and process events"""
    
    # Create extractor
    extractor = EventExtractor()
    
    # Extract all events
    events = extractor.extract_all_events()
    
    # Print summary
    extractor.print_event_summary(events, num_samples=30)
    
    # Save to file
    output_file = config.save_file
    extractor.save_events(events, output_file)
    
    return events


if __name__ == '__main__':
    events = main()
