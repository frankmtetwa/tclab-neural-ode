import torch
import pandas as pd

def load_tclab_data(file_path):
    """
    Load data from CSV and return as torch tensors.
    Supports both single-heater (legacy) and dual-heater datasets.
    """
    df = pd.read_csv(file_path)
    t_obs = torch.tensor(df['Time'].values, dtype=torch.float)
    
    # Load T1 and Q1 (always present)
    T1 = df['T1'].values + 273.15
    Q1 = df['Q1'].values
    
    # Load T2 and Q2 if they exist, otherwise assume ambient and off
    if 'T2' in df.columns:
        T2 = df['T2'].values + 273.15
    else:
        T2 = [T1[0]] * len(T1)  # Assume T2 stays at ambient
        
    if 'Q2' in df.columns:
        Q2 = df['Q2'].values
    else:
        Q2 = [0.0] * len(Q1)
        
    # Combine into shape [N, 2]
    T_obs = torch.tensor(list(zip(T1, T2)), dtype=torch.float32)
    Q_obs = torch.tensor(list(zip(Q1, Q2)), dtype=torch.float32)
    
    return t_obs, T_obs, Q_obs, df
