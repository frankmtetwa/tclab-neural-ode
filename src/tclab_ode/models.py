import torch
import torch.nn as nn

class TCLabPhysicsODE(nn.Module):
    """
    Physics-Informed Neural ODE model for the TCLab device.
    Supports both a simple linear model and a lumped non-linear model with radiation,
    now extended to dual heaters (T1, T2) based on the laboratory's energy balance.
    """
    def __init__(self, t_obs, Q_obs, Ta_initial, include_radiation=False):
        super().__init__()
        # Parameters to estimate
        self.U = nn.Parameter(torch.tensor([12.0]))        # heat transfer coeff
        self.alpha1 = nn.Parameter(torch.tensor([0.0200])) # heater 1 gain
        self.alpha2 = nn.Parameter(torch.tensor([0.0150])) # heater 2 gain
        
        # Fixed physical constants from the PDF
        self.A = 1e-3              # area not between heat sinks (m^2)
        self.As = 2e-4             # area between heat sinks (m^2)
        self.mCp = 2.0             # mass * heat capacity (J/K)
        self.Ta = Ta_initial       # ambient temperature (K)
        self.epsilon = 0.9         # emissivity
        self.sigma = 5.67e-8       # Stefan-Boltzmann (W/m^2K^4)
        
        # Observation data for interpolation
        self.t_obs = t_obs
        self.Q_obs = Q_obs         # Shape: [N, 2] for Q1 and Q2
        self.include_radiation = include_radiation
        
    def forward(self, t, T_state):
        # T_state is expected to be [T1, T2]
        T1, T2 = T_state[..., 0], T_state[..., 1]
        
        # Interpolate the heater values Q1, Q2 at the current time t
        idx = torch.searchsorted(self.t_obs, t).clamp(0, len(self.Q_obs) - 1)
        Q = self.Q_obs[idx] # Shape: [2]
        Q1, Q2 = Q[..., 0], Q[..., 1]
        
        # Ensure parameters remain positive during optimization and are 0-dim
        U_pos = torch.abs(self.U).squeeze()
        alpha1_pos = torch.abs(self.alpha1).squeeze()
        alpha2_pos = torch.abs(self.alpha2).squeeze()
        
        # Linear Convection Terms
        # Heat loss to ambient
        conv1_ambient = U_pos * self.A * (self.Ta - T1)
        conv2_ambient = U_pos * self.A * (self.Ta - T2)
        
        # Heat transfer between the two sinks
        conv1_cross = U_pos * self.As * (T2 - T1)
        conv2_cross = U_pos * self.As * (T1 - T2)
        
        # Sum convective and heater parts
        dT1dt = (conv1_ambient + conv1_cross + alpha1_pos * Q1) / self.mCp
        dT2dt = (conv2_ambient + conv2_cross + alpha2_pos * Q2) / self.mCp
        
        # Radiation term (if enabled)
        if self.include_radiation:
            rad1_ambient = self.epsilon * self.sigma * self.A * (self.Ta**4 - T1**4)
            rad2_ambient = self.epsilon * self.sigma * self.A * (self.Ta**4 - T2**4)
            
            rad1_cross = self.epsilon * self.sigma * self.As * (T2**4 - T1**4)
            rad2_cross = self.epsilon * self.sigma * self.As * (T1**4 - T2**4)
            
            dT1dt += (rad1_ambient + rad1_cross) / self.mCp
            dT2dt += (rad2_ambient + rad2_cross) / self.mCp
            
        # Return stacked derivatives
        return torch.stack([dT1dt, dT2dt], dim=-1)
