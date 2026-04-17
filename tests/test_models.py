import torch
import sys
import os

# Add the src folder to the path
sys.path.append(os.path.join(os.getcwd(), 'src'))
from tclab_ode.models import TCLabPhysicsODE

def test_model_forward():
    """
    Test if the model forward pass works and returns expected shapes for dual heaters.
    """
    t_obs = torch.linspace(0, 100, 10)
    # Dual heaters: Q_obs shape should be [N, 2]
    Q_obs = torch.ones(10, 2) * 50.0
    # Initial state T0: [T1, T2]
    T0 = torch.tensor([298.15, 298.15])
    
    model = TCLabPhysicsODE(t_obs, Q_obs, 298.15)
    
    # Test a single derivative evaluation
    dTdt = model.forward(torch.tensor(5.0), T0)
    
    assert isinstance(dTdt, torch.Tensor)
    assert dTdt.shape == T0.shape
    print("Forward pass test passed!")

def test_model_radiation():
    """
    Verify radiation term changes the derivative.
    """
    t_obs = torch.linspace(0, 100, 10)
    Q_obs = torch.ones(10, 2) * 0.0 # No heater
    T0 = torch.tensor([350.15, 350.15]) # Hot
    
    model_simple = TCLabPhysicsODE(t_obs, Q_obs, 298.15, include_radiation=False)
    model_rad = TCLabPhysicsODE(t_obs, Q_obs, 298.15, include_radiation=True)
    
    dTdt_simple = model_simple.forward(torch.tensor(5.0), T0)
    dTdt_rad = model_rad.forward(torch.tensor(5.0), T0)
    
    # Radiation should increase cooling (more negative dTdt for both heaters)
    assert dTdt_rad[0] < dTdt_simple[0]
    assert dTdt_rad[1] < dTdt_simple[1]
    print("Radiation logic test passed!")
