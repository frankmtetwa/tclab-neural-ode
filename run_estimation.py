import torch
import torch.optim as optim
import matplotlib.pyplot as plt
from torchdiffeq import odeint
import argparse
import sys
import os

# Add the src folder to the path to import local modules
sys.path.append(os.path.join(os.getcwd(), 'src'))
from tclab_ode.models import TCLabPhysicsODE
from tclab_ode.utils import load_tclab_data

def run_training(model, T_obs, t_obs, lr=0.01, epochs=1000, patience=50):
    """
    Standard training loop with early stopping.
    """
    optimizer = optim.Adam(model.parameters(), lr=lr)
    T0 = T_obs[0] # T0 shape: [2]
    
    best_loss = float('inf')
    best_state = None
    patience_counter = 0

    print(f'Starting estimation (Radiation: {model.include_radiation})....')
    for epoch in range(epochs):
        optimizer.zero_grad()
        T_pred = odeint(model, T0, t_obs) # T_pred shape: [N, 2]
        
        # Compute loss across both heaters
        loss = torch.mean((T_pred - T_obs)**2)
        loss.backward()
        optimizer.step()
        
        # Check for improvement
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            
        if epoch % 100 == 0:
            U_est = torch.abs(model.U).item()
            alpha1_est = torch.abs(model.alpha1).item()
            alpha2_est = torch.abs(model.alpha2).item()
            print(f'Epoch {epoch:4d} | Loss: {loss.item():.4f} | U: {U_est:.4f} | a1: {alpha1_est:.4f} | a2: {alpha2_est:.4f}')
            
        if patience_counter >= patience:
            print(f'Early stopping triggered at epoch {epoch}. Best Loss: {best_loss:.4f}')
            break
            
    if best_state is not None:
        model.load_state_dict(best_state)
    return model

def plot_results(model, df, T_obs, t_obs, filename='results.png'):
    with torch.no_grad():
        T0 = T_obs[0]
        T_pred = odeint(model, T0, t_obs)
        
    plt.rcParams['figure.dpi'] = 150
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    U_final = torch.abs(model.U).item()
    alpha1_final = torch.abs(model.alpha1).item()
    alpha2_final = torch.abs(model.alpha2).item()
    
    # Plot Heater 1
    ax1.plot(df['Time'], df['T1'], 'ro', label='Real T1', markersize=2)
    ax1.plot(df['Time'], T_pred[:, 0].detach().numpy() - 273.15, 'b-', label='Neural ODE T1', linewidth=2)
    ax1.set_ylabel('Temperature 1 (°C)')
    ax1.legend()
    
    # Plot Heater 2
    # Only plot real T2 if it exists in the original dataframe
    if 'T2' in df.columns:
        ax2.plot(df['Time'], df['T2'], 'go', label='Real T2', markersize=2)
    ax2.plot(df['Time'], T_pred[:, 1].detach().numpy() - 273.15, 'm-', label='Neural ODE T2', linewidth=2)
    ax2.set_ylabel('Temperature 2 (°C)')
    ax2.set_xlabel('Time (s)')
    ax2.legend()
    
    model_type = "Lumped (Rad)" if model.include_radiation else "Simple (Linear)"
    fig.suptitle(f'{model_type} Fit\nU={U_final:.3f}, a1={alpha1_final:.4f}, a2={alpha2_final:.4f}')
    
    plt.tight_layout()
    plt.savefig(filename)
    print(f"Plot saved to: {filename}")

def main():
    parser = argparse.ArgumentParser(description='TCLab Parameter Estimation')
    parser.add_argument('--data', type=str, default='tclab_data.csv', help='Path to data CSV')
    parser.add_argument('--lumped', action='store_true', help='Use non-linear model with radiation')
    parser.add_argument('--epochs', type=int, default=1500, help='Max training epochs')
    parser.add_argument('--patience', type=int, default=50, help='Early stopping patience')
    parser.add_argument('--output', type=str, default='estimation_results.png', help='Output filename')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.data):
        print(f"Error: Data file {args.data} not found.")
        sys.exit(1)
        
    t_obs, T_obs, Q_obs, df = load_tclab_data(args.data)
    
    # T_obs[0] is the ambient/initial temperature for both heaters
    # Assuming ambient is average of T1 and T2 at t=0 if T2 is measured
    Ta_initial = (T_obs[0, 0] + T_obs[0, 1]) / 2.0
    
    model = TCLabPhysicsODE(t_obs, Q_obs, Ta_initial, include_radiation=args.lumped)
    
    model = run_training(model, T_obs, t_obs, epochs=args.epochs, patience=args.patience)
    plot_results(model, df, T_obs, t_obs, filename=args.output)
    
    print("\n" + "="*40)
    print("Final Estimated Parameters:")
    print(f"U      : {torch.abs(model.U).item():.5f} W/m^2K")
    print(f"alpha1 : {torch.abs(model.alpha1).item():.5f} W/%")
    print(f"alpha2 : {torch.abs(model.alpha2).item():.5f} W/%")
    print("="*40)

if __name__ == "__main__":
    main()
