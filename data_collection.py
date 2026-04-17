import tclab
import pandas as pd
import time
import matplotlib.pyplot as plt
import numpy as np

# Use tclab.TCLab() for REAL hardware
# Use tclab.TCLabModel() if you want to test the script without the board
Lab = tclab.TCLab

n_steps = 600  # 10 minutes (600 seconds)
data = []

# Setup real-time plot
plt.ion()  # Turn on interactive mode
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
fig.suptitle('TCLab Real-Time Step Response', fontsize=14)

# Initialize empty lists for plotting
time_data = []
temp1_data = []
temp2_data = []
heater1_data = []
heater2_data = []

# Create empty lines for plotting
line1, = ax1.plot([], [], 'r-', linewidth=2, label='T1 (Heater 1)')
line2, = ax1.plot([], [], 'g-', linewidth=2, label='T2 (Heater 2)')
line3, = ax2.plot([], [], 'b-', linewidth=2, label='Q1 (Power 1)', drawstyle='steps-post')
line4, = ax2.plot([], [], 'm-', linewidth=2, label='Q2 (Power 2)', drawstyle='steps-post')

# Configure plots
ax1.set_ylabel('Temperature (°C)')
ax1.set_xlabel('Time (s)')
ax1.legend(loc='upper left')
ax1.set_ylim(20, 80)

ax2.set_ylabel('Heater Power (%)')
ax2.set_xlabel('Time (s)')
ax2.legend(loc='upper left')
ax2.set_ylim(0, 100)

# Display current values on plot
info_text = ax1.text(0.02, 0.95, '', transform=ax1.transAxes, 
                     fontsize=10, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

with Lab() as lab:
    print(f"Connected to TCLab. Starting dual-heater experiment...")
    print("Heater 1: 0% -> 80% at 30s -> 0% at 400s")
    print("Heater 2: 0% -> 40% at 150s -> 0% at 500s")
    print("\nClose the plot window to stop early, or let it run for 10 minutes.\n")
    
    lab.Q1(0)
    lab.Q2(0)
    
    start_time = time.time()
    
    for i in range(n_steps):
        # Step changes for Heater 1
        if i == 30:
            lab.Q1(80)
            print(f"\n*** STEP CHANGE: Heater 1 set to 80% at {i}s ***\n")
        elif i == 400:
            lab.Q1(0)
            print(f"\n*** STEP CHANGE: Heater 1 turned OFF at {i}s ***\n")
            
        # Step changes for Heater 2
        if i == 150:
            lab.Q2(40)
            print(f"\n*** STEP CHANGE: Heater 2 set to 40% at {i}s ***\n")
        elif i == 500:
            lab.Q2(0)
            print(f"\n*** STEP CHANGE: Heater 2 turned OFF at {i}s ***\n")
        
        # Record data
        current_t1 = lab.T1
        current_t2 = lab.T2
        current_q1 = lab.Q1()
        current_q2 = lab.Q2()
        current_time = time.time() - start_time
        
        # Print to console
        print(f"Time {i:3d}s ({current_time:5.1f}s): T1={current_t1:5.1f}°C, T2={current_t2:5.1f}°C, Q1={current_q1:3.0f}%, Q2={current_q2:3.0f}%")
        data.append([i, current_time, current_t1, current_t2, current_q1, current_q2])
        
        # Store data for plotting
        time_data.append(current_time)
        temp1_data.append(current_t1)
        temp2_data.append(current_t2)
        heater1_data.append(current_q1)
        heater2_data.append(current_q2)
        
        # Update plots
        line1.set_data(time_data, temp1_data)
        line2.set_data(time_data, temp2_data)
        line3.set_data(time_data, heater1_data)
        line4.set_data(time_data, heater2_data)
        
        # Update axis limits
        if current_time > 60:
            ax1.set_xlim(current_time - 60, current_time + 5)
            ax2.set_xlim(current_time - 60, current_time + 5)
        else:
            ax1.set_xlim(0, 65)
            ax2.set_xlim(0, 65)
        
        # Update info text
        info_text.set_text(f'Time: {current_time:.1f}s\nT1: {current_t1:.1f}°C, T2: {current_t2:.1f}°C\nQ1: {current_q1:.0f}%, Q2: {current_q2:.0f}%')
        
        plt.pause(0.01)
        
        if not plt.fignum_exists(fig.number):
            print("\nPlot window closed. Stopping experiment early...")
            break
        
        time.sleep(1)

# Save to CSV
df = pd.DataFrame(data, columns=['Step', 'Time', 'T1', 'T2', 'Q1', 'Q2'])
df.to_csv('tclab_data.csv', index=False)

plt.ioff()
plt.show()

print("\n" + "="*50)
print("Experiment Complete!")
print("="*50)
print(f"Data saved to: tclab_data.csv")
print(f"Total samples: {len(df)}")
