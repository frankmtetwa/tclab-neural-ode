# TCLab Parameter Estimation using Physics-Informed Neural ODEs

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.13+-EE4C2C.svg)](https://pytorch.org/)

This repository implements a **Physics-Informed Neural Ordinary Differential Equation (Neural ODE)** to estimate the physical parameters of a Temperature Control Lab (TCLab) device. 

By integrating classical heat transfer principles (convection, radiation, and cross-heater coupling) with PyTorch's automatic differentiation, we can identify heat transfer coefficients ($U$) and heater gains ($\alpha$) from real-time experimental data.

## 🚀 Key Features

- **Advanced Dual-Heater Physics**: Models both $T_1$ and $T_2$, including the convective and radiative heat transfer *between* the two heat sinks.
- **Radiation Modeling**: Optional non-linear radiation term using the Stefan-Boltzmann Law ($T^4$ dependence).
- **Time-Aligned Interpolation**: Uses `torch.searchsorted` to handle discrete heater inputs within the continuous-time ODE solver.
- **Robust Training**: Includes **Early Stopping**, best-state restoration, and positivity constraints for physical parameters.

---

## 🧬 Physics & Methodology

The model solves the coupled energy balance equations for the two heaters:

$$m C_p \frac{dT_1}{dt} = U A (T_a - T_1) + U A_s (T_2 - T_1) + \epsilon \sigma A (T_a^4 - T_1^4) + \epsilon \sigma A_s (T_2^4 - T_1^4) + \alpha_1 Q_1$$

$$m C_p \frac{dT_2}{dt} = U A (T_a - T_2) + U A_s (T_1 - T_2) + \epsilon \sigma A (T_a^4 - T_2^4) + \epsilon \sigma A_s (T_1^4 - T_2^4) + \alpha_2 Q_2$$

Where:
- $U$: Overall heat transfer coefficient ($W/m^2K$) - **Estimated**
- $\alpha_1, \alpha_2$: Heater gains ($W/\%$) - **Estimated**
- $A, A_s$: Surface areas (to ambient and between sinks)
- $\epsilon, \sigma$: Emissivity and Stefan-Boltzmann constant

---

## 🛠️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/tclab-param-estimation.git
   cd tclab-param-estimation
   ```

2. **Setup Environment** (Conda recommended):
   ```bash
   conda env create -f environment.yml
   conda activate neural_ode
   ```
   *Alternatively, use `pip install -r requirements.txt`.*

---

## 📊 Usage

### 1. Data Collection
Record a dual-heater step response (requires hardware):
```bash
python data_collection.py
```
*A sample `tclab_data.csv` is included for testing.*

### 2. Parameter Estimation
Run the unified estimation script:

**Simple Model (Convection only):**
```bash
python run_estimation.py --epochs 1000 --output simple_fit.png
```

**Full Physics Model (Radiation + Convection):**
```bash
python run_estimation.py --lumped --epochs 1500 --output lumped_fit.png
```

---

## 📈 Final Estimation Results
In experimental runs, the model successfully identifies physical constants even from poor initial guesses:
- **Best Fit (Loss):** ~4.5 (MSE)
- **$U$ (Convection):** ~2.15 $W/m^2K$ (at a lower $\alpha$)
- **$\alpha_1$ (Heater 1):** ~0.0075 $W/\%$

The model demonstrates the classic **parameter co-linearity** between heater gain and cooling rate, finding the global minimum for the specific hardware unit tested.

---

## 📁 Project Structure

```text
├── src/tclab_ode/      # Core Physics-Informed Neural ODE logic
├── tests/              # Unit tests for model integrity
├── run_estimation.py   # Main entry point for parameter identification
├── data_collection.py  # Script for recording hardware data
├── Lab_C_Parameter_Estimation.pdf # Reference documentation
├── requirements.txt    # Pip dependencies
└── environment.yml     # Conda environment configuration
```

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
