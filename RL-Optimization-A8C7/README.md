# RL-Optimization
This repository contains the code for training and inference of a Deep MCTS-based reinforcement learning approach for numerical optimization. It includes training on a subset of the Rosenbrock family of functions, inference on four different functions, and a comparison with traditional gradient descent methods.


## Installation

Clone the repository and navigate into the project directory, then install the required dependencies. It is recommended to use a virtual environment (venv or conda).

    pip install -r requirements.txt

## Evaluation Workflow

To ensure a statistically fair comparison, both the RL agent and the traditional methods must utilize identical starting coordinates. The evaluation follows a mandatory two-step workflow.

### Step 1: Generate Initial States (RL Inference)

Run the RL evaluation script for the desired function. The agent will perform inference using the pre-trained .pt weights. This script automatically saves the initial coordinates of every test episode to a CSV file.

    # Example: Running inference for the Ackley function
    python Deterministic_Setting/Evaluation/Ackley/rl_ackley.py

This produces initial_states_ackley.csv in the local directory.

### Step 2: Benchmark Traditional Methods

Once the CSV is generated, run the corresponding traditional methods script. It will read the starting positions from the CSV and execute the benchmark.

    # Example: Running traditional benchmarks for Ackley
    python Deterministic_Setting/Evaluation/Ackley/traditionalmethods_ackley.py

## Repository Structure

    Deterministic_Setting/        Standard optimization benchmarks
        Training/                 Training scripts and saved model weights (.pt)
        Evaluation/               RL inference scripts and traditional GD scripts,
                                  organized by function (Ackley, Beale, Bukin, 3 Hump Camel)

    Stochastic_Setting/           Optimization benchmarks with added Gaussian noise
                                  in state transitions
        Training/                 Training scripts and saved model weights (.pt)
        Evaluation/               RL inference scripts and traditional GD scripts,
                                  organized by function (Ackley, Beale, Bukin, 3HC)

    requirements.txt              List of required Python packages
    .gitignore                    
