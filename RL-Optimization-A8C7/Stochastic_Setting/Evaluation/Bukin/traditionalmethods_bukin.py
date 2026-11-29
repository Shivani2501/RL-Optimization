import csv
import math
import numpy as np
import time

# Configuration
PATH = 'initial_states_bukin.csv'
num_tests = 1000
epsilon = 0.2
opt_x, opt_y = -10.0, 1.0
noise_std = 0.01  

# Initialize empty lists
x_list = []
y_list = []

# Read CSV file
with open(PATH, 'r') as csvfile:
    reader = csv.reader(csvfile)
    next(reader)  # Skip header row
    for row in reader:
        x_list.append(float(row[1]))  # X column
        y_list.append(float(row[2]))  # Y column

print(f"Loaded {len(x_list)} test cases from {PATH}")

def func(x, y):
    term1 = 100 * math.sqrt(abs(y - 0.01 * x**2))
    term2 = 0.01 * abs(x + 10)
    return term1 + term2

def gradient(x, y):
    # Singularity handling provided in source logic
    if y == 0.01 * x**2:
        y += 0.001
    if x == -10:
        x += 0.001
    
    common = 50 / (math.sqrt(abs(y - 0.01 * x**2)))
    
    if (y - 0.01 * x**2) > 0:
        t1x = -0.02 * x
        t1y = 1
    else:
        t1x = 0.02 * x
        t1y = -1

    if (x + 10) > 0:
        t2x = 1
    else:
        t2x = -1
        
    grad_x = common * t1x + 0.01 * t2x
    grad_y = common * t1y
    return grad_x, grad_y

# ---------------------------------------------------------------------------
# BARZILAI BORWEIN 2 (BB2)
# ---------------------------------------------------------------------------
print("\nEvaluating Barzilai-Borwein 2 (BB2)...")
max_steps = 10000
success_count = 0
steps_taken = []
success_steps = []
start_time = time.time()

for x_init, y_init in zip(x_list, y_list):
    x, y = x_init, y_init
    x_prev, y_prev = x, y
    gx_p, gy_p = gradient(x_prev, y_prev)
    grad_prev = np.array([gx_p, gy_p])

    for step in range(1, max_steps + 1):
        gx, gy = gradient(x, y)
        grad = np.array([gx, gy])
        delta_x = np.array([x - x_prev, y - y_prev])
        delta_g = grad - grad_prev

        if np.linalg.norm(delta_g) > 1e-8 and np.dot(delta_x, delta_g) > 1e-8:
            gamma = np.linalg.norm(delta_x)**2 / np.dot(delta_x, delta_g)
            gamma = np.clip(gamma, 0.001, 1000)
        else:
            gamma = 0.01

        x_prev, y_prev = x, y
        grad_prev = grad

        x -= gamma * grad[0]
        y -= gamma * grad[1]
        

        if abs(x - opt_x) < epsilon and abs(y - opt_y) < epsilon:
            success_count += 1
            success_steps.append(step)
            steps_taken.append(step)
            break
        x += np.random.normal(0, noise_std)
        y += np.random.normal(0, noise_std)
        x, y = np.clip(x, -20, 20), np.clip(y, -20, 20)
    else:
        steps_taken.append(max_steps)

total_time = time.time() - start_time
print(f"Total Successes: {success_count}/{num_tests}")
print(f"Average Steps Overall: {np.mean(steps_taken):.2f} +/- {np.std(steps_taken):.2f}")
print(f"Average Steps for Success: {np.mean(success_steps):.2f}" if success_steps else "No Successes")
print(f"Time Taken: {total_time:.2f} seconds")

# ---------------------------------------------------------------------------
# BARZILAI BORWEIN 1 (BB1)
# ---------------------------------------------------------------------------
print("\nEvaluating Barzilai-Borwein 1 (BB1)...")
max_steps = 10000
success_count = 0
steps_taken = []
success_steps = []
start_time = time.time()

for x_init, y_init in zip(x_list, y_list):
    x, y = x_init, y_init
    x_prev, y_prev = x, y
    gx_p, gy_p = gradient(x_prev, y_prev)
    grad_prev = np.array([gx_p, gy_p])

    for step in range(1, max_steps + 1):
        gx, gy = gradient(x, y)
        grad = np.array([gx, gy])
        delta_x = np.array([x - x_prev, y - y_prev])
        delta_g = grad - grad_prev

        if np.linalg.norm(delta_g) > 1e-8:
            gamma = np.dot(delta_x, delta_g) / np.linalg.norm(delta_g)**2
        else:
            gamma = 0.01

        x_prev, y_prev = x, y
        grad_prev = grad

        x -= gamma * grad[0]
        y -= gamma * grad[1]

        if abs(x - opt_x) < epsilon and abs(y - opt_y) < epsilon:
            success_count += 1
            success_steps.append(step)
            steps_taken.append(step)
            break
        x += np.random.normal(0, noise_std)
        y += np.random.normal(0, noise_std)
        x, y = np.clip(x, -20, 20), np.clip(y, -20, 20)
    else:
        steps_taken.append(max_steps)

total_time = time.time() - start_time
print(f"Total Successes: {success_count}/{num_tests}")
print(f"Average Steps Overall: {np.mean(steps_taken):.2f} +/- {np.std(steps_taken):.2f}")
print(f"Average Steps for Success: {np.mean(success_steps):.2f}" if success_steps else "No Successes")
print(f"Time Taken: {total_time:.2f} seconds")

# ---------------------------------------------------------------------------
# STEEPEST DESCENT
# ---------------------------------------------------------------------------
print("\nEvaluating Steepest Descent...")
max_steps = 133  # Retained as per instructions for Bukin
alpha_sd = 0.1
beta_sd = 0.5
func_evals_per_step_list = []
success_count = 0
steps_taken = []
success_steps = []
start_time = time.time()

for x_init, y_init in zip(x_list, y_list):
    x, y = x_init, y_init
    test_func_evals = 0
    for step in range(1, max_steps + 1):
        gx, gy = gradient(x, y)
        grad = np.array([gx, gy])
        d = -grad
        gamma = 1.0
        current_val = func(x, y)
        test_func_evals += 1

        while func(x + gamma * d[0], y + gamma * d[1]) > current_val + alpha_sd * gamma * np.dot(grad, d):
            gamma *= beta_sd
            test_func_evals += 1

        x = x + gamma * d[0]
        y = y + gamma * d[1]

        if abs(x - opt_x) < epsilon and abs(y - opt_y) < epsilon:
            success_count += 1
            success_steps.append(step)
            steps_taken.append(step)
            func_evals_per_step_list.append(test_func_evals / step)
            break

        x += np.random.normal(0, noise_std)
        y += np.random.normal(0, noise_std)
        x, y = np.clip(x, -20, 20), np.clip(y, -20, 20)
    else:
        steps_taken.append(max_steps)
        func_evals_per_step_list.append(test_func_evals / max_steps)

total_time = time.time() - start_time
print(f"Success Rate: {(success_count / num_tests * 100):.2f}%")
print(f"Average Function Evaluations per Step: {np.mean(func_evals_per_step_list):.2f}")
print(f"Total Successes: {success_count}/{num_tests}")
print(f"Average Steps Overall: {np.mean(steps_taken):.2f} +/- {np.std(steps_taken):.2f}")
print(f"Average Steps for Success: {np.mean(success_steps):.2f}" if success_steps else "No Successes")
print(f"Time Taken: {total_time:.2f} seconds")

# ---------------------------------------------------------------------------
# QUASI NEWTON (BFGS)
# ---------------------------------------------------------------------------
print("\nEvaluating Quasi-Newton (BFGS)...")
max_steps = 10000
clip_bounds = (-20, 20)
success_count = 0
success_steps = []
steps_taken = []
start_time = time.time()

for x_init, y_init in zip(x_list, y_list):
    x, y = x_init, y_init
    grad_prev = np.array(gradient(x, y))
    H_inv = np.eye(2)

    for step in range(1, max_steps + 1):
        direction = -H_inv @ grad_prev
        x_new = np.clip(x + direction[0], *clip_bounds)
        y_new = np.clip(y + direction[1], *clip_bounds)

        try:
            grad_new = np.array(gradient(x_new, y_new), dtype=float)
        except Exception:
            H_inv = np.eye(2)
            grad_new = grad_prev.copy()

        s = np.array([x_new - x, y_new - y], dtype=float)
        y_vec = grad_new - grad_prev
        denom = np.dot(y_vec, s)

        if denom > 1e-8:
            rho = 1.0 / denom
            I = np.eye(2)
            H_inv = (I - rho * np.outer(s, y_vec)) @ H_inv @ (I - rho * np.outer(y_vec, s)) + rho * np.outer(s, s)
            H_inv = np.nan_to_num(H_inv, nan=1.0, posinf=1e3, neginf=1e3)
            try:
                eigvals = np.linalg.eigvalsh(H_inv)
                if np.any(eigvals <= 1e-6): H_inv = np.eye(2)
            except np.linalg.LinAlgError: H_inv = np.eye(2)
        else:
            H_inv = np.eye(2)

        x, y = x_new, y_new
        grad_prev = grad_new

        if abs(x - opt_x) < epsilon and abs(y - opt_y) < epsilon:
            success_count += 1
            success_steps.append(step)
            steps_taken.append(step)
            break
        x += np.random.normal(0, noise_std)
        y += np.random.normal(0, noise_std)
        x, y = np.clip(x, -20, 20), np.clip(y, -20, 20)
    else:
        steps_taken.append(max_steps)

total_time = time.time() - start_time
print(f"Total Successes: {success_count}/{num_tests}")
print(f"Success Rate: {(100 * success_count / num_tests):.2f}%")
print(f"Average Steps Overall: {np.mean(steps_taken):.2f} +/- {np.std(steps_taken):.2f}")
print(f"Average Steps for Success: {np.mean(success_steps):.2f}" if success_steps else "No Successes")
print(f"Time Taken: {total_time:.2f} seconds")

# ---------------------------------------------------------------------------
# ADAM
# ---------------------------------------------------------------------------
print("\nEvaluating Adam Optimizer...")
alpha_adam = 0.01
beta1, beta2 = 0.9, 0.999
eps_adam = 1e-8
max_steps = 10000
success_count = 0
success_steps = []
steps_taken = []
start_time = time.time()

for x_init, y_init in zip(x_list, y_list):
    x, y = x_init, y_init
    m = np.zeros(2)
    v = np.zeros(2)

    for step in range(1, max_steps + 1):
        try:
            grad = np.array(gradient(x, y), dtype=float)
        except Exception:
            steps_taken.append(max_steps)
            break

        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * (grad ** 2)
        m_hat = m / (1 - beta1 ** step)
        v_hat = v / (1 - beta2 ** step)

        delta = -alpha_adam * m_hat / (np.sqrt(v_hat) + eps_adam)
        x = x + delta[0]
        y = y + delta[1]

        if abs(x - opt_x) < epsilon and abs(y - opt_y) < epsilon:
            success_count += 1
            success_steps.append(step)
            steps_taken.append(step)
            break
        x += np.random.normal(0, noise_std)
        y += np.random.normal(0, noise_std)
        x, y = np.clip(x, -20, 20), np.clip(y, -20, 20)
    else:
        steps_taken.append(max_steps)

total_time = time.time() - start_time
print(f"Total Successes: {success_count}/{num_tests}")
print(f"Success Rate: {(100 * success_count / num_tests):.2f}%")
print(f"Average Steps Overall: {np.mean(steps_taken):.2f} +/- {np.std(steps_taken):.2f}")
print(f"Average Steps for Success: {np.mean(success_steps):.2f}" if success_steps else "No Successes")
print(f"Time Taken: {total_time:.2f} seconds")