#make sure that ortools is installed
#!pip install pulp ortools
import cvxpy as cp
import pandas as pd
import numpy as np

# Load start and end distributions
start_df = pd.read_csv('/content/SampleStart.csv')
end_df = pd.read_csv('/content/sampleEnd.csv')

# Extract the counts (assuming they are in the last column)
start_counts = start_df.iloc[:, -1].values.astype(int)
end_counts = end_df.iloc[:, -1].values.astype(int)
num_zones = len(start_counts)

# Convert distance matrix to miles
distance_matrix_miles = distance_matrix / 5280.0

# Decision Variables
# Since this is a transportation problem, the constraint matrix is totally unimodular.
# We can use continuous non-negative variables and the solver will naturally find integer solutions.
X = cp.Variable((num_zones, num_zones), nonneg=True)
U = cp.Variable(num_zones, nonneg=True)

# Objective Function: Minimize (Total Distance) + (Total Lost Fare)
# Using element-wise multiplication for matrices and vectors
objective_expr = cp.sum(cp.multiply(distance_matrix_miles, X)) + cp.sum(cp.multiply(fare_data, U))
objective = cp.Minimize(objective_expr)

# Constraints
constraints = [
    cp.sum(X, axis=1) <= start_counts,    # 1. Supply Constraint: Sum of taxis leaving i <= available
    cp.sum(X, axis=0) + U == end_counts   # 2. Demand Constraint: Sum of taxis arriving at j + unmet == required
]

# Initialize and solve the problem
prob = cp.Problem(objective, constraints)
prob.solve()

# Extract and print results
print(f"Optimization Status: {prob.status}")

if prob.status in ["optimal", "optimal_inaccurate"]:
    # Extract values and round to avoid minor floating point inaccuracies (e.g., 0.9999999 -> 1.0)
    X_val = np.round(X.value)
    U_val = np.round(U.value)

    total_distance = np.sum(distance_matrix_miles * X_val)
    total_fare_loss = np.sum(fare_data * U_val)
    total_unmet_taxis = np.sum(U_val)

    # Taxis moved: sum of X excluding the diagonal (taxis that stayed in their original zone)
    np.fill_diagonal(X_val, 0)
    total_taxis_moved = np.sum(X_val)

    print("-" * 40)
    print(f"Total Distance Travelled: {total_distance:,.2f} miles")
    print(f"Total Fare Loss from Unmet Demand: ${total_fare_loss:,.2f}")
    print(f"Total Taxis Relocated: {int(total_taxis_moved)}")
    print(f"Total Unmet Demand (Taxis Short): {int(total_unmet_taxis)}")
else:
    print("The solver could not find an optimal solution.")
