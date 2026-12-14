import numpy as np
import scipy
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def my_system(t, x):
    Nn, Ns, Nc, Sn, Ss, Sc, Cn, Cs, Cc, V = x
    gamma = 1.5
    f_bar = Sn + Ss + Sc + gamma * (Cn + Cs + Cc)
    # define 10D logistic model (N hosts and V have fitness 0, S have 1, C have gamma)
    dNn_dt = Nn * (0 - f_bar)
    dNs_dt = Ns * (0 - f_bar)
    dNc_dt = Nc * (0 - f_bar)
    dSn_dt = Sn * (1 - f_bar)
    dSs_dt = Ss * (1 - f_bar)
    dSc_dt = Sc * (1 - f_bar)
    dCn_dt = Cn * (gamma - f_bar)
    dCs_dt = Cs * (gamma - f_bar)
    dCc_dt = Cc * (gamma - f_bar)
    dV_dt = V * (0 - f_bar)
    return [dNn_dt, dNs_dt, dNc_dt, dSn_dt, dSs_dt, dSc_dt, dCn_dt, dCs_dt, dCc_dt, dV_dt]

# stress parameters (tau < Tm)
tau = 1.0
m = 0.9

# time of mutation (Tm > tau)
Tm = 3.0
# Mutation amount
mu = 0.01
# final time
t_final = 100.0

population_names = ["Nn", "Ns", "Nc", "Sn", "Ss", "Sc", "Cn", "Cs", "Cc", "V"]
# Mutation paths (including host breaking into Nn, Ns, Nc)
mu_paths = {
    "Nn": [], "Ns": [], "Nc": [],
    "Sn": ["Cn", "Ss", "Nn"],
    "Ss": ["Cs", "Sc", "Ns"],
    "Sc": ["Cc", "Cs", "Nc"],
    "Cn": ["Cs", "Nn"],
    "Cs": ["Cc", "Ns"],
    "Cc": ["Nc"],
    "V": []
}

# Randomly select one eligible population and mutation path
def random_mutation(x):
    x = np.array(x, dtype=float).copy()
    # Find populations that can mutate
    eligible = []
    for i in range(10):
        if x[i] > 0:
            if len(mu_paths[population_names[i]]) > 0:
                eligible.append(i)
    if eligible == []:
        return x, None, None
    prob = x[eligible] / np.sum(x[eligible])
    # Print mutation probabilities
    for j in range(len(eligible)):
        print(population_names[eligible[j]], round(prob[j], 4))
    # Randomly select source
    population_index = np.random.choice(eligible, p=prob)
    population = population_names[population_index]
    # Randomly select mutating to which destination
    destination = np.random.choice(mu_paths[population])
    destination_index = population_names.index(destination)
    return x, population_index, destination_index

# starting points: start with all Ss (index 4)
x_0 = np.zeros(10)
x_0[6] = 1.0

fig, ax = plt.subplots()

t = 0.0
next_stress = tau
next_mut = Tm
first_plot = True
unprotected = [0, 1, 2, 3, 5, 6, 7]  # Nn, Ns, Nc, Sn, Sc, Cn, Cs (Ss=4 and Cc=8 are protected)

while t < t_final - 1e-9:
    t_next = min(next_stress, next_mut, t_final)
    t_span = (t, t_next)
    t_eval = np.linspace(t, t_next, 100)
    sol = solve_ivp(my_system, t_span, x_0, method="RK45", t_eval=t_eval)
    # Plot the flow
    plt.plot(sol.t, sol.y[0], color="gray", linestyle="-", label=r"$N_n$" if first_plot else None)
    plt.plot(sol.t, sol.y[1], color="black", linestyle="--", label=r"$N_s$" if first_plot else None)
    plt.plot(sol.t, sol.y[2], color="brown", linestyle=":", label=r"$N_c$" if first_plot else None)
    plt.plot(sol.t, sol.y[3], color="cyan", linestyle="-", label=r"$S_n$" if first_plot else None)
    plt.plot(sol.t, sol.y[4], color="green", linestyle="--", label=r"$S_s$" if first_plot else None)
    plt.plot(sol.t, sol.y[5], color="blue", linestyle=":", label=r"$S_c$" if first_plot else None)
    plt.plot(sol.t, sol.y[6], color="red", linestyle="-", label=r"$C_n$" if first_plot else None)
    plt.plot(sol.t, sol.y[7], color="orange", linestyle="--", label=r"$C_s$" if first_plot else None)
    plt.plot(sol.t, sol.y[8], color="purple", linestyle=":", label=r"$C_c$" if first_plot else None)
    plt.plot(sol.t, sol.y[9], color="magenta", linestyle="-.", label=r"$V$" if first_plot else None)
    first_plot = False

    # Find the final flow point
    x = sol.y[:, -1].copy()

    # 1. Apply stress kick every tau (unprotected mortality goes into V)
    if abs(t_next - next_stress) < 1e-9:
        lost = np.sum(x[unprotected]) * m
        x[unprotected] *= (1 - m)
        x[9] += lost
        next_stress += tau

    # 2. Apply random mutation every Tm
    if abs(t_next - next_mut) < 1e-9:
        x_pre_mut = x.copy()
        x, population_index, destination_index = random_mutation(x)
        if population_index is not None:
            mu1 = min(mu, x[population_index])
            x[population_index] -= mu1
            x[destination_index] += mu1
            # Plot the decrease of source population
            plt.plot(
                [t_next, t_next],
                [x_pre_mut[population_index], x[population_index]],
                color="black",
                linestyle="--"
            )
            # Plot the increase of destination population
            plt.plot(
                [t_next, t_next],
                [x_pre_mut[destination_index], x[destination_index]],
                color="black",
                linestyle="--"
            )
            # Print mutation information
            print(
                f"Time = {t_next}, "
                f"{population_names[population_index]} -> "
                f"{population_names[destination_index]}, "
                f"Mutation amount = {mu1:.6f}"
            )
        next_mut += Tm

    # Set the initial point for the next interval
    x_0 = x
    t = t_next

ax.set_xlim([0, t_final])
ax.set_ylim([0, 1])
plt.xlabel('t')
plt.ylabel('Population density')
plt.title(f'10D Model: Random Mutations + Breaking with Stress (m={m}, tau={tau}, Tm={Tm})')
plt.legend()
plt.show()