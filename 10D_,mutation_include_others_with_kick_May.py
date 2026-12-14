import numpy as np
import scipy
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def my_system(t, x):
    Nn, Ns, Nc, Sn, Ss, Sc, Cn, Cs, Cc, V = x
    gamma = 1.5
    f_bar = Sn + Ss + Sc + gamma * (Cn + Cs + Cc)
    # define 9D logistic model (N hosts have fitness 0, S have 1, C have gamma)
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

tau = 1.0
m = 0.5
# time of mutation
Tm = 1.0
# Mutation amount
mu = 0.01
# number of flow cycle
num_cycle = 50
# final time
t_final = Tm * num_cycle
population_names = ["Nn", "Ns", "Nc","Sn", "Ss", "Sc", "Cn", "Cs", "Cc", "V"]
# Mutation paths
mu_paths = {"Nn":[], "Ns":[], "Nc":[],"Sn": ["Cn","Ss"], "Ss":["Cs", "Sc"],"Sc":["Cc", "Cs"], "Cn":["Cs"], "Cs":["Cc"], "Cc":[], "V":[]}
#Random selected one
def random_mutation (x):
    #Copy of the final points of the flow
    x=np.array(x, dtype=float).copy()
    # Find populations that can mutate
    eligible = []
    for i in range(10):
        if x[i] > 0:
            if len(mu_paths[population_names[i]]) > 0:
                eligible.append(i)
    if eligible == []:
        return x, None, None
    prob = x[eligible]/np.sum(x[eligible])
    # Print mutation probabilities
    for j in range(len(eligible)):
        print(population_names[eligible[j]],round(prob[j], 4))
    # Randomly select source
    population_index = np.random.choice(eligible, p=prob)
    population = population_names[population_index]
    #Randomly select mutating to which
    destination = np.random.choice(mu_paths[population])
    destination_index = population_names.index(destination)
    #Apply mutation
    return x, population_index, destination_index

def kick(x, m):
    x = np.array(x, dtype=float).copy()
    Nn, Ns, Nc, Sn, Ss, Sc, Cn, Cs, Cc, V = x
    x_kick = [
        Nn * (1 - m),
        Ns * (1 - m),
        Nc * (1 - m),
        Sn * (1 - m),
        Ss,
        Sc * (1 - m),
        Cn * (1 - m),
        Cs * (1 - m),
        Cc,
        V + m * (Nn + Ns + Nc + Sn + Sc + Cn + Cs)
    ]
    return np.array(x_kick)


# starting points (all equal, summing to 1)
x_0 = np.ones(10) / 10
fig, ax = plt.subplots()
# Initialize time
t = 0
# Time of the next stress kick
next_kick = tau
# Time of the next mutation
next_mutation = Tm
# Count the number of flow segments
i = 0

while t < t_final - 1e-9:
    t_next = min(next_kick, next_mutation, t_final)
    t_span = (t, t_next)
    t_eval = np.linspace(t, t_next, 100)
    sol = solve_ivp(my_system, t_span, x_0, method="RK45", t_eval=t_eval)
    # Plot the flow
    plt.plot(sol.t, sol.y[0], color="gray", linestyle="-", label=r"$N_n$" if i == 0 else None)
    plt.plot(sol.t, sol.y[1], color="black", linestyle="--", label=r"$N_s$" if i == 0 else None)
    plt.plot(sol.t, sol.y[2], color="brown", linestyle=":", label=r"$N_c$" if i == 0 else None)
    plt.plot(sol.t, sol.y[3], color="cyan", linestyle="-", label=r"$S_n$" if i == 0 else None)
    plt.plot(sol.t, sol.y[4], color="green", linestyle="--", label=r"$S_s$" if i == 0 else None)
    plt.plot(sol.t, sol.y[5], color="blue", linestyle=":", label=r"$S_c$" if i == 0 else None)
    plt.plot(sol.t, sol.y[6], color="red", linestyle="-", label=r"$C_n$" if i == 0 else None)
    plt.plot(sol.t, sol.y[7], color="orange", linestyle="--", label=r"$C_s$" if i == 0 else None)
    plt.plot(sol.t, sol.y[8], color="purple", linestyle=":", label=r"$C_c$" if i == 0 else None)
    plt.plot(sol.t, sol.y[9], color="magenta",linestyle="-.", label=r"$V$" if i == 0 else None)
    # Find the final flow point
    x_final = sol.y[:, -1].copy()
    x = x_final.copy()
    # Apply kick
    if abs(t_next - next_kick) < 1e-9:
        x_before_kick = x.copy()
        x = kick(x, m)
        # Plot kick
        for j in range(10):
            plt.plot([t_next, t_next],[x_before_kick[j], x[j]],color="red",linestyle="--")
        # Update the next stress time
        next_kick += tau

    if abs(t_next - next_mutation) < 1e-9:
        if mu > 0:
            x_before_mutation = x.copy()
            x, population_index, destination_index = random_mutation(x)
            if population_index is not None:
                mu1 = min(mu, x[population_index])
                x[population_index] -= mu1
                x[destination_index] += mu1
                # Plot the decrease of source population
                plt.plot(
                    [t_next, t_next],
                    [x_final[population_index], x[population_index]],
                    color="black",
                    linestyle="--"
                )
                # Plot the increase of destination population
                plt.plot(
                    [t_next, t_next],
                    [x_final[destination_index], x[destination_index]],
                    color="black",
                    linestyle="--"
                )
                # Print mutation information
                print(
                    f"Time = {(i + 1) * Tm}, "
                    f"{population_names[population_index]} -> "
                    f"{population_names[destination_index]}, "
                    f"Mutation amount = {mu1:.6f}"
                )
            next_mutation += Tm
    # Set the initial point for the next cycle
    x_0 = x
    # Update the current time
    t = t_next
    # Update the flow segment counter
    i += 1


ax.set_xlim([0, t_final])
ax.set_ylim([0, 1])
plt.xlabel('t')
plt.ylabel('Population density')
plt.legend()
plt.show()