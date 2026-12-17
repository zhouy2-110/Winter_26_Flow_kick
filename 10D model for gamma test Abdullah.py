import numpy as np
import scipy
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# --- PARAMETERS TO TEST ---
gamma = 2   # <--- MOVED HERE: test 1.7, 2.0, and big values like 10.0 or 50.0
tau = 1
m = 0.5
Tm = 1.5   # time of mutation (Tm > tau)
mu = 0.001     # mutation amount
num_cycle = 50
t_final = Tm * num_cycle

def my_system(t, x):
    Nn, Ns, Nc, Sn, Ss, Sc, Cn, Cs, Cc, V = x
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

population_names = ["Nn", "Ns", "Nc", "Sn", "Ss", "Sc", "Cn", "Cs", "Cc", "V"]
# Mutation paths (mutation or breaking)
positive_paths = {"Nn": [], "Ns": [], "Nc": [], "Sn": ["Cn", "Ss"], "Ss": ["Cs", "Sc"], "Sc": ["Cc", "Cs"], "Cn": ["Cs"], "Cs": ["Cc"], "Cc": [], "V": []}
negative_paths = {"Nn": [], "Ns": [], "Nc": [], "Sn": ["Nn"], "Ss": ["Sn", "Ns"], "Sc": ["Ss", "Sn", "Nc"], "Cn": ["Sn", "Nn"], "Cs": ["Cn", "Ss", "Ns"], "Cc": ["Cs", "Nc", "Cs", "Cn"], "V": []}

# Randomly selected one
def random_mutation(x):
    # Copy of the final points of the flow
    x = np.array(x, dtype=float).copy()
    # Set 80% negative (breaking), 20% positive mutation  <--- CHANGED
    p_positive = 0.2
    p_negative = 0.8
    # Randomly select mutation type
    mutation_type = np.random.choice(["positive", "negative"], p=[p_positive, p_negative])
    if mutation_type == "positive":
        mu_paths = positive_paths
    else:
        mu_paths = negative_paths
    # Print mutation type probabilities
    print("Positive probability:", round(p_positive, 4))
    print("Negative probability:", round(p_negative, 4))
    print("Mutation type:", mutation_type)
    eligible = []

    for i in range(10):
        if x[i] > 0:
            if len(mu_paths[population_names[i]]) > 0:
                eligible.append(i)

    if eligible == []:
        return x, None, None, mutation_type

    # Calculate weighted probabilities
    prob = x[eligible] / np.sum(x[eligible])

    # Randomly select source population
    population_index = np.random.choice(eligible, p=prob)
    population = population_names[population_index]
    # Randomly select destination population
    destination = np.random.choice(mu_paths[population])
    destination_index = population_names.index(destination)

    return x, population_index, destination_index, mutation_type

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

# starting points: Ss = 1
Nn = 0
Ns = 0
Nc = 0
Sn = 0
Ss = 1
Sc = 0
Cn = 0
Cs = 0
Cc = 0
V = 0
x_0 = [Nn, Ns, Nc, Sn, Ss, Sc, Cn, Cs, Cc, V]
fig, ax = plt.subplots()

# <--- ANTI-CLUTTER FIX 1: Single dummy legend entries before loop (avoids duplicate legend labels)
plt.scatter([], [], marker="^", color="gold", edgecolors="black", linewidths=0.8, s=85, label=r"Mut. $\to C_c$")
plt.scatter([], [], marker="^", color="black", alpha=0.7, s=35, label="Other pos. mut.")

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
    plt.plot(sol.t, sol.y[9], color="magenta", linestyle="-.", label=r"$V$" if i == 0 else None)
    # Find the final flow point
    x_final = sol.y[:, -1].copy()
    x = x_final.copy()
    # Apply kick
    if abs(t_next - next_kick) < 1e-9:
        x_before_kick = x.copy()
        x = kick(x, m)
        # Plot kick
        for j in range(10):
            plt.plot([t_next, t_next], [x_before_kick[j], x[j]], color="red", linestyle="--")
        # Update the next stress time
        next_kick += tau

    if abs(t_next - next_mutation) < 1e-9:
        if mu > 0:
            x_before_mutation = x.copy()
            x, population_index, destination_index, mutation_type = random_mutation(x)
            if population_index is not None:
                mu1 = min(mu, x[population_index])
                x[population_index] -= mu1
                x[destination_index] += mu1
                # Plot the decrease of source population
                if mutation_type == "positive":
                    mutation_color = "black"
                else:
                    mutation_color = "gray"

                plt.plot(
                    [t_next, t_next],
                    [x_before_mutation[population_index], x[population_index]],
                    color=mutation_color,
                    linestyle="--"
                )
                # Plot the increase of destination population
                plt.plot(
                    [t_next, t_next],
                    [x_before_mutation[destination_index], x[destination_index]],
                    color=mutation_color,
                    linestyle="--"
                )

                # <--- SCATTER + ANTI-CLUTTER FIXES 2 & 3:
                # Only plot positive mutations (skips the 80% negative breaking noise),
                # use a large gold triangle for Cc (index 8) and small semi-transparent black triangles for stepping stones
                if mutation_type == "positive":
                    if destination_index == 8:  # Mutation directly into Cc
                        plt.scatter(
                            t_next, x[destination_index],
                            marker="^", color="gold", edgecolors="black",
                            linewidths=0.8, s=85, alpha=0.95, zorder=5
                        )
                    else:  # Other positive mutations (e.g., Ss -> Cs, Ss -> Sc)
                        plt.scatter(
                            t_next, x[destination_index],
                            marker="^", color="black",
                            s=35, alpha=0.7, zorder=5
                        )

                # Print mutation information
                print(
                    f"Time = {t_next}, "
                    f"{population_names[population_index]} -> "
                    f"{population_names[destination_index]}, "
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
plt.title(f'10D Model: gamma={gamma}, m={m}, tau={tau}, Tm={Tm} (p_neg=0.8)')
# <--- ANTI-CLUTTER FIX 4: Place legend outside right edge so it never covers curves or triangles
plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True)
plt.tight_layout()
plt.show()