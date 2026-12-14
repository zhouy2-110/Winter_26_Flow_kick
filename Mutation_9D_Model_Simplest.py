import numpy as np
import scipy
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def my_system(t, x):
    Nn, Ns, Nc, Sn, Ss, Sc, Cn, Cs, Cc = x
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
    return [dNn_dt, dNs_dt, dNc_dt, dSn_dt, dSs_dt, dSc_dt, dCn_dt, dCs_dt, dCc_dt]

# stress parameters (m = 0 means no stress right now)
tau = 1.0
m = 0.0

# mutation parameters (completely separate from tau)
T_mut = 3.0
mu = 0.0001

# final time
t_final = 30.0

# starting points: entire population is Ss
Nn = 0.0
Ns = 0.0
Nc = 0.0
Sn = 0.0
Ss = 1.0
Sc = 0.0
Cn = 0.0
Cs = 0.0
Cc = 0.0
x_0 = [Nn, Ns, Nc, Sn, Ss, Sc, Cn, Cs, Cc]

fig, ax = plt.subplots()

t = 0.0
next_stress = tau
next_mut = T_mut
first_plot = True

while t < t_final - 1e-9:
    # stop at whichever comes first: next stress kick, next mutation kick, or t_final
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
    first_plot = False

    # find the final flow point
    Nn_final = sol.y[0][-1]
    Ns_final = sol.y[1][-1]
    Nc_final = sol.y[2][-1]
    Sn_final = sol.y[3][-1]
    Ss_final = sol.y[4][-1]
    Sc_final = sol.y[5][-1]
    Cn_final = sol.y[6][-1]
    Cs_final = sol.y[7][-1]
    Cc_final = sol.y[8][-1]

    # apply stress kick at tau, 2*tau, ... (does nothing while m = 0.0)
    if abs(t_next - next_stress) < 1e-9:
        Nn_final = Nn_final * (1 - m)
        Ns_final = Ns_final * (1 - m)
        Nc_final = Nc_final * (1 - m)
        Sn_final = Sn_final * (1 - m)
        Sc_final = Sc_final * (1 - m)
        Cn_final = Cn_final * (1 - m)
        Cs_final = Cs_final * (1 - m)
        next_stress = next_stress + tau

    # randomly pick one mutation pathway at T_mut, 2*T_mut, ...
    if abs(t_next - next_mut) < 1e-9:
        pathway = np.random.choice(["Ss->Cs", "Ss->Ns", "Ss->Sc", "Cs->Cc"])
        print(f"t = {t_next:.1f}: {pathway}")

        if pathway == "Ss->Cs":
            mut = min(mu, Ss_final)
            Ss_final = Ss_final - mut
            Cs_final = Cs_final + mut
        elif pathway == "Ss->Ns":
            mut = min(mu, Ss_final)
            Ss_final = Ss_final - mut
            Ns_final = Ns_final + mut
        elif pathway == "Ss->Sc":
            mut = min(mu, Ss_final)
            Ss_final = Ss_final - mut
            Sc_final = Sc_final + mut
        elif pathway == "Cs->Cc":
            mut = min(mu, Cs_final)
            Cs_final = Cs_final - mut
            Cc_final = Cc_final + mut

        next_mut = next_mut + T_mut

    # set this point as initial point for the next interval
    x_0 = [Nn_final, Ns_final, Nc_final, Sn_final, Ss_final, Sc_final, Cn_final, Cs_final, Cc_final]
    t = t_next

ax.set_xlim([0, t_final])
ax.set_ylim([0, 1])
plt.xlabel('t')
plt.ylabel('Population density')
plt.title(f'9D Model: Random Mutations (m = {m}, tau = {tau}, T_mut = {T_mut})')
plt.legend()
plt.show()