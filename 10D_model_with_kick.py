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

# time period
tau = 1.0
# number of flow cycle
num_cycle = 15
# final time
t_final = tau * num_cycle
# stress level
m = 0.05

# starting points (all equal, summing to 1)
Nn = 1/10
Ns = 1/10
Nc = 1/10
Sn = 1/10
Ss = 1/10
Sc = 1/10
Cn = 1/10
Cs = 1/10
Cc = 1/10
V = 1/10
x_0 = [Nn, Ns, Nc, Sn, Ss, Sc, Cn, Cs, Cc, V]

fig, ax = plt.subplots()

for i in range(num_cycle):
    t_span = (i*tau, (i+1)*tau)
    t_eval = np.linspace(i*tau, (i+1)*tau, 100)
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
    V_final=sol.y[9][-1]
    # apply stress kick to all unprotected populations (only Ss and Cc are protected)
    x_0 = [
        Nn_final * (1 - m),
        Ns_final * (1 - m),
        Nc_final * (1 - m),
        Sn_final * (1 - m),
        Ss_final,
        Sc_final * (1 - m),
        Cn_final * (1 - m),
        Cs_final * (1 - m),
        Cc_final,
        V_final + m * (Nn_final + Ns_final + Nc_final+ Sn_final + Sc_final+ Cn_final + Cs_final)
    ]
ax.set_xlim([0, t_final])
ax.set_ylim([0, 1])
plt.xlabel('t')
plt.ylabel('Population density')
plt.title(f'10D Model with Stress m = {m}')
plt.legend()
plt.show()
