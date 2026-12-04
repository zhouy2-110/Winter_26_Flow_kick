import numpy as np
import scipy
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def my_system(t,x):
    Ss,Sc,Cs,Cc,V = x
    gamma = 1.5
    # define original logistic model
    dSs_dt = Ss*(1-Ss-Sc-gamma*Cs-gamma*Cc)
    dSc_dt = Sc * (1 - Ss - Sc - gamma * Cs - gamma * Cc)
    dCs_dt = Cs * (gamma - Ss - Sc - gamma * Cs - gamma * Cc)
    dCc_dt = Cc * (gamma - Ss - Sc - gamma * Cs - gamma * Cc)
    dV_dt = V * (0 - Ss - Sc - gamma * Cs - gamma * Cc)
    return [dSs_dt, dSc_dt, dCs_dt, dCc_dt, dV_dt]
# time period,
tau = 1.0
# number of flow cycle
num_cycle = 10
# final time
t_final = tau * num_cycle
# starting points
Ss = 0.25
Sc = 0.35
Cs = 0.15
Cc = 0.05
V = 1 - (Ss + Sc + Cs + Cc)
x_0 = [Ss, Sc, Cs, Cc, V]
fig, ax = plt.subplots()


for i in range (num_cycle):
    t_span = (i*tau, (i+1)*tau)
    t_eval = np.linspace(i*tau, (i+1)*tau, 100)
    sol = solve_ivp(my_system, t_span, x_0, method = "RK45", t_eval=t_eval)
    # Plot the flow
    plt.plot(sol.t, sol.y[0], color="green", label=r"$S_s$" if i == 0 else None)
    plt.plot(sol.t, sol.y[1], color="blue", label=r"$S_c$" if i == 0 else None)
    plt.plot(sol.t, sol.y[2], color="orange", label=r"$C_s$" if i == 0 else None)
    plt.plot(sol.t, sol.y[3], color="purple", label=r"$C_c$" if i == 0 else None)
    plt.plot(sol.t, sol.y[4], color="red", label=r"$V$" if i == 0 else None)
    # find the final flow point
    Ss_final = sol.y[0][-1]
    Sc_final = sol.y[2][-1]
    Cs_final = sol.y[1][-1]
    Cc_final = sol.y[3][-1]
    V_final = sol.y[4][-1]
    # set this kick point as initial point for the next cycle
    x_0 = [Ss_final, Cs_final, Sc_final, Cc_final, V_final]

ax.set_xlim([0,t_final])
ax.set_ylim([0, 1])
plt.xlabel('t')
plt.ylabel('Population density')
plt.legend()
plt.show()