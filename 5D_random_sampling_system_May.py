import numpy as np
import scipy
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

gamma = round(np.random.uniform(1, 10), 2)
print ('gamma =', gamma)
def my_system(t,x, gamma):
    Ss,Sc,Cs,Cc,V = x
    # define original logistic model
    dSs_dt = Ss*(1-Ss-Sc-gamma*Cs-gamma*Cc)
    dSc_dt = Sc * (1 - Ss - Sc - gamma * Cs - gamma * Cc)
    dCs_dt = Cs * (gamma - Ss - Sc - gamma * Cs - gamma * Cc)
    dCc_dt = Cc * (gamma - Ss - Sc - gamma * Cs - gamma * Cc)
    dV_dt = V * (0 - Ss - Sc - gamma * Cs - gamma * Cc)
    return [dSs_dt, dSc_dt, dCs_dt, dCc_dt, dV_dt]
# time period
tau = round(np.random.uniform(1, 5), 2)
print("tau =", tau)
# define kick
m = round(np.random.uniform(0, 1), 2)
print("m =", m)
# number of flow cycle
num_cycle = 12
# final time
t_final = tau * num_cycle
# starting points
while True:
    initial_points = np.round(np.random.dirichlet(np.ones(5)),2)
    if np.isclose(sum(initial_points), 1) and np.all(initial_points > 0):
        break
Ss, Sc, Cs, Cc, V = initial_points
x_0 = [Ss, Sc, Cs, Cc, V]
print("Ss =", Ss)
print("Sc =", Sc)
print("Cs =", Cs)
print("Cc =", Cc)
print("V =", V)
print("Total =", sum(x_0))
fig, ax = plt.subplots()


for i in range (num_cycle):
    t_span = (i*tau, (i+1)*tau)
    t_eval = np.linspace(i*tau, (i+1)*tau, 100)
    sol = solve_ivp(my_system, t_span, x_0, method = "RK45", t_eval=t_eval, args=(gamma,))
    # Plot the flow
    plt.plot(sol.t, sol.y[0], color="green", label=r"$S_s$" if i == 0 else None)
    plt.plot(sol.t, sol.y[1], color="blue", label=r"$S_c$" if i == 0 else None)
    plt.plot(sol.t, sol.y[2], color="orange", label=r"$C_s$" if i == 0 else None)
    plt.plot(sol.t, sol.y[3], color="purple", label=r"$C_c$" if i == 0 else None)
    plt.plot(sol.t, sol.y[4], color="red", label=r"$V$" if i == 0 else None)
    # find the final flow point
    Ss_final = sol.y[0][-1]
    Sc_final = sol.y[1][-1]
    Cs_final = sol.y[2][-1]
    Cc_final = sol.y[3][-1]
    V_final = sol.y[4][-1]
    # apply kick
    Ss_kick = Ss_final
    Sc_kick = Sc_final * (1 - m)
    Cs_kick = Cs_final * (1 - m)
    Cc_kick = Cc_final
    V_kick = V_final + m*Sc_final + m*Cs_final
    # set this kick point as initial point for the next cycle
    x_0 = [Ss_kick, Sc_kick, Cs_kick, Cc_kick, V_kick]
    # plot kick
    plt.plot([(i + 1) * tau, (i + 1) * tau], [Cs_final, Cs_kick], color="orange", linestyle="--")
    plt.plot([(i + 1) * tau, (i + 1) * tau], [Sc_final, Sc_kick], color="blue", linestyle="--")
    plt.plot([(i + 1) * tau, (i + 1) * tau], [V_final, V_kick], color="red", linestyle="--")



ax.set_xlim([0,t_final])
ax.set_ylim([0, 1.1])
plt.xlabel('t')
plt.ylabel('Population density')
plt.legend()
plt.show()