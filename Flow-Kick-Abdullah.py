''' Abdullah's attempt at editing existing code from 12/01/26 to match Kate's draft '''

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

gamma = 2.0
m = 0.5
tau = 2.0
num_cycle = 10

def my_system(t, y):
    p, q = y
    dp_dt = p * (1 - (p + gamma * q))
    dq_dt = q * (gamma - (p + gamma * q))
    return [dp_dt, dq_dt]

y_0 = [0.95, 0.05]
t_final = tau * num_cycle
fig, ax = plt.subplots()

for i in range(num_cycle):
    t_span = (i * tau, (i + 1) * tau)
    t_eval = np.linspace(i * tau, (i + 1) * tau, 100)
    sol = solve_ivp(my_system, t_span, y_0, method="RK45", t_eval=t_eval)

    plt.plot(sol.t, sol.y[0], color="tab:blue", label="p" if i == 0 else "")
    plt.plot(sol.t, sol.y[1], color="tab:orange", label="q" if i == 0 else "")

    p_final = sol.y[0][-1]
    q_final = sol.y[1][-1]
    q_kick = (1 - m) * q_final

    plt.plot([(i + 1) * tau, (i + 1) * tau], [q_final, q_kick], "--", color="tab:orange")

    y_0 = [p_final, q_kick]

plt.title("Figure 2c")
ax.set_xlim([0, t_final])
ax.set_ylim([0, 1.05])
plt.xlabel("time t")
plt.ylabel("host frequencies")
plt.legend()
plt.show()
