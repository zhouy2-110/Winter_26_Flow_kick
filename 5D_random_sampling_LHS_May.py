import numpy as np
import scipy
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt



def my_system(t,x, gamma):
    Ss,Sc,Cs,Cc,V = x
    # define original logistic model
    dSs_dt = Ss*(1-Ss-Sc-gamma*Cs-gamma*Cc)
    dSc_dt = Sc * (1 - Ss - Sc - gamma * Cs - gamma * Cc)
    dCs_dt = Cs * (gamma - Ss - Sc - gamma * Cs - gamma * Cc)
    dCc_dt = Cc * (gamma - Ss - Sc - gamma * Cs - gamma * Cc)
    dV_dt = V * (0 - Ss - Sc - gamma * Cs - gamma * Cc)
    return [dSs_dt, dSc_dt, dCs_dt, dCc_dt, dV_dt]

count = 0
# number of flow cycle
num_cycle = 500
num_simulations = 1000
for i in range(num_simulations):
    gamma = round(np.random.uniform(1, 10), 2)
    # time period
    tau = round(np.random.uniform(1, 5), 2)
    # define kick
    m = np.random.randint(1, 101) / 100
    # final time
    t_final = tau * num_cycle
    # starting points
    while True:
        initial_points = np.round(np.random.dirichlet(np.ones(5)),2)
        if np.isclose(sum(initial_points), 1) and np.all(initial_points > 0):
            break
    Ss, Sc, Cs, Cc, V = initial_points
    x_0 = [Ss, Sc, Cs, Cc, V]

    for j in range (num_cycle):
        t_span = (j*tau, (j+1)*tau)
        t_eval = np.linspace(j*tau, (j+1)*tau, 100)
        sol = solve_ivp(my_system, t_span, x_0, method = "RK45", t_eval=t_eval, args=(gamma,))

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
    if Cc_kick>(max(Ss_kick, Sc_kick, Cs_kick, V_kick)):
        count += 1
    else:
        print("Simulation:", i + 1)
        print("gamma =", gamma)
        print("tau =", tau)
        print("m =", m)
        print("Initial points:", initial_points)
        print("Final points:", x_0)
        print("--------------------")

print("Number of times Cc wins:", count)
print("Percentage of Cc winning:", count/num_simulations*100, "%")

