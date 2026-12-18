# Project Overview
This project develops flow-kick model of different dimensions(from 4D to 10D) to investigate population dynamics with different symbionts and different hosts. Continuous population growth (flow) is modeled using ordinary differential equations (ODE), and kick is represented by mortality. 
We mainly focus investigating whether Cc is the dominant population in the long-term. We further include mutation between different categories to explore what causes decline of Cs  and emergence of Cc.

# Important code files
10D_add_sign_May.py is the key file for 10-dimensional flow-kick model, incorporating both kick and mutation and also mark every mutation on the graph, which consists of two plots.
The result image shows two separate plots. 
- Upper plot:Main plot showing population dynamics over time, incorporating randomly selected mutations  at each mutation time and kicks occurring at each time period (tau).
- lower plot: Displays the mutation time and specific transition of each mutation event. Green upward-pointing triangles represent positive mutation, while red downward-pointing triangle represents negative mutation.

10D_Cs_decline_playaround_May.py prints the summary of the simulation results, showing what causes the emergence of Cc and contributions to Cc growths. 

5D_random_sampling_LHS_May.py investigates if Cc is the dominant population densities in the long run. The script prints the summary of the time Cc wins with the percentage.

# Other code files
The other 4D–10D files containing May in their filenames show the progression of this research, beginning with a simple four-category model involving complex and simple hosts and gradually expanding to incorporate mutations, non-producing hosts, and vacant sites. 

# How to run the file
- 10D_add_sign_May.py: Change the gamma to see what happened. In slide "Check-in with kate 12/17/2026", we block one parameter each time to see what is the main driver of the decline of Cs. I slide "Check in w/Kate 12/14/2026", we tried several gammas and determine the emergence of Cc.
- 10D_Cs_Decline_playaround_May.py: Change some parameters and print for several times to see what causes the emergence of Cc. Some results are concluded in slide "Check in w/Kate 12/14/2026".
- 5D_random_sampling_LHS_May.py: Try several times and change num_simulation or num_cycle to see if Cc always wins. The conclusion is included in slide "Check with Anya&Kai 12/04/2026".


