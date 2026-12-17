# 10D Coevolutionary Simulation Files by Abdullah

This README summarizes the main simulation scripts we used to investigate whether complex host emergence is mutation limited compared to the 3D `(Ss, Cs, V)` ODE model predictions, and whether the rise of protected complex hosts (`Cc`) drives the decline of unprotected complex hosts (`Cs`).

# Key Code Files

| `10D Model for gamma testing` | 12/15/2026 check-in presentation | Primary / Updated | Runs parameter sweeps on the 10D model starting at `Ss = 1` with periodic stress kicks (`tau = 1.0`, `m = 0.5`) and fixed mutation bias (`p_positive = 0.2`, `p_negative = 0.8`). Used to test `gamma` values (including `1.69`, `1.7`, `2`, `2.5`, `3.5`, `5`, `15`, and `50`), mutation interval `Tm` (e.g., `1.1`, `1.5`, `3`), and step size `mu`. **Updated** to include scatter-plot triangle markers showing positive mutation events (gold triangles for mutations directly into `Cc`; smaller black triangles for other positive stepping-stone mutations). |
| `10D_model_Cs_Pathway_Analysis` | 12/17/2026 shared drive slides | Primary | Tests whether `Cc` is responsible for the decline of `Cs` by running knockout/control simulations—such as blocking the `Cs -> Cc` mutation pathway and turning off breaking pathways—to isolate what causes `Cs` to collapse. |

# Earlier / Intermediate Files

5D and 9D model files (with Abdullah's name) are earlier, intermediate development versions created while building up to the 10D model. They are kept in the repository for reference and history, but the final parameter sweeps and pathway analyses come from the two 10D files listed above.

# Brief Overview of the 10D Model

State variables (10): `Nn`, `Ns`, `Nc`, `Sn`, `Ss`, `Sc`, `Cn`, `Cs`, `Cc`, and vacant space `V`.
Stress kicks: Applied every `tau` time units, reducing unprotected populations by fraction `m` into `V`, while `Ss` and `Cc` are protected from stress.
Stochastic mutations: Applied every `Tm` time units (`Tm > tau`) with step size `mu`, split into `positive_paths` (evolutionary progression) and `negative_paths` (breaking/loss).

# Slide Deck References

12/15/2026 Presentation: Parameter sweeps varying `gamma`, `Tm`, and `mu` using `10D Model for gamma testing`.
12/17/2026 Shared Drive Slides: `Cs` decline/pathway knockout experiments using `10D_model_Cs_Pathway_Analysis` and mutation marker visualization updates.
