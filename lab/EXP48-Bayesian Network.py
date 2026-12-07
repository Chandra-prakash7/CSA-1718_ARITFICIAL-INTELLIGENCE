# Simple Bayesian Network using Conditional Probability Tables (CPTs)
# Directed Acyclic Graph: Rain -> Sprinkler -> WetGrass

# Prior Probability P(Rain)
P_Rain = {True: 0.2, False: 0.8}

# Conditional Probability P(Sprinkler | Rain)
P_Sprinkler = {
    True:  {True: 0.01, False: 0.99},
    False: {True: 0.40, False: 0.60}
}

# Conditional Probability P(WetGrass | Sprinkler, Rain)
P_WetGrass = {
    (True, True):   {True: 0.99, False: 0.01},
    (True, False):  {True: 0.90, False: 0.10},
    (False, True):  {True: 0.80, False: 0.20},
    (False, False): {True: 0.00, False: 1.00}
}

# Compute joint probability: P(Rain=r, Sprinkler=s, WetGrass=w)
def joint_prob(r, s, w):
    return P_Rain[r] * P_Sprinkler[r][s] * P_WetGrass[(s, r)][w]

prob = joint_prob(r=True, s=False, w=True)
print("Bayesian Network modeled successfully.")
print(f"P(Rain=True, Sprinkler=False, WetGrass=True) = {prob:.4f}")
