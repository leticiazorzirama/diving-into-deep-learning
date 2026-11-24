# Probability is the mathematical field concerned with reasoning under uncertainty. 
# frequentist scholars adhere to an interpretation of probability that applies only to such repeatable events.
# Bayesian scholars use the language of probability more broadly to formalize reasoning under uncertainty. Bayesian probability is characterized by two unique features: (i) assigning degrees of belief to non-repeatable events, e.g., what is the probability that a dam will collapse?; and (ii) subjectivity. 

import random
import torch
from torch.distributions.multinomial import Multinomial
from d2l import torch as d2l

# 2.6.1. A Simple Example: Tossing Coins

# Probability  = is called a probability and here it captures the certainty with which any given toss will come up heads. 
# Statistics = the frequencies nt/n and nh/n are not probabilities but rather statistics.

# Probability vs. Statistics
# Probabilities are theoretical quantities that underly the data generating process. 
# Here, the probability is a property of the coin itself. 
# By contrast, statistics are empirical quantities that are computed as functions of the observed data.

# A simple experiment to show the link between probability and statistics
num_tosses = 100
heads = sum([random.random() > 0.5 for _ in range(num_tosses)])
tails = num_tosses - heads
print("heads, tails: ", [heads, tails])

# Multinomial function
fair_probs = torch.tensor([0.5, 0.5]) # probalities of head and tail 
Multinomial(100, fair_probs).sample() # (n of events, list of probabilities associated with each of the possible outcomes)

# Each time you run this sampling process, you will receive a new random value that may differ from the previous outcome. 
# Dividing by the number of tosses gives us the frequency of each outcome in our data.
Multinomial(100, fair_probs).sample() / 100
Multinomial(100, fair_probs).sample() / 100

counts = Multinomial(10000, fair_probs).sample()
counts / 10000

# Law of large numbers = as the number of repetitions grows, our estimates are guaranteed to converge to the true underlying probabilities.
# ...the central limit theorem tells us that in many situations, as the sample size grows, these errors should go down at a rate of (1/√n)
counts = Multinomial(1, fair_probs).sample((10000,))
cum_counts = counts.cumsum(dim=0)
estimates = cum_counts / cum_counts.sum(dim=1, keepdims=True)
estimates = estimates.numpy()

d2l.set_figsize((4.5, 3.5))
d2l.plt.plot(estimates[:, 0], label=("P(coin=heads)"))
d2l.plt.plot(estimates[:, 1], label=("P(coin=tails)"))
d2l.plt.axhline(y=0.5, color='black', linestyle='dashed')
d2l.plt.gca().set_xlabel('Samples')
d2l.plt.gca().set_ylabel('Estimated probability')
d2l.plt.legend()

# 2.6.2. A More Formal Treatment