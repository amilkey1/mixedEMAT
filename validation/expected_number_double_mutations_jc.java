// E[mutations on branch of length t | state i at both ends]
// back and forth mutation = expectation / 2

// JC69: rate \mu (rate of leaving current state to any other state)
// eigenvalues are 0, -4 mu / 3, -4 mu / 4, -4 mu / 3

E[mutations | i, i] = \frac{\mu * t * (1 - e^{-4 * \mu * t / 3})}{1 + 3*e^{-4*\mu*t / 3}}