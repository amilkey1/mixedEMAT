So far, this package splits alignment into two groups, parsimony informative and parsimony uninformative. Parsimony uninformative sites go into EMAT likelihood class for likelihood calculation. 

Mutation store class holds information about mutations and initializes mutations by placing them on tip branches. Mutations are placed at time 0 initially (right at parent node).

Three mutation operators are implemented: resample mutation time along its existing branch, add a pair of mutations to a branch consistent with tip history, and delete a pair of mutations on a branch so tip history is consistent.

No calculations have been tested.
