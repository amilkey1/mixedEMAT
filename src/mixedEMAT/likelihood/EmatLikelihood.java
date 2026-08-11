package mixedEMAT.likelihood;

//BEAST2 base class import
import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.evolution.likelihood.TreeLikelihood;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeInterface;

// new class imports
import mixedEMAT.mutations.*;

@Description("Calculates EMAT likelihood for explicit mutation annotated trees")
public class EmatLikelihood extends TreeLikelihood {
	
	public final Input<MutationStore> mutationStoreInput = new Input<>("mutationStore",
			"mutation store instance managed by mcmc",
			Input.Validate.REQUIRED);

	@Override
    public void initAndValidate() {
//		MutationStore mutationStore = mutationStoreInput.get();
        super.initAndValidate();
        // TODO: Additional EMAT initialization goes here
    }
	
	@Override
    public double calculateLogP() {
        // If alignment has 0 sites, return 0.0
        if (dataInput.get() == null || 
            dataInput.get().getPatternCount() == 0 || 
            dataInput.get().getPatternWeight(0) == 0) {
            return 0.0;
        }

        // otherwise, calculate EMAT likelihood
        logP = computeEMATLogP();
        return logP;
    }
	
	private double computeEMATLogP() {
		double logP = 0.0;
		
        int nSites = dataInput.get().getSiteCount();
        double lambda = 1.0; // TODO: update this eventually
		
		// access the tree
		final TreeInterface tree = treeInput.get();
		
		// iterate through the tree
		for (Node node : tree.getNodesAsArray() ) {
			// skip the root
			if (node.isRoot()) {
				continue;
			}
			
			// get some information
			double branchLength = node.getLength();
			int nMutations = getBranchMutationCount(node);
			
			assert (nMutations == 0); // TODO: should be 0 for now
			
			// TODO: testing
//			nSites = 100;
//			branchLength = 0.5;
			
			if (nMutations == 0) {
				// probability of no mutation where branch length is waiting time
				// log(e^-{\lambda * t} = -\lambda * t
				// TODO: check if need to multiply by nsites
				logP += -lambda * branchLength * nSites;
			}
			else {
				// probability of n mutations where branch length is waiting time
				// Poisson distribution gives the formula
				// log(e^{-\lambda * t) * (\lambda *t)^n) / n!)
				// = -\lambda *t + n*log(\lambda * t) - log(n!)
				// where n is number of sites
				// TODO: check if need to multiply by nsites
				// TODO: need to take into account where the mutation is in terms of time
				// I think this is the formula for observing exactly n mutations
				// logP += -lambda * branchLength * nSites + nMutations * Math.log(lambda * branchLength * nSites) - logFactorial(nMutations);
				
				// TODO: need formula for computing likelihood of observed mutations
				// TODO: Jukes Cantor for now
				
				// get mutation time
				double lastMutationTime = 0.0;
				double jcRate = lambda / 3.0; // TODO: update for other models
				
				for (int index = 0; index < nMutations; index++) {
					double mutationTime = getBranchSiteMutationTime(node, index);
					int currentState = getCurrentState(node, index);
					int nextState = getNextState(node, index);
					
					double delta = mutationTime - lastMutationTime;
					
					assert (delta >= 0.0);
					
					logP += -1.0 * lambda * delta * nSites + Math.log(jcRate);
					// TODO: for JC model, this simplifies to
					// logP += -1.0 * lambda * delta * nSites + nMutations * Math.log(jcRate);
					// TODO: when updating for more complex models, can make this simplification to save time
					lastMutationTime = mutationTime;
				}
				
				// account for last segment of branch with no mutations
				double finalDelta = branchLength - lastMutationTime;
				assert (finalDelta >= 0.0);
				logP += -1.0 * lambda * finalDelta * nSites;
				
				// if t = 0, return negative infinity
				if (branchLength <= 0.0) {
					return Double.NEGATIVE_INFINITY;
				}
			}
		}
		return logP;
	}
	
	// get the mutation count that's already been assigned
	private int getBranchMutationCount(Node node) {
		int nodeId = node.getNr();
		return mutationStoreInput.get().getMutationCount(nodeId);
    }
	
	// get current state
	private int getCurrentState(Node node, int index) {
		int nodeId = node.getNr();
		return mutationStoreInput.get().getFromState(nodeId, index);
	}
	
	// get next state
	private int getNextState(Node node, int index) {
		int nodeId = node.getNr();
		return mutationStoreInput.get().getToState(nodeId, index);
	}
	
	// get the mutation time that's already been assigned
	private double getBranchSiteMutationTime(Node node, int index) {
		int nodeId = node.getNr();
		return mutationStoreInput.get().getMutationTimes(nodeId, index);
	}
	
	// calculate log(n!)
	// TODO: probably a faster way to do this
	private static double logFactorial(int n) {
	    double sum = 0;
	    for(int i=1;i<=n;i++) {
	        sum+=Math.log(n);
	    }
	    return sum;
	}
	
	@Override
	public boolean requiresRecalculation() {
		// check if MutationStore changed
		MutationStore mutationStore = mutationStoreInput.get();
		if (super.requiresRecalculation()) { // check default things for changes
			return true;
		}
		
//		System.out.println("Checking Store ID: " + System.identityHashCode(mutationStore) + " | isDirty: " + mutationStore.isDirtyCalculation());
		
		// check MutationStore for changes
		if (mutationStore.isDirtyCalculation() || mutationStore.somethingIsDirty()) {
//		if (mutationStore != null && mutationStore.isDirtyCalculation()) {
			return true;
		}
		
		return false;
	}
}
