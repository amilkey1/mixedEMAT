package mixedEMAT.likelihood;

//BEAST2 base class import
import beast.base.core.Description;
import beast.base.evolution.likelihood.TreeLikelihood;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeInterface;

@Description("Calculates EMAT likelihood for explicit mutation annotated trees")
public class EmatLikelihood extends TreeLikelihood {

	@Override
    public void initAndValidate() {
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
				logP += -lambda * branchLength * nSites + nMutations * Math.log(lambda * branchLength * nSites) - logFactorial(nMutations);
				
				// if t = 0, return negative infinity
				if (logP <= 0.0) {
					return Double.NEGATIVE_INFINITY;
				}
			}
		}
		return logP;
	}
	
	// get the mutation count that's already been assigned
	private int getBranchMutationCount(Node node) {
        Object mutObj = node.getMetaData("mutationCount");
        if (mutObj instanceof Number) {
            return ((Number) mutObj).intValue();
        }
        return 0; // default 0 mutations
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
	
}
