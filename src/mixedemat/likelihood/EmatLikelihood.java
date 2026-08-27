package mixedemat.likelihood;

//BEAST2 base class import
import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.likelihood.TreeLikelihood;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.Tree;
import beast.base.evolution.tree.TreeInterface;
import beast.base.evolution.substitutionmodel.SubstitutionModel;
import beast.base.evolution.substitutionmodel.EigenDecomposition;
import beast.base.evolution.substitutionmodel.GeneralSubstitutionModel;
import java.util.*;

// new class imports
import mixedemat.mutations.*;

@Description("Calculates EMAT likelihood for explicit mutation annotated trees")
public class EmatLikelihood extends TreeLikelihood {
	
	public final Input<MutationStore> mutationStoreInput = new Input<>("mutationStore",
			"mutation store instance managed by mcmc",
			Input.Validate.REQUIRED);
	
	public final Input<SubstitutionModel> substModelInput = new Input<>(
			"substitutionModel",
			"substitution model used for likelihood calculations",
			Input.Validate.REQUIRED);
	
	public final Input<Boolean> constantSitesInput = new Input<>(
			"constantSites",
			"if true, no mutations, and likelihood can be calculated from branch lengths only",
			false);
	
	private int[] taxonIndexByNodeNr; // map tip taxon indices to node number
	private int[][] observedStateByTaxon; // [taxonIndex][site] -> observed state, or -1/ambiguous

	protected ConstantLikelihoodCore constantCore; // core to compute the time spent as gaps or N

	// TEMPORARY diagnostic: breaks down which check inside traverse()/checkTipConsistency() is
	// responsible for forcing logP = -Infinity, to find out whether tree topology/branch-length
	// operators (which don't know about MutationStore) are the dominant cause of non-convergence
	private boolean debug = true;
	private long totalCalls = 0;
	private long rejectedBranchTimeOverflow = 0; // finalDelta < 0.0: branch shrank below an existing mutation's time
	private long rejectedOutOfOrderOnBranch = 0; // delta < 0.0: mutation times out of order on a branch
	private long rejectedImpossibleSubstitution = 0; // q_ij <= 0.0
	private long rejectedTipMismatch = 0; // checkTipConsistency() failed
	

	@Override
    public void initAndValidate() {
        super.initAndValidate();
        // super.initAndValidate() leaves branchRateModel unset when it finds a usable
        // Beagle instance and returns early, but EmatLikelihood always needs it directly.
        if (branchRateModel == null) {
            branchRateModel = branchRateModelInput.get() != null ? branchRateModelInput.get() : new StrictClockModel();
        }
        
        TreeInterface tree = treeInput.get();
        taxonIndexByNodeNr = new int[tree.getNodeCount()];
        // store tip nodes and numbers
        for (Node tip : tree.getExternalNodes()) {
        	taxonIndexByNodeNr[tip.getNr()] = dataInput.get().getTaxonIndex(tip.getID());
        }
        
        
        Alignment data = dataInput.get();
        int nTaxa = data.getTaxonCount();
        int nSites = data.getSiteCount();
        observedStateByTaxon = new int[nTaxa][nSites];
        for (int taxonIndex = 0; taxonIndex < nTaxa; taxonIndex++) {
            for (int site = 0; site < nSites; site++) {
                int patternIndex = data.getPatternIndex(site);
                observedStateByTaxon[taxonIndex][site] = data.getPattern(taxonIndex, patternIndex);
            }
        }
    }
	
	protected void initCore() {
		final int nodeCount = treeInput.get().getNodeCount();
		
		// TODO: added this line to get code to build / run for now with no N sites
		  likelihoodCore.initialize(nodeCount, dataInput.get().getPatternCount(),
		             m_siteModel.getCategoryCount(), true, m_useAmbiguities.get());
		  
			int[] stateOfPattern = new int[dataInput.get().getPatternCount()];
		  
		// get the non gap/N state of each pattern
		for (int i = 0; i < dataInput.get().getPatternCount(); i++) {
			int code = dataInput.get().getPattern(0, i);
			if (code >= dataInput.get().getDataType().getStateCount())
				stateOfPattern[i] = -1;
			else
				stateOfPattern[i] = code;
		}
		
		// TODO: added to get code to build for now to run with no N sites
		constantCore = new ConstantLikelihoodCore();
		constantCore.initialize(nodeCount, dataInput.get().getPatternCount(), stateOfPattern);
		for (int i = 0; i < nodeCount; i++) {
			constantCore.createNodeUnknowns(i);
		}
		
		// TODO make sure this is for the constant sites only
//		constantCore.initialize(nodeCount, dataInput.get().getPatternCount(), stateOfPattern);
		setStates(treeInput.get().getRoot(), dataInput.get().getPatternCount());
		
		hasDirt = Tree.IS_FILTHY;
		for (int i = 0; i < treeInput.get().getNodeCount(); i++) {
            boolean[] isUnknown = new boolean[dataInput.get().getPatternCount()];
			constantCore.setNodeNodeUnknown(i, isUnknown);
		}
	}
	
	@Override
    protected void setStates(Node node, int patternCount) {
        if (node.isLeaf()) {
            int i;
            boolean[] isUnknown = new boolean[patternCount];
            int taxonIndex = this.getTaxonIndex(node.getID(), alignment);
            for (i = 0; i < patternCount; i++) {
                int code = alignment.getPattern(taxonIndex, i);
                if (code >= alignment.getDataType().getStateCount())
                	isUnknown[i] = true;
            }
            constantCore.setLeafNodeUnknown(node.getNr(), isUnknown);

        } else {
            setStates(node.getLeft(), patternCount);
            setStates(node.getRight(), patternCount);
        }
    }
	
    private int getTaxonIndex(String taxon, Alignment data) {
        int taxonIndex = data.getTaxonIndex(taxon);
        if (taxonIndex == -1) {
        	if (taxon.startsWith("'") || taxon.startsWith("\"")) {
                taxonIndex = data.getTaxonIndex(taxon.substring(1, taxon.length() - 1));
            }
            if (taxonIndex == -1) {
            	throw new RuntimeException("Could not find sequence " + taxon + " in the alignment");
            }
        }
        return taxonIndex;
	}

	
	@Override
    public double calculateLogP() {
        // If alignment has 0 sites, return 0.0
        if (dataInput.get() == null || 
            dataInput.get().getPatternCount() == 0 || 
            dataInput.get().getPatternWeight(0) == 0) {
            return logP;
        }

        // otherwise, calculate EMAT likelihood
        // separate calculations for constant sites (no mutations)
//        logP = constantSitesInput.get() ? computeConstantLogP() : computeEMATLogP();
        logP = computeEMATLogP();
        return logP;
    }
	
	private double computeEMATLogP() {
		SubstitutionModel substModel = substModelInput.get();
		MutationStore mutationStore = mutationStoreInput.get();

		totalCalls++;
		if (debug && totalCalls % 1000 == 0) {
			System.err.println("EmatLikelihood calls=" + totalCalls
					+ " branchTimeOverflow=" + rejectedBranchTimeOverflow
					+ " outOfOrder=" + rejectedOutOfOrderOnBranch
					+ " impossibleSubst=" + rejectedImpossibleSubstitution
					+ " tipMismatch=" + rejectedTipMismatch);
		}

		// access the tree
		final TreeInterface tree = treeInput.get();
		Node root = tree.getRoot();
		
        int nSites = dataInput.get().getSiteCount();
        int[] mutationCountsPerSite = mutationStore.getMutationCountsPerSite();
        
        // figure out which sites have 0 mutations
        // because this can change as sites move between classes
        
        List<Integer> zeroMutationSites = new ArrayList<>();
        List<Integer> activeSites = new ArrayList<>();
        for (int site = 0; site < nSites; site++) {
        	if (mutationCountsPerSite[site] == 0) {
        		zeroMutationSites.add(site);}
        	else {
        		activeSites.add(site);
        	}
        }
		
		EigenDecomposition eigen = substModel.getEigenDecomposition(null);
		
		// eigenvalues and eigenvectors take base frequencies into account already
		double[] E = eigen.getEigenValues();  // real parts of eigenvalues
		double[] V = eigen.getEigenVectors(); // right eigenvectors
		double[] Vinv = eigen.getInverseEigenVectors(); // left eigenvectors
		
		// calculate Q_ij = sum_k (V_ik & E_k * Vinv_kj)
		double[][] Q = new double[4][4];
		for (int i = 0; i < 4; i++) {
			for (int j = 0; j < 4; j++) {
				double sum = 0.0;
				for (int k = 0; k < 4; k++) {
					sum += V[i * 4 + k] * E[k] * Vinv[k * 4 + j];
				}
				Q[i][j] = sum;
			}
		}
//		
//		for (int x = 0; x < Q.length; x++) {
//			for (int y = 0; y < Q[x].length; y++) {
//				System.out.print(Q[x][y] + " ");
//			}
//			System.out.println();
//		}
//		
//		substModel.getEigenDecomposition(null);  // refresh rateMatrix if dirty
//		double[][] test = ((GeneralSubstitutionModel) substModel).getRateMatrix();
		
		// exit rate for state s = total rate of leaving s = -Q[s][s]
		double[] exitRate = new double[4];
		for (int s = 0; s < 4; s++) {
			exitRate[s] = -Q[s][s];
		}
		
		// fast likelihood for constant sites (constant = currently have 0 mutations)
		double logP = computeConstantLogP(exitRate, zeroMutationSites, substModel.getFrequencies());
		
		// slow likelihood for sites with active mutations
		if (!activeSites.isEmpty()) {
			double activeLogP = computeLogPForMutations(Q, exitRate, activeSites, substModel.getFrequencies());
			if (activeLogP == Double.NEGATIVE_INFINITY) {
				return Double.NEGATIVE_INFINITY;
			}
			logP += activeLogP;
		}
		return logP;
	}
		
//		// get per site rate
//		byte[] currentState = new byte[nSites];
//		int[] stateCounts = new int[4];
//		for (int site = 0; site < nSites; site++) {
//			byte s = mutationStore.getRootState(site); // get state at root
//			currentState[site] = s;
//			stateCounts[s]++;
//		}
//		
//		double[] logPHolder = {0.0};
//		for (Node child : root.getChildren()) {
//			if (!(child, currentState, stateCounts, mutationStore, Q, exitRate, logPHolder)) {
//				return Double.NEGATIVE_INFINITY;
//			}
//		}
//		
//		return logPHolder[0];
//	}
	
	// walks through one branch into children, updates currentState / stateCounts
	// siblings see the entering state
	private boolean traverse(Node node, byte[] currentState, int[] stateCounts,
            MutationStore mutationStore, double[][] Q, double[] exitRate,
		            double[] logPHolder, List<Integer> activeSites) {
		int nodeId = node.getNr();
		
		double branchRate = branchRateModel.getRateForBranch(node);		
		double branchTime = node.getLength() * branchRate;
		
		int nMutationsOnBranch = mutationStore.getMutationCount(nodeId);

		// TODO: testing this -- Jacobian correction for storing mutation times as fractions of
		// branch length (tau in [0,1]) rather than absolute time. This method converts tau to
		// absolute time via tau*branchTime before computing the waiting-time density, which is a
		// density with respect to dt -- but tau, not t, is the coordinate actually stored in
		// MutationStore and proposed by mutation-time operators, so the density needs to be
		// expressed with respect to d(tau) instead: t = tau*branchTime => dt/d(tau) = branchTime,
		// so each mutation on this branch contributes one factor of branchTime to the Jacobian.
		// Without this term, EmatLikelihood's density is monotonically decreasing in branch
		// length regardless of mutation count, giving branch-length-changing tree operators no
		// upward pull to counteract branch-length shrinkage.
		if (nMutationsOnBranch > 0) {
			logPHolder[0] += nMutationsOnBranch * Math.log(branchTime);
		}

		// group this branch's mutations by site, sorted by time
		Map<Integer, List<Integer>> bySite = new HashMap<>();
		for (int index = 0; index < nMutationsOnBranch; index++) {
			int site = mutationStore.getSiteIndex(nodeId, index);
			bySite.computeIfAbsent(site, k -> new ArrayList<>()).add(index); // look up value, add it if needed, do nothing if there already
		}
		for (List<Integer> indices : bySite.values()) {
			indices.sort(Comparator.comparingDouble(idx -> mutationStore.getMutationTimes(nodeId, idx)));
		}
		
		Map<Integer, Byte> originalState = new HashMap<>();
		for (int site : bySite.keySet()) {
			originalState.put(site, currentState[site]);
		}
		
		// probability of no mutation
		// every site on this branch did not mutate
		int[] mutatedCountByState = new int[4];
		for (int site : bySite.keySet()) {
			mutatedCountByState[originalState.get(site)]++;
		}
		
		// logP += -lambda * branchLength * nSites;
		// take out the mutated sites since they will get accounted for next
		
		for (int s = 0; s < 4; s++) {
			logPHolder[0] += -exitRate[s] * branchTime * (stateCounts[s] - mutatedCountByState[s]);
		}
		
		// next deal with the mutated states
		for (Map.Entry<Integer, List<Integer>> e : bySite.entrySet()) {
			int site = e.getKey(); // get the site
			byte state = originalState.get(site); // get the state at the site
//			stateCounts[state]--;
			
			double lastTime = 0.0;
			for (int index : e.getValue()) { // go through all the mutations at the site
			     double mutationTime = mutationStore.getMutationTimes(nodeId, index) * branchTime;
//			     byte fromState = mutationStore.getFromState(nodeId, index);
			     // don't trust fromState depending on what happened in the deletion mutation operator
			     // look it up explicitly
			     
			     byte toState = mutationStore.getToState(nodeId, index);
			
			     double delta = mutationTime - lastTime;
			     if (delta < 0.0) {
			    	 rejectedOutOfOrderOnBranch++;
			    	 return false; // means mutation times are out of order on this branch
			     }

//			     double q_ij = Q[fromState][toState];
			     double q_ij = Q[state][toState];
			     if (q_ij <= 0.0) {
//			    	    System.err.println("visitBranch FAILED: nodeId=" + nodeId + " site=" + site
//			    	            + " fromState=" + state + " toState=" + toState + " q_ij=" + q_ij);
			             rejectedImpossibleSubstitution++;
			             return false; // negative infinity
			     }
			
			  // logP += -1.0 * lambda * delta * nSites + nMutations * Math.log(rate x-->y state);
			     logPHolder[0] += -exitRate[state] * delta + Math.log(q_ij);
			     stateCounts[state]--;
			     stateCounts[toState]++; // TODO: not sure when these should be incremented / decremented
			
			     state = toState;
			     lastTime = mutationTime;
			}
				double finalDelta = branchTime - lastTime;
				if (finalDelta < 0.0) {
					rejectedBranchTimeOverflow++;
					return false; // last mutation time is longer than branch length
				}
				
				// account for prob of no event on the remainder of the branch after the mutation (time flows parent --> tip)
				logPHolder[0] += -exitRate[state] * finalDelta;

				currentState[site] = state;
			}
		
			if (node.isLeaf() && !checkTipConsistency(node, currentState, activeSites)) {
				return false;
			}
		
			for (Node child : node.getChildren()) {
				if (!traverse(child, currentState, stateCounts, mutationStore, Q, exitRate, logPHolder, activeSites)) {
				     return false;
				}
		}
		
		// backtrack: restore currentState/stateCounts so siblings see the correct entering state
		for (int site : bySite.keySet()) {
			stateCounts[currentState[site]]--;
			byte original = originalState.get(site);
			currentState[site] = original;
			stateCounts[original]++;
		}
		
		return true;
	}
	
	private boolean checkTipConsistency(Node tip, byte[] currentState, List<Integer> activeSites) {
	    int[] observedStates = observedStateByTaxon[taxonIndexByNodeNr[tip.getNr()]];
	    for (int site : activeSites) {
	    	int observedState = observedStates[site];
	    	if (observedState >= 0 && observedState < 4 && observedState != currentState[site]) {
	    		rejectedTipMismatch++;
	    		return false;
	    	}
	    }
	    return true;
	}
	
	// this function calculates logP for a site with at least one mutation
	private double computeLogPForMutations(double[][] Q, double[] exitRate, List<Integer> activeSites, double[] freq) {
		MutationStore mutationStore = mutationStoreInput.get();
		final TreeInterface tree = treeInput.get();
		Node root = tree.getRoot();
		
		int nSites = dataInput.get().getSiteCount();
		byte[] currentState = new byte[nSites]; // only use non constant sites
		int[] stateCounts = new int[4];
		
		double[] logPHolder = {0.0};
		
		for (int site : activeSites) {
			byte s = mutationStore.getRootState(site);
			currentState[site] = s;
			stateCounts[s]++;
			logPHolder[0] += Math.log(freq[s]); // TODO: check this
		}
		
		for (Node child : root.getChildren()) {
			if (!traverse(child, currentState, stateCounts, mutationStore, Q, exitRate,
					logPHolder, activeSites)) {
				return Double.NEGATIVE_INFINITY;
			}
		}
		
		return logPHolder[0];
	}

	private double[] computeExitRates(SubstitutionModel substModel) {
		EigenDecomposition eigen = substModel.getEigenDecomposition(null);
		
		// eigenvalues and eigenvectors take base frequencies into account already
		double[] E = eigen.getEigenValues();  // real parts of eigenvalues
		double[] V = eigen.getEigenVectors(); // right eigenvectors
		double[] Vinv = eigen.getInverseEigenVectors(); // left eigenvectors
		
		double[] exitRate = new double[4];
		for (int s = 0; s < 4; s++) {
			double sum = 0.0;
			for (int k = 0; k < 4; k++) {
				sum += V[s * 4 + k] * E[k] * Vinv[k * 4 + s];
			}
			exitRate[s] = -1 * sum;
		}
		return exitRate;
	}
	
	private boolean checkIfMutationHistoryWorks() {
		// access the tree
		final TreeInterface tree = treeInput.get();
		int nSites = dataInput.get().getSiteCount();
		
		// walk through tip nodes in tree
		for (Node tip : tree.getExternalNodes()) {
			int taxonIndex = dataInput.get().getTaxonIndex(tip.getID());
			
			// check every site for this tip
			for (int site = 0; site < nSites; site++) {
				// get reconstructed state from MutationStore at the end of the tip's branch
				byte reconstructedState = mutationStoreInput.get().getStateAtTime(tip.getNr(), site, 1.0);
				
				// get observed states from data
				int patternIndex = dataInput.get().getPatternIndex(site);
				int[] patternStates = dataInput.get().getPattern(patternIndex);
				int observedState = patternStates[taxonIndex];
				
				// Ignore ambiguous/gap characters if your alignment uses them (> 3 or code for '?')
	            if (observedState >= 0 && observedState < 4) {
	                if (reconstructedState != observedState) {
	                    // Mismatch detected -> P(Data | M) = 0.0
//	                    System.err.println("checkIfMutationHistoryWorks FAILED: tip=" + tip.getID()
//	                    + " site=" + site + " observed=" + observedState
//	                    + " reconstructed=" + reconstructedState);
	                    return false;
	                }
	            }
			}
		}
		return true; // observed states match mutation history
	}
	

	private double computeConstantLogP(double[] exitRate, List<Integer> nConstantSites, double[] freq) {
		boolean unknowns = false;
		if (unknowns) {
			// do tree traversal to update which sites are known on each branch, uses caching to avoid recomputing things
			traverseUnknown(treeInput.get().getRoot());
		}
			     
		// no mutations so log likelihood = log(-\lambda) * tree length * nsites (with state s)
		// where lambda = exit rate of moving from current state to any other state
		SubstitutionModel substModel = substModelInput.get();
		MutationStore mutationStore = mutationStoreInput.get();
		
		final TreeInterface tree = treeInput.get();
		double totalBranchLength = 0.0;
		for (Node node : tree.getNodesAsArray()) {
			if (!node.isRoot()) {
				totalBranchLength += node.getLength()*branchRateModel.getRateForBranch(node);
			}
		}
		
		if (totalBranchLength <= 0.0) {
			logP = Double.NEGATIVE_INFINITY;
			return logP;
		}

		int[] countAtState = new int[4];
		byte[] currentState = new byte[dataInput.get().getSiteCount()];
		for (int site : nConstantSites) {
			byte rootState = mutationStore.getRootState(site);
			countAtState[rootState]++;
			currentState[site] = rootState;
		}

		// a zero-mutation history is only valid if every tip's observed state actually matches
		// the (unchanging) root state -- traverse()/checkTipConsistency() enforces this for sites
		// with active mutations, but that check never runs for the zero-mutation path
		for (Node tip : tree.getExternalNodes()) {
			if (!checkTipConsistency(tip, currentState, nConstantSites)) {
				logP = Double.NEGATIVE_INFINITY;
				return logP;
			}
		}
		
		logP = 0.0;
		for (int s = 0; s < 4; s++) {
			logP += -exitRate[s] * totalBranchLength * countAtState[s];
			logP += Math.log(freq[s]) * countAtState[s];
			
		}
		
//		// count how many sites are constant at each state
//		int[] siteCountByState = new int[4];
//		int nPatterns = dataInput.get().getPatternCount();
//		for (int pattern = 0; pattern < nPatterns; pattern++) {
//			int[] patternStates = dataInput.get().getPattern(pattern);
//			int state = -1;
//			for (int s : patternStates) {
//				if (s >= 0 && s <  4) {state =s; break;}
//			}
//			if (state == -1) continue; // all gaps = no information
//			siteCountByState[state] += dataInput.get().getPatternWeight(pattern);
//		}
//		
		return logP;
	}
	
	
	protected int traverseUnknown(final Node node) {

		int update = (node.isDirty() | hasDirt);

		int nodeIndex = node.getNr();

		// First update the transition probability matrix(ices) for this branch
		// if (!node.isRoot() && (update != Tree.IS_CLEAN || branchTime !=
		// m_StoredBranchLengths[nodeIndex])) {
		if (!node.isRoot() && (update != Tree.IS_CLEAN )) {
			final Node parent = node.getParent();
			update |= Tree.IS_DIRTY;
		}

		// If the node is internal, update the partial likelihoods.
		if (!node.isLeaf()) {

			// Traverse down the two child nodes
			Node child1 = node.getLeft(); // Two children
			int update1 = traverseUnknown(child1);

			Node child2 = node.getRight();
			int update2 = traverseUnknown(child2);

			// If either child node was updated then update this node too
			if (update1 != Tree.IS_CLEAN || update2 != Tree.IS_CLEAN) {

				final int childNum1 = child1.getNr();
				final int childNum2 = child2.getNr();

				constantCore.setNodePartialsForUpdate(nodeIndex);
				update |= (update1 | update2);
				if (update >= Tree.IS_FILTHY) {
					constantCore.setNodePartialsForUpdate(nodeIndex);
				}				
		
				constantCore.calculatePartials(nodeIndex, childNum1, childNum2);
			}
		}
		return update;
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
	
	@Override
	public boolean requiresRecalculation() {
		// check if MutationStore changed
		MutationStore mutationStore = mutationStoreInput.get();
		if (super.requiresRecalculation() || mutationStore.somethingIsDirty()) { // check default things for changes
			return true;
		}
		
		return false;
	}
}
