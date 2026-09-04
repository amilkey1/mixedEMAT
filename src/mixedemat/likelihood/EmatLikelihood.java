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
import beast.base.inference.CalculationNode;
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
	
	public final Input<Boolean> cacheMutationLikelihoodInput = new Input<>(
	        "cacheMutationLikelihood",
	        "if true, reuse per-site cached contributions ",
	        false);

	
	private int[] taxonIndexByNodeNr; // map tip taxon indices to node number
	private int[][] observedStateByTaxon; // [taxonIndex][site] -> observed state, or -1/ambiguous

	protected ConstantLikelihoodCore constantCore; // core to compute the time spent as gaps or N
	protected ConstantLikelihoodCore storedConstantCore; // for use in MCMC

	// TODO: temporary debugging code
	private boolean debug = false;
	private long totalCalls = 0;
	private long rejectedBranchTimeOverflow = 0; // finalDelta < 0.0: branch shrank below an existing mutation's time
	private long rejectedOutOfOrderOnBranch = 0; // delta < 0.0: mutation times out of order on a branch
	private long rejectedImpossibleSubstitution = 0; // q_ij <= 0.0
	private long rejectedTipMismatch = 0; // checkTipConsistency() failed
	
	private double cachedConstantLogP;
	private double storedCachedConstantLogP;

	// a non-mutation move can never break 0 mutation site tip consistency
	// don't need to check tip consistency for these cases (this saves time)
	private boolean constantSiteConsistencyVerified;
	private boolean storedConstantSiteConsistencyVerified;
	
	// a non-mutation move can never move sites between active and constant
	// don't need to make a new list of constant and active sites for these cases to save time
	private int[] cachedZeroMutationSites;
	private int[] cachedActiveSites;
	private boolean siteClassificationValid;

	private int[]storedCachedZeroMutationSites;
	private int[] storedCachedActiveSites;
	private boolean storedSiteClassificationValid;
	
	private int[] unknownPatternIndex;
	private int nUnknownPatterns;
	private int[] siteUnknownIndex;
	
	private double[][] cachedQ;
	private double[] cachedExitRate;
	private double[] cachedFreq;
	private boolean substModelCacheValid; // initialize to false
	
	private double[][] storedCachedQ;
	private double[] storedCachedExitRate;
	private double[] storedCachedFreq;
	private boolean storedSubstModelCacheValid;
	
	// reused scratch buffers for computeLogPForMutations()
	// only one call "live" at a time
	private byte[] scratchCurrentState;
	private int[] scratchStateCounts;
	
	// per branch cache of the branch's log likelihood contribute
	// only use when no mutation or length changes and ancestral state has not changed
	private double[][] cachedBranchLogP;
	private int[] currentBranchCacheIndex;
	private int[] storedBranchCacheIndex;
	private boolean branchCacheInitialized = false;

	// per-branch exit-state snapshot, cached alongside cachedBranchLogP so a cache hit can replay
	// the branch's state transition directly instead of re-sorting mutations via MutationStore
	// (this is what actually removes the cost applyBranchStateTransition was still paying)
	private int[][][] cachedBranchExitSites;   // [buf][nodeId] -> distinct site indices touched
	private byte[][][] cachedBranchExitStates; // [buf][nodeId] -> exit state, parallel to the above
	private static final int[] EMPTY_SITES = new int[0];

	@Override
    public void initAndValidate() {
        super.initAndValidate();
        // super.initAndValidate() leaves branchRateModel unset when it finds a usable
        // Beagle instance and returns early, but EmatLikelihood always needs it directly.
        beagle = null;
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
		final int patternCount = dataInput.get().getPatternCount();
		final Alignment data = dataInput.get();
		
		// TODO: added this line to get code to build / run for now with no N sites
		  likelihoodCore.initialize(nodeCount, dataInput.get().getPatternCount(),
		             m_siteModel.getCategoryCount(), true, m_useAmbiguities.get());
		  
		  // separate sites into never ambiguous and ambiguous somewhere
		  // if never ambiguous, can calculate likelihood with regular tree length
		  // if ambiguous, need to track subtrees since unknown sites don't contribute to likelihood
		  unknownPatternIndex = new int[patternCount];
		  nUnknownPatterns = 0;
		  
		  for (int i = 0; i < patternCount; i++) {
			  boolean unknownSomewhere = false;
			  for (int taxon = 0; taxon < data.getTaxonCount(); taxon++) {
				  int code = data.getPattern(taxon,  i);
				  if (code >= data.getDataType().getStateCount()) {
					  unknownSomewhere = true;
					  break;
				  }
			  	}
			  unknownPatternIndex[i] = unknownSomewhere ? nUnknownPatterns++ : -1;
		  }
		  
		  siteUnknownIndex = new int[data.getSiteCount()];
		  for (int site = 0; site < data.getSiteCount(); site++) {
			  siteUnknownIndex[site] = unknownPatternIndex[data.getPatternIndex(site)];
		  }
		  
		  constantCore = new ConstantLikelihoodCore();
		  constantCore.initialize(nodeCount, nUnknownPatterns);

		  for (int i = 0; i < nodeCount; i++) {
			  constantCore.createNodeUnknowns(i);
		  }

		  // per-branch mutation-logP cache (see traverse()); starts uninitialized so the first
		  // computeLogPForMutations() call always does a full computation for every branch,
		  // populating every entry before branchCacheInitialized is set true
		  cachedBranchLogP = new double[2][nodeCount];
		  currentBranchCacheIndex = new int[nodeCount];
		  storedBranchCacheIndex = new int[nodeCount];
		  cachedBranchExitSites = new int[2][nodeCount][];
		  cachedBranchExitStates = new byte[2][nodeCount][];
		  branchCacheInitialized = false;
		  
		  scratchCurrentState = new byte[data.getSiteCount()];
		  scratchStateCounts = new int[4];
		  
		  setStates(treeInput.get().getRoot(), patternCount);
		  hasDirt = Tree.IS_FILTHY;
	}
	
	@Override
    protected void setStates(Node node, int patternCount) {
        if (node.isLeaf()) {
        	boolean[] isUnknown = new boolean[nUnknownPatterns];
            int i;
            int taxonIndex = this.getTaxonIndex(node.getID(), alignment);
            
            for (i = 0; i < patternCount; i++) {
            	int compactIndex = unknownPatternIndex[i];
            	if (compactIndex < 0) {
            		continue; // pattern has no unknowns, don't handle it here
            	}
            	
                int code = alignment.getPattern(taxonIndex, i);
                if (code >= alignment.getDataType().getStateCount())
                	isUnknown[compactIndex] = true;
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
		SubstitutionModel substModel = substModelInput.get();
		
        // If alignment has 0 sites, return 0.0
        if (dataInput.get() == null || 
            dataInput.get().getPatternCount() == 0 || 
            dataInput.get().getPatternWeight(0) == 0) {
            return logP;
        }
        
        MutationStore mutationStore = mutationStoreInput.get();
        
		EigenDecomposition eigen = substModel.getEigenDecomposition(null);
		
		// calculate Q_ij = sum_k (V_ik & E_k * Vinv_kj)
		double[][] Q = new double[4][4];
		double[] exitRate = new double[4];
		
		// per branch mutation cache doesn't know if subst model params changed (Q)
		// figure out Q here
		boolean substModelChangedThisCall = !substModelCacheValid || ((CalculationNode) substModel).isDirtyCalculation();
		boolean branchRateChangedThisCall = (branchRateModel instanceof CalculationNode)
				&& ((CalculationNode) branchRateModel).isDirtyCalculation();
		boolean ratesChangedThisCall = substModelChangedThisCall || branchRateChangedThisCall;

		if (substModelChangedThisCall) {
			// eigenvalues and eigenvectors take base frequencies into account already
			double[] E = eigen.getEigenValues();  // real parts of eigenvalues
			double[] V = eigen.getEigenVectors(); // right eigenvectors
			double[] Vinv = eigen.getInverseEigenVectors(); // left eigenvectors
		
			for (int i = 0; i < 4; i++) {
				for (int j = 0; j < 4; j++) {
					double sum = 0.0;
					for (int k = 0; k < 4; k++) {
						sum += V[i * 4 + k] * E[k] * Vinv[k * 4 + j];
					}
					Q[i][j] = sum;
				}
			}
			
			// exit rate for state s = total rate of leaving s = -Q[s][s]
			for (int s = 0; s < 4; s++) {
				exitRate[s] = -Q[s][s];
			}
		
			// save the existing Q matrix and frequencies
			cachedQ = Q;
			cachedExitRate = exitRate;
			cachedFreq = substModel.getFrequencies();
			substModelCacheValid = true;
		}
		else {
			Q = cachedQ;
			exitRate = cachedExitRate;
		}
		
		
        if (cacheMutationLikelihoodInput.get() && !super.requiresRecalculation()
                && mutationStore.somethingIsDirty()) {
            Integer touched = mutationStore.getTouchedSite();
            if (touched != null) {
                logP = computeEMATLogPWithConstantSiteCache(exitRate, Q, touched);
                return logP;
            }
        }
        
        logP = 0.0;

        // otherwise, calculate EMAT likelihood across all sites
        logP = computeEMATLogP(Q, exitRate, ratesChangedThisCall);
        return logP;
    }
	
	private double computeEMATLogP(double[][] Q, double[] exitRate, boolean ratesChangedThisCall) {
		MutationStore mutationStore = mutationStoreInput.get();
		SubstitutionModel substModel = substModelInput.get();

		totalCalls++;
		if (debug && totalCalls % 1000 == 0) {
			System.err.println("EmatLikelihood calls=" + totalCalls
					+ " branchTimeOverflow=" + rejectedBranchTimeOverflow
					+ " outOfOrder=" + rejectedOutOfOrderOnBranch
					+ " impossibleSubst=" + rejectedImpossibleSubstitution
					+ " tipMismatch=" + rejectedTipMismatch);
		}
		
        int nSites = dataInput.get().getSiteCount();
        int[] mutationCountsPerSite = mutationStore.getMutationCountsPerSite();
        
        // figure out which sites have 0 mutations
        // because this can change as sites move between classes
        // only mutation operators can move a site zero <-> active, so check if reclassification is necessary
        boolean reuseClassification = cacheMutationLikelihoodInput.get()
        		&& siteClassificationValid
        		&& !mutationStore.somethingIsDirty();
        int[] zeroMutationSites;
        int[] activeSites;
        
        if (reuseClassification) {
        	zeroMutationSites = cachedZeroMutationSites;
        	activeSites = cachedActiveSites;
        }
        else {
        	int zeroCount = 0;
        	int activeCount = 0;
        	
        	for (int site = 0; site < nSites; site++) {
        		if (mutationCountsPerSite[site] == 0) {
        			zeroCount++;
        		}
        		else {
        			activeCount++;
        		}
        	}
        		
        	zeroMutationSites = new int[zeroCount];
        	activeSites = new int[activeCount];
        		
        	int z_i = 0; // next free slot in zeroMutationSites
        	int a_i = 0; // next free slot in activeSites
        		
        	for (int site = 0; site < nSites; site++) {
        		if (mutationCountsPerSite[site] == 0) {
        			zeroMutationSites[z_i++] = site;
        		}
        		else {
        			activeSites[a_i++] = site;
        		}
        	}

        	cachedZeroMutationSites = zeroMutationSites;
        	cachedActiveSites = activeSites;
        	siteClassificationValid = true;
        }
		
		// fast likelihood for constant sites (constant = currently have 0 mutations).
		// only mutation operators can break tip consistency, so constantSiteConsistencyVerified can skip that check
		boolean skipConsistencyCheck = cacheMutationLikelihoodInput.get()
				&& constantSiteConsistencyVerified
				&& !mutationStore.somethingIsDirty();
//		double logP = computeConstantLogP(exitRate, zeroMutationSites, substModel.getFrequencies(),
//				skipConsistencyCheck);
		double logP = computeConstantLogP(exitRate, zeroMutationSites, cachedFreq,
				skipConsistencyCheck);
		
		// slow likelihood for sites with active mutations
		if (activeSites.length != 0) {
//			double activeLogP = computeLogPForMutations(Q, exitRate, activeSites, substModel.getFrequencies(), ratesChangedThisCall);
			double activeLogP = computeLogPForMutations(Q, exitRate, activeSites, cachedFreq, ratesChangedThisCall);
			if (activeLogP == Double.NEGATIVE_INFINITY) {
				return Double.NEGATIVE_INFINITY;
			}
			logP += activeLogP;
		}
		return logP;
	}
	
	// walks through one branch into children, updates currentState / stateCounts
	// siblings see the entering state
	private boolean traverse(Node node, byte[] currentState, int[] stateCounts,
            MutationStore mutationStore, double[][] Q, double[] exitRate,
		            double[] logPHolder, int[] activeSites, boolean ancestorDirty) {
		int nodeId = node.getNr();

		boolean thisNodeDirty = !node.isRoot() && node.isDirty() != Tree.IS_CLEAN;

		// only topology change can change the starting state on a branch (IS_FILTHY)
		// height change only (IS_DIRTY) only changes length
		boolean thisNodeTopologyChanged = !node.isRoot() && node.isDirty() >= Tree.IS_FILTHY;

		// mutation operators never touch Node.isDirty() so also check mutationStore isDirty;
		// ancestorDirty also carries a rates-changed-this-call signal from computeLogPForMutations
		// (Q/exitRate/branch-rate model changes touch neither Node nor MutationStore)
		boolean trustworthy = branchCacheInitialized && !ancestorDirty && !thisNodeDirty && !mutationStore.somethingIsDirty();

		if (trustworthy) {
			// branch's length and ancestor's identity unchanged
			// so can use cached value
			logPHolder[0] += cachedBranchLogP[currentBranchCacheIndex[nodeId]][nodeId];

			// find exit state to finish calculation, replaying the cached snapshot directly --
			// no re-sort, no MutationStore re-reads (see applyCachedBranchStateTransition)
			BranchStateSnapshot snapshot = applyCachedBranchStateTransition(nodeId, currentState, stateCounts);

			for (Node child : node.getChildren()) {
				if (!traverse(child, currentState, stateCounts, mutationStore, Q, exitRate, logPHolder, activeSites, false /* ancestorDirty */) ) {
					return false;
				}
			}

			undoBranchStateTransition(currentState, stateCounts, snapshot);
			return true;
		}
		
		double branchLogPBefore = logPHolder[0];
		
		double branchRate = branchRateModel.getRateForBranch(node);		
		double branchTime = node.getLength() * branchRate;
		
		int nMutationsOnBranch = mutationStore.getMutationCount(nodeId);

		// Jacobian correction because mutation times are stored as fractions of branch length [0,1] rather than absolute time
		// m = relative mutation time, t = absolute mutation time, l = branch length
		// t = m * l
		// dt_i / dm_i = l
		// full Jacobian accounts for all mutations = l^n
		
		if (nMutationsOnBranch > 0) {
			logPHolder[0] += nMutationsOnBranch * Math.log(branchTime);
		}

		if (nMutationsOnBranch == 0) {
			// don't need to waste time allocating anything
			for (int s = 0; s < 4; s++) {
				logPHolder[0] += -exitRate[s] * branchTime * stateCounts[s];
			}
			if (node.isLeaf() && !checkTipConsistency(node, currentState, activeSites)) {
				return false;
			}

			// save branch contribution for future caching (no mutations -> nothing to backtrack)
			double zeroBranchLogP = logPHolder[0] - branchLogPBefore;
			currentBranchCacheIndex[nodeId] = 1 - currentBranchCacheIndex[nodeId];
			cachedBranchLogP[currentBranchCacheIndex[nodeId]][nodeId] = zeroBranchLogP;
			cachedBranchExitSites[currentBranchCacheIndex[nodeId]][nodeId] = EMPTY_SITES;

			boolean zeroChildAncestorDirty = ancestorDirty || thisNodeTopologyChanged;
			for (Node child : node.getChildren()) {
				if (!traverse(child, currentState, stateCounts, mutationStore, Q, exitRate, logPHolder, activeSites, zeroChildAncestorDirty)) {
					return false;
				}
			}
			return true;
		}
		
		// access branch's mutations by site
		int[] siteOf = new int[nMutationsOnBranch];
		double[] timeOf = new double[nMutationsOnBranch];
		for (int i = 0; i < nMutationsOnBranch; i++) {
			siteOf[i] = mutationStore.getSiteIndex(nodeId, i);
			timeOf[i] = mutationStore.getMutationTimes(nodeId, i);
		}
		
		// sort them by time
	    int[] order = new int[nMutationsOnBranch];
	    for (int i = 0; i < nMutationsOnBranch; i++) order[i] = i;
	    for (int i = 1; i < nMutationsOnBranch; i++) {
	        int key = order[i];
	        int keySite = siteOf[key];
	        double keyTime = timeOf[key];
	        int j = i - 1;
	        while (j >= 0 && (siteOf[order[j]] > keySite
	                || (siteOf[order[j]] == keySite && timeOf[order[j]] > keyTime))) {
	            order[j + 1] = order[j];
	            j--;
	        }
	        order[j + 1] = key;
	    }
		
		
		// track the branch's start state pre-mutations
		int[] distinctSites = new int[nMutationsOnBranch];
		byte[] enteringStates = new byte[nMutationsOnBranch];
		int distinctCount = 0;
		for (int k = 0; k < nMutationsOnBranch; k++) {
			if (k == 0 || siteOf[order[k]] != siteOf[order[k-1]]) {
				int site = siteOf[order[k]];
				distinctSites[distinctCount] = site;
				enteringStates[distinctCount] = currentState[site];
				distinctCount++;
			}
		}
		
		int[] mutatedCountByState = new int[4];
		for (int d = 0; d < distinctCount; d++) {
			mutatedCountByState[enteringStates[d]]++;
		}
		
		for (int s = 0; s < 4; s++) {
			logPHolder[0] += -exitRate[s] * branchTime * (stateCounts[s] - mutatedCountByState[s]);
		}
		
		
		// next deal with the mutations chronologically
		int k = 0;
		while (k < nMutationsOnBranch) {
			int site = siteOf[order[k]];
			byte state = currentState[site];
			double lastTime = 0.0;
			
			while (k < nMutationsOnBranch && siteOf[order[k]] == site) {
				int index = order[k];
				double mutationTime = timeOf[index] * branchTime;
				byte toState = mutationStore.getToState(nodeId, index);
				
				double delta = mutationTime - lastTime;
				if (delta < 0.0) {
					rejectedOutOfOrderOnBranch++;
					return false;
				}
				
			     double q_ij = Q[state][toState];
			     if (q_ij <= 0.0) {
//			    	    System.err.println("visitBranch FAILED: nodeId=" + nodeId + " site=" + site
//			    	            + " fromState=" + state + " toState=" + toState + " q_ij=" + q_ij);
			             rejectedImpossibleSubstitution++;
			             return false; // negative infinity
			     }
			     
			     logPHolder[0] += -exitRate[state] * delta + Math.log(q_ij);
			     stateCounts[state]--;
			     stateCounts[toState]++;
			
			     state = toState;
			     lastTime = mutationTime;
			     k++;
			}
			
			double finalDelta = branchTime - lastTime;
			if (finalDelta < 0.0) {
				rejectedBranchTimeOverflow++;
				return false;
			}
			logPHolder[0] += -exitRate[state] * finalDelta;
			currentState[site] = state;
		}
		
		if (node.isLeaf() && !checkTipConsistency(node, currentState, activeSites)) {
			return false;
		}

	    // save branch contribution for future caching
	    double branchLogP = logPHolder[0]  - branchLogPBefore;
	    currentBranchCacheIndex[nodeId] = 1 - currentBranchCacheIndex[nodeId];
	    cachedBranchLogP[currentBranchCacheIndex[nodeId]][nodeId] = branchLogP;

	    byte[] exitStates = new byte[distinctCount];
	    for (int d = 0; d < distinctCount; d++) {
	    	exitStates[d] = currentState[distinctSites[d]];
	    }
	    cachedBranchExitSites[currentBranchCacheIndex[nodeId]][nodeId] = Arrays.copyOf(distinctSites, distinctCount);
	    cachedBranchExitStates[currentBranchCacheIndex[nodeId]][nodeId] = exitStates;

	    boolean childAncestorDirty = ancestorDirty || thisNodeTopologyChanged;
	    for (Node child : node.getChildren()) {
	    	if (!traverse(child, currentState, stateCounts, mutationStore, Q, exitRate, logPHolder, activeSites, childAncestorDirty)) {
	    		return false;
	    	}
	    }
	    
		
		// backtrack: restore currentState/stateCounts so siblings see the correct entering state
	    for (int d = 0; d < distinctCount; d++) {
	        int site = distinctSites[d];
	        byte original = enteringStates[d];
	        stateCounts[currentState[site]]--;
	        currentState[site] = original;
	        stateCounts[original]++;
	    }

		return true;
	}

	// holds info to reverse applyBranchStateTransition
	// touched sites, what state each site had when entering the branch
	private static final class BranchStateSnapshot {
		final int[] distinctSites;
		final byte[] enteringStates;
		BranchStateSnapshot(int[] distinctSites, byte[] enteringStates) {
			this.distinctSites = distinctSites;
			this.enteringStates = enteringStates;
		}
	}

	// update states with cached states
	private BranchStateSnapshot applyCachedBranchStateTransition(int nodeId, byte[] currentState, int[] stateCounts) {
		int[] sites = cachedBranchExitSites[currentBranchCacheIndex[nodeId]][nodeId];
		if (sites.length == 0) {
			return null;
		}
		byte[] exitStates = cachedBranchExitStates[currentBranchCacheIndex[nodeId]][nodeId];
		byte[] enteringStates = new byte[sites.length];
		for (int d = 0; d < sites.length; d++) {
			int site = sites[d];
			byte entering = currentState[site];
			enteringStates[d] = entering;
			stateCounts[entering]--;
			stateCounts[exitStates[d]]++;
			currentState[site] = exitStates[d];
		}
		return new BranchStateSnapshot(sites, enteringStates);
	}

	// reverse applyBranchStateTransition
	private void undoBranchStateTransition(byte[] currentState, int[] stateCounts,
			BranchStateSnapshot snapshot) {
		if (snapshot == null) {
			return;
		}
		for (int d = 0; d < snapshot.distinctSites.length; d++) {
			int site = snapshot.distinctSites[d];
			byte original = snapshot.enteringStates[d];
			stateCounts[currentState[site]]--;
			currentState[site] = original;
			stateCounts[original]++;
		}
	}
	
	// check if mutation history is consistent with sampled tips
	private boolean checkTipConsistency(Node tip, byte[] currentState, int[] activeSites) {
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
	private double computeLogPForMutations(double[][] Q, double[] exitRate, int[] activeSites, double[] freq,
			boolean ratesChangedThisCall) {
		MutationStore mutationStore = mutationStoreInput.get();
		final TreeInterface tree = treeInput.get();
		Node root = tree.getRoot();
		
		// reused across calls -- only activeSites entries are ever read/written by traverse()
		// (a branch's mutations only ever reference active sites), so leftover values at other
		// indices are harmless and the array never needs clearing. stateCounts IS an aggregate
		// over all activeSites, though, so it does need zeroing each call.
		byte[] currentState = scratchCurrentState;
		int[] stateCounts = scratchStateCounts;

		stateCounts[0] = 0;
		stateCounts[1] = 0;
		stateCounts[2] = 0;
		stateCounts[3] = 0;
		
		double[] logPHolder = {0.0};
		
		for (int site : activeSites) {
			byte s = mutationStore.getRootState(site);
			currentState[site] = s;
			stateCounts[s]++;
			logPHolder[0] += Math.log(freq[s]);
		}
		
		for (Node child : root.getChildren()) {
			// seed ancestorDirty with ratesChangedThisCall
			// if subst model params change, every branch must recompute instead of using cached value under old model params
			if (!traverse(child, currentState, stateCounts, mutationStore, Q, exitRate,
					logPHolder, activeSites, ratesChangedThisCall /* ancestorDirty */)) {
				return Double.NEGATIVE_INFINITY;
			}
		}

		// every branch that was reached above now has a freshly-written cache entry, so from
		// here on traverse() may trust cached entries wherever isDirty()/ancestorDirty say so
		branchCacheInitialized = true;

		return logPHolder[0];
	}
	

	private double computeConstantLogP(double[] exitRate, int[] nConstantSites, double[] freq,
			boolean skipConsistencyCheck) {
		boolean unknowns = true;
		if (unknowns) {
			// do tree traversal to update which sites are known on each branch, uses caching to avoid recomputing things
			traverseUnknown(treeInput.get().getRoot());
		}
			     
		// no mutations so log likelihood = log(-\lambda) * tree length * nsites (with state s)
		// where lambda = exit rate of moving from current state to any other state
		MutationStore mutationStore = mutationStoreInput.get();
		
		final TreeInterface tree = treeInput.get();
		double totalBranchLength = 0.0;
		for (Node node : tree.getNodesAsArray()) {
			if (!node.isRoot()) {
				totalBranchLength += node.getLength()*branchRateModel.getRateForBranch(node);
			}
		}
		
		if (totalBranchLength <= 0.0) {
			return Double.NEGATIVE_INFINITY;
		}
		
		// split unknown sites off
		int[] countAtState = new int[4];
		int[] unknownCountAtState = new int[4];
		byte[] currentState = new byte[dataInput.get().getSiteCount()];
		List<Integer> unknownConstantSites = new ArrayList<>();
		
		for (int site : nConstantSites) {
			byte rootState = mutationStore.getRootState(site);
			
			countAtState[rootState]++;
			currentState[site] = rootState;
			
			if (siteUnknownIndex[site] >= 0) {
				unknownConstantSites.add(site);
				unknownCountAtState[rootState]++;
			}
		}

		// need to check if tips' observed states match root state
		// if skipConsistencyCheck = true, constant sites are known to be valid
		// non-mutation operators can't break tip consistency (this was set already)
		if (!skipConsistencyCheck) {
			for (Node tip : tree.getExternalNodes()) {
				if (!checkTipConsistency(tip, currentState, nConstantSites)) {
					return Double.NEGATIVE_INFINITY;
				}
			}
			constantSiteConsistencyVerified = true;
		}
		
		// sites with no unknowns can just use the total branch length
		// sites with unknowns have to remove branch lengths that don't contribute to the likelihood
		for (int s = 0; s < 4; s++) {
			int nonUnknownCount = countAtState[s] - unknownCountAtState[s];
			logP += -exitRate[s] * totalBranchLength * nonUnknownCount;
			logP += Math.log(freq[s]) * countAtState[s];
		}
		
		
		if (!unknownConstantSites.isEmpty()) {
			double[] effectiveLengths = effectiveBranchLengths(unknownConstantSites, totalBranchLength);
			for (int k = 0; k < unknownConstantSites.size(); k++) {
				int site = unknownConstantSites.get(k);
				logP += -exitRate[currentState[site]] * effectiveLengths[k];
				if (effectiveLengths[k] == 0.0) {
					// if a site is only unknown, log likelihood should be 0
					// remove the base state frequency contribution
//					logP -= Math.log(freq[currentState[site]]);
					// or set logP = 0 to avoid unnecessary computation
					logP = 0.0;
				}
			}
		}

		cachedConstantLogP = logP;
		return logP;
	}

	// calculate effective branch lengths for a single site, removing branch lengths for unknowns
	private double effectiveBranchLength(int site, double totalBranchLength) {
		int compactIndex = siteUnknownIndex[site];
		if (compactIndex < 0) {
			return totalBranchLength;
		}

		double length = 0.0;
		for (Node node : treeInput.get().getNodesAsArray()) {
			if (node.isRoot()) {
				continue;
			}
			if (!constantCore.isUnknown(node.getNr(), compactIndex)) {
				length += node.getLength() * branchRateModel.getRateForBranch(node);
			}
		}
		return length;
	}

	// calculate effectiveBranchLength for multiple unknown sites at once
	// and return multiple branch lengths
	private double[] effectiveBranchLengths(List<Integer> sites, double totalBranchLength) {
		int n = sites.size();
		double[] lengths = new double[n];
		int[] compactIndices = new int[n];
		for (int k = 0; k < n; k++) {
			compactIndices[k] = siteUnknownIndex[sites.get(k)];
			if (compactIndices[k] < 0) {
				lengths[k] = totalBranchLength; // this shouldn't happen because this function shouldn't be called on non unknown sites
			}
		}

		for (Node node : treeInput.get().getNodesAsArray()) {
			if (node.isRoot()) {
				continue;
			}
			double len = node.getLength() * branchRateModel.getRateForBranch(node);
			int nodeNr = node.getNr();
			for (int k = 0; k < n; k++) {
				if (compactIndices[k] >= 0 && !constantCore.isUnknown(nodeNr, compactIndices[k])) {
					lengths[k] += len;
				}
			}
		}
		return lengths;
	}
		
	
	protected int traverseUnknown(final Node node) {

		int update = (node.isDirty() | hasDirt);

		int nodeIndex = node.getNr();

		// First update the transition probability matrix(ices) for this branch
		// if (!node.isRoot() && (update != Tree.IS_CLEAN || branchTime !=
		// m_StoredBranchLengths[nodeIndex])) {
		if (!node.isRoot() && (update != Tree.IS_CLEAN )) {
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
		
				constantCore.calculatePartials(nodeIndex, childNum1, childNum2);
			}
		}
		return update;
	}
	
	// caches constant sites that didn't get modified in the proposal
	private double computeEMATLogPWithConstantSiteCache(double[] exitRate, double[][] Q, int touched) {
	    SubstitutionModel substModel = substModelInput.get();
	    MutationStore mutationStore = mutationStoreInput.get();
	    final TreeInterface tree = treeInput.get();
	    
		double totalBranchLength = 0.0;
		for (Node node : tree.getNodesAsArray()) {
			if (!node.isRoot()) {
				totalBranchLength += node.getLength()*branchRateModel.getRateForBranch(node);
			}
		}

//	    double[] freq = substModel.getFrequencies();
		double[] freq = cachedFreq;

	    int nSites = dataInput.get().getSiteCount();
	    
	    int[] activeSites;
	    int touchedCount;
	    
	    if (siteClassificationValid) {
	    	activeSites = cachedActiveSites;
	    	touchedCount = mutationStore.getMutationCountAtSite(touched);
	    }
	    else {
	    	int[] mutationCountsPerSite = mutationStore.getMutationCountsPerSite();
	    	int zeroCount = 0;
	    	int activeCount = 0;
	    	
	    	// shouldn't get here but just in case, initialize active sites one by one
	    	
		    for (int site = 0; site < nSites; site++) {
		    	if (mutationCountsPerSite[site] == 0) {
		    		zeroCount++;
		    	}
		    	else {
		    		activeCount++;
		    	}
		    }
		    	
		    int[] zeroMutationSitesFallback = new int[zeroCount];
		    activeSites = new int[activeCount];
		    int z_i = 0; // next free slot in zeroMutationSites
		    int a_i = 0; // next free slot in activesites
		    	
		    for (int site = 0; site < nSites; site++) {
		    	if (mutationCountsPerSite[site] == 0) {
		    		zeroMutationSitesFallback[z_i++] = site;
		    	}
		    	else {
		    		activeSites[a_i++] = site;
		    	}
		    }
		    
		    cachedZeroMutationSites = zeroMutationSitesFallback;
		    cachedActiveSites = activeSites;
		    siteClassificationValid = true;
		    touchedCount = mutationCountsPerSite[touched];
	    }

	    boolean isConstantNow = touchedCount == 0;
	    boolean wasConstant = mutationStore.wasTouchedSiteConstant();

	    if (wasConstant && !isConstantNow) {
	        // site left the constant class: subtract its old contribution
	        byte oldRoot = mutationStore.getTouchedSiteOldRootState();
	        
	        double branchLengthNoUnknowns = effectiveBranchLength(touched, totalBranchLength);
			
	        cachedConstantLogP -= (-exitRate[oldRoot] * branchLengthNoUnknowns + Math.log(freq[oldRoot]));
	        
	        cachedZeroMutationSites = withoutSite(cachedZeroMutationSites, touched);
	        cachedActiveSites = withSite(cachedActiveSites, touched);
	        activeSites = cachedActiveSites;
	    } 
	    else if (!wasConstant && isConstantNow) {
	    	// site entered the constant class
	    	// add its contribution but first verify its consistency (don't trust the operator got this right)
	        byte newRoot = mutationStore.getRootState(touched);
	        byte[] currentState = new byte[nSites];
	        currentState[touched] = newRoot;
	        for (Node tip : treeInput.get().getExternalNodes()) {
	            if (!checkTipConsistency(tip, currentState, new int[] {touched})) {
	                return Double.NEGATIVE_INFINITY;
	            }
	        }

	        double branchLengthNoUnknowns = effectiveBranchLength(touched, totalBranchLength);
	        cachedConstantLogP += (-exitRate[newRoot] * branchLengthNoUnknowns + Math.log(freq[newRoot]));
	        
	        cachedZeroMutationSites = withSite(cachedZeroMutationSites, touched);
	        cachedActiveSites = withoutSite(cachedActiveSites, touched);
	        activeSites = cachedActiveSites;
	    }
	    // else: touched site's class didn't change; cachedConstantLogP untouched; don't need to verify this

	    double total = cachedConstantLogP;
	    if (activeSites.length != 0) {
	        // reached only when !super.requiresRecalculation(), so Q/exitRate/branch-rate are
	        // guaranteed unchanged this call
	        double activeLogP = computeLogPForMutations(Q, exitRate, activeSites, freq, false /* ratesChangedThisCall */);
	        if (Double.isInfinite(activeLogP)) {
	            return Double.NEGATIVE_INFINITY;
	        }
	        total += activeLogP;
	    }
	    return total;
	}
	
	private static int[] withoutSite(int[] sites, int site) {
		int[] copy = new int[sites.length - 1];
		int i = 0;
		for (int s : sites) {
			if (s != site) {
				copy[i++] = s;
			}
		}
		return copy;
	}
	
	private static int[] withSite(int[] sites, int site) {
		int[] copy = Arrays.copyOf(sites, sites.length + 1);
		copy[sites.length] = site; 
		return copy;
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
	
	@Override
	public void store() {
		storedCachedConstantLogP = cachedConstantLogP;
		storedConstantSiteConsistencyVerified = constantSiteConsistencyVerified;
		
		storedCachedZeroMutationSites = cachedZeroMutationSites;
		storedCachedActiveSites = cachedActiveSites;
		storedSiteClassificationValid = siteClassificationValid;
		
		storedCachedQ = cachedQ;
		storedCachedExitRate = cachedExitRate;
		storedSubstModelCacheValid = substModelCacheValid;
		
		storedCachedFreq = cachedFreq;
		
		// currentBranchCacheIndex mutated in place (like BeerLikelihoodCore.store())
		System.arraycopy(currentBranchCacheIndex, 0, storedBranchCacheIndex, 0, currentBranchCacheIndex.length);

		constantCore.store();

		super.store();
	}

	@Override
	public void restore() {
		cachedConstantLogP = storedCachedConstantLogP;
		constantSiteConsistencyVerified = storedConstantSiteConsistencyVerified;
		
		cachedZeroMutationSites = storedCachedZeroMutationSites;
		cachedActiveSites = storedCachedActiveSites;
		siteClassificationValid = storedSiteClassificationValid;
		
		cachedQ = storedCachedQ;
		cachedExitRate = storedCachedExitRate;
		substModelCacheValid = storedSubstModelCacheValid;
		
		cachedFreq = storedCachedFreq;
		
		// pointer swap, not a copy: the buffer slot currentBranchCacheIndex pointed away from
		// during this (rejected) proposal was never overwritten (writes always go to the OTHER
		// slot, via 1 - index), so swapping back to it is a correct, free "undo"
		int[] tmpBranchCacheIndex = currentBranchCacheIndex;
		currentBranchCacheIndex = storedBranchCacheIndex;
		storedBranchCacheIndex = tmpBranchCacheIndex;

		constantCore.restore();

		super.restore();
	}
}
