package mixedemat.likelihood;

//BEAST2 base class import
import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.likelihood.TreeLikelihood;
import beast.base.evolution.sitemodel.SiteModel;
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
	// TEMPORARY diagnostic counters for investigating traverseWithGamma's cache hit rate, remove before finalizing
	private static long diagHit = 0;
	private static long diagMissNotInit = 0;
	private static long diagMissAncestorDirty = 0;
	private static long diagMissThisNodeDirty = 0;
	private static long diagMissMutationDirty = 0;
	private static long diagMissNeverCached = 0;
	private long rejectedBranchTimeOverflow = 0; // finalDelta < 0.0: branch shrank below an existing mutation's time
	private long rejectedOutOfOrderOnBranch = 0; // delta < 0.0: mutation times out of order on a branch
	private long rejectedImpossibleSubstitution = 0; // q_ij <= 0.0
	private long rejectedTipMismatch = 0; // checkTipConsistency() failed

	// TEMPORARY line-level timing instrumentation for traverse()'s active-mutation-path, remove before finalizing
	private long traverseActiveCalls = 0;
	private long traverseReadNanos = 0;      // reading siteOf/timeOf from MutationStore
	private long traverseSortNanos = 0;      // insertion sort by (site, time)
	private long traverseDistinctSetupNanos = 0; // distinctSites/enteringStates/mutatedCountByState bookkeeping
	private long traverseMutationLoopNanos = 0;  // chronological per-mutation logQ/exitRate accumulation
	private long traverseCacheBookkeepingNanos = 0; // exitStates alloc + Arrays.copyOf for branch-state caching

	// TEMPORARY line-level timing instrumentation for traverseWithGamma()'s active-mutation-path
	private long traverseGammaActiveCalls = 0;
	private long traverseGammaReadNanos = 0;
	private long traverseGammaSortNanos = 0;
	private long traverseGammaDistinctSetupNanos = 0;
	private long traverseGammaMutationLoopNanos = 0;
	private long traverseGammaCacheBookkeepingNanos = 0;

	// TEMPORARY diagnostic: estimate how much of the tree a per-branch mutation-dirty cache could
	// keep trustworthy, by measuring how many nodes (touched branches + descendants) get
	// invalidated on iterations where a mutation-changing operator actually fired. Remove before
	// finalizing -- see MutationStore.diagMutationTracking.
	private long diagMutationProposalCount = 0;
	private long diagMutationInvalidatedSum = 0;
	private long diagMutationTotalNodeCountSum = 0;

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
	
	private double[] cachedLogQ;
	private double[] cachedExitRate;
	private double[] cachedLogFreq;
	private boolean substModelCacheValid; // initialize to false
	
	private double[] storedCachedLogQ;
	private double[] storedCachedExitRate;
	private double[] storedCachedLogFreq;
	private boolean storedSubstModelCacheValid;

	// reused scratch buffers for computeLogPForMutations()
	// only one call "live" at a time
	private byte[] scratchCurrentState;
	private int[] scratchStateCounts;

	// use these scratch buffers for traverse() active mutation case
	// avoid reallocating new nMutationsOnBranch-sized arrays for each branch visit
	private int[][] scratchSiteOf;
	private double[][] scratchTimeOf;
	private byte[][] scratchToState;
	private int[][] scratchOrder;
	private int[][] scratchDistinctSites;
	private byte[][] scratchEnteringStates;
	// can reuse mutatedCountByState because always size 4 and does not need to survive recursion
	private int[] scratchMutatedCountByState;

	// use these scratch buffers for traverseWithGamma()'s active mutation case (mirrors the
	// scratch* buffers above for traverse(), kept separate since the two methods are never both
	// active for the same model -- numCat is fixed for the life of an EmatLikelihood instance)
	private int[][] scratchGammaSiteOf;
	private double[][] scratchGammaTimeOf;
	private byte[][] scratchGammaToState;
	private int[][] scratchGammaOrder;
	private int[][] scratchGammaDistinctSites;
	private int[][] scratchGammaDistinctLocalSites;
	private byte[][] scratchGammaEnteringStates;
	private boolean[][] scratchGammaWasAlreadyDiverged;

	// per branch cache of the branch's log likelihood contribute
	// only use when no mutation or length changes and ancestral state has not changed
	private double[][] cachedBranchLogP;
	private int[] currentBranchCacheIndex;
	private int[] storedBranchCacheIndex;
	private boolean branchCacheInitialized = false;
	
	private double[] cachedCategoryRates;
	private double[] cachedCategoryProportions;
	private boolean categoryCacheValid = false;
	
	private double[] storedCachedCategoryRates;
	private double[] storedCachedCategoryProportions;
	private boolean storedCategoryCacheValid;
	
	// root state caching
	private byte[] cachedConstantSiteRootState;
	private int[] cachedConstantSiteCountAtState;
	private int[] cachedConstantSiteUnknownCountAtState;
	private List<Integer> cachedConstantSiteUnknownList;
	private boolean constantSiteRootStateCacheValid;
	
	private byte[] storedCachedConstantSiteRootState;
	private int[] storedCachedConstantSiteCountAtState;
	private int[] storedCachedConstantSiteUnknownCountAtState;
	private List<Integer> storedCachedConstantSiteUnknownList;
	private boolean storedConstantSiteRootStateCacheValid;

	// save exit states for caching to avoid resorting mutations
	// buf is first index (0 or 1) - which slot is current for MCMC accept / reject store / restore
	private int[][][] cachedBranchExitSites;   // [buf][nodeId] -> distinct site indices touched
	private byte[][][] cachedBranchExitStates; // [buf][nodeId] -> exit state, parallel to the above
	private int[][] cachedBranchExitCount;

	// per branch delta cache for traverseWithGamma()
	private static final byte GAMMA_MODE_NONE = 0;     // no valid cache at this buffer slot
	private static final byte GAMMA_MODE_ZERO_MUT = 1; // Phase 1: branch had 0 mutations
	private static final byte GAMMA_MODE_WITH_MUT = 2; // Phase 2: branch had >0 mutations

	// cachedGammaGroupDelta[buf][nodeId][s][c] = -exitRate[s]*branchTime*categRates[c] for that branch
	// valid when cachedGammaBranchMode[buf][nodeId] != GAMMA_MODE_NONE
	private double[][][][] cachedGammaGroupDelta; // [buf][nodeId] -> double[4][numCat]
	private byte[][] cachedGammaBranchMode;       // [buf][nodeId]

	// for Phase 2 when cachedGammaBranchMode[buf][nodeId] == GAMMA_MODE_WITH_MUT
	// diverged is not cached - must be read each time
	private int[][][] cachedGammaMutSiteIndices;    // [buf][nodeId] -> absolute site index
	private byte[][][] cachedGammaMutExitStates;    // [buf][nodeId] -> this branch's exit state for that site
	private double[][][][] cachedGammaMutSiteDelta; // [buf][nodeId][distinctIdx] -> double[numCat], this branch's own contribution to siteTotal (only meaningful if the site is currently active)

	private int[] currentGammaCacheIndex;
	private int[] storedGammaCacheIndex;
	private boolean gammaBranchCacheInitialized = false;

	@Override
    public void initAndValidate() {
        super.initAndValidate();

        // super.initAndValidate() leaves m_siteModel and branchRateModel unset when it finds a
        // usable Beagle instance and returns early (Beagle handles the site model internally in
        // that path), but EmatLikelihood never uses Beagle -- it always needs both directly for
        // its own mutation-history traversal. Recover them the same way TreeLikelihood itself
        // would have, had it not returned early.
        beagle = null;
        if (m_siteModel == null) {
            m_siteModel = (SiteModel.Base) siteModelInput.get();
        }
        m_siteModel.setPropInvariantIsCategory(true); // set +I, will default to 0.0 if not provided in xml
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
		  cachedBranchExitCount = new int[2][nodeCount];
		  branchCacheInitialized = false;
		  
		  scratchCurrentState = new byte[data.getSiteCount()];
		  scratchStateCounts = new int[4];

		  scratchSiteOf = new int[nodeCount][];
		  scratchTimeOf = new double[nodeCount][];
		  scratchToState = new byte[nodeCount][];
		  scratchOrder = new int[nodeCount][];
		  scratchDistinctSites = new int[nodeCount][];
		  scratchEnteringStates = new byte[nodeCount][];
		  scratchMutatedCountByState = new int[4];

		  scratchGammaSiteOf = new int[nodeCount][];
		  scratchGammaTimeOf = new double[nodeCount][];
		  scratchGammaToState = new byte[nodeCount][];
		  scratchGammaOrder = new int[nodeCount][];
		  scratchGammaDistinctSites = new int[nodeCount][];
		  scratchGammaDistinctLocalSites = new int[nodeCount][];
		  scratchGammaEnteringStates = new byte[nodeCount][];
		  scratchGammaWasAlreadyDiverged = new boolean[nodeCount][];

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
		m_siteModel.setPropInvariantIsCategory(true); // make sure pinvar 0 category is true; even if no pinvar, this will still work
		
        // If alignment has 0 sites, return 0.0
        if (dataInput.get() == null || 
            dataInput.get().getPatternCount() == 0 || 
            dataInput.get().getPatternWeight(0) == 0) {
            return logP;
        }
        
        MutationStore mutationStore = mutationStoreInput.get();

        if (debug && MutationStore.diagMutationTracking) {
            int invalidated = mutationStore.diagReadAndClearInvalidatedNodeCount();
            if (invalidated > 0) {
                int totalNodes = treeInput.get().getNodeCount();
                diagMutationProposalCount++;
                diagMutationInvalidatedSum += invalidated;
                diagMutationTotalNodeCountSum += totalNodes;
                if (diagMutationProposalCount % 200 == 0) {
                    System.err.println("DIAG mutation-invalidation: proposals=" + diagMutationProposalCount
                            + " avgInvalidatedFraction=" + (diagMutationInvalidatedSum / (double) diagMutationTotalNodeCountSum));
                }
            }
        }

		EigenDecomposition eigen = substModel.getEigenDecomposition(null);
		
		// calculate Q_ij = sum_k (V_ik & E_k * Vinv_kj)
		double[] Q = new double[16];
		double[] logQ = new double[16];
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
					Q[i*4 + j] = sum;
				}
			}
			
			for (int i = 0; i < 4; i++) {
				for (int j = 0; j < 4; j++) {
					logQ[i*4 + j] = Math.log(Q[i*4 + j]);
				}
			}
			
			// exit rate for state s = total rate of leaving s = -Q[s][s]
			for (int s = 0; s < 4; s++) {
				exitRate[s] = -Q[s*5];
			}
		
			// save the existing Q matrix and frequencies
			cachedLogQ = logQ;
			cachedExitRate = exitRate;
			double[] freqs = substModel.getFrequencies();
			double[] logFreq = new double[4];
			for (int s = 0; s < 4; s++) {
				logFreq[s] = Math.log(freqs[s]);
			}
			cachedLogFreq = logFreq;
			substModelCacheValid = true;
		}
		else {
			logQ = cachedLogQ;
			exitRate = cachedExitRate;
		}
		
		boolean siteModelChangedThisCall = !categoryCacheValid || m_siteModel.isDirtyCalculation();
		if (siteModelChangedThisCall) {
			cachedCategoryRates = m_siteModel.getCategoryRates(null);
			cachedCategoryProportions = m_siteModel.getCategoryProportions(null);
			categoryCacheValid = true;
		}

        if (cacheMutationLikelihoodInput.get() && !super.requiresRecalculation()
                && mutationStore.somethingIsDirty()) {
            Integer touched = mutationStore.getTouchedSite();
            if (touched != null) {
                logP = computeEMATLogPWithConstantSiteCache(exitRate, logQ, touched);
                return logP;
            }
        }
        
        logP = 0.0;

        // otherwise, calculate EMAT likelihood across all sites
        logP = computeEMATLogP(logQ, exitRate, ratesChangedThisCall, siteModelChangedThisCall);
        return logP;
    }

	private double computeEMATLogP(double[] logQ, double[] exitRate, boolean ratesChangedThisCall,
			boolean categoriesChangedThisCall) {
		MutationStore mutationStore = mutationStoreInput.get();

		totalCalls++;
		if (debug && totalCalls % 1000 == 0) {
			System.err.println("EmatLikelihood calls=" + totalCalls
					+ " branchTimeOverflow=" + rejectedBranchTimeOverflow
					+ " outOfOrder=" + rejectedOutOfOrderOnBranch
					+ " impossibleSubst=" + rejectedImpossibleSubstitution
					+ " tipMismatch=" + rejectedTipMismatch);
			System.err.println("  diagHit=" + diagHit
					+ " diagMissNotInit=" + diagMissNotInit
					+ " diagMissAncestorDirty=" + diagMissAncestorDirty
					+ " diagMissThisNodeDirty=" + diagMissThisNodeDirty
					+ " diagMissMutationDirty=" + diagMissMutationDirty
					+ " diagMissNeverCached=" + diagMissNeverCached);
			long traverseTotalNanos = traverseReadNanos + traverseSortNanos + traverseDistinctSetupNanos
					+ traverseMutationLoopNanos + traverseCacheBookkeepingNanos;
			if (traverseTotalNanos > 0) {
				System.err.println(String.format(
						"  traverse active-path breakdown (n=%d calls, total=%.1fms): read=%.1fms(%.1f%%) sort=%.1fms(%.1f%%) distinctSetup=%.1fms(%.1f%%) mutationLoop=%.1fms(%.1f%%) cacheBookkeeping=%.1fms(%.1f%%)",
						traverseActiveCalls, traverseTotalNanos / 1e6,
						traverseReadNanos / 1e6, 100.0 * traverseReadNanos / traverseTotalNanos,
						traverseSortNanos / 1e6, 100.0 * traverseSortNanos / traverseTotalNanos,
						traverseDistinctSetupNanos / 1e6, 100.0 * traverseDistinctSetupNanos / traverseTotalNanos,
						traverseMutationLoopNanos / 1e6, 100.0 * traverseMutationLoopNanos / traverseTotalNanos,
						traverseCacheBookkeepingNanos / 1e6, 100.0 * traverseCacheBookkeepingNanos / traverseTotalNanos));
			}
			long traverseGammaTotalNanos = traverseGammaReadNanos + traverseGammaSortNanos + traverseGammaDistinctSetupNanos
					+ traverseGammaMutationLoopNanos + traverseGammaCacheBookkeepingNanos;
			if (traverseGammaTotalNanos > 0) {
				System.err.println(String.format(
						"  traverseWithGamma active-path breakdown (n=%d calls, total=%.1fms): read=%.1fms(%.1f%%) sort=%.1fms(%.1f%%) distinctSetup=%.1fms(%.1f%%) mutationLoop=%.1fms(%.1f%%) cacheBookkeeping=%.1fms(%.1f%%)",
						traverseGammaActiveCalls, traverseGammaTotalNanos / 1e6,
						traverseGammaReadNanos / 1e6, 100.0 * traverseGammaReadNanos / traverseGammaTotalNanos,
						traverseGammaSortNanos / 1e6, 100.0 * traverseGammaSortNanos / traverseGammaTotalNanos,
						traverseGammaDistinctSetupNanos / 1e6, 100.0 * traverseGammaDistinctSetupNanos / traverseGammaTotalNanos,
						traverseGammaMutationLoopNanos / 1e6, 100.0 * traverseGammaMutationLoopNanos / traverseGammaTotalNanos,
						traverseGammaCacheBookkeepingNanos / 1e6, 100.0 * traverseGammaCacheBookkeepingNanos / traverseGammaTotalNanos));
			}
		}
		
        int nSites = dataInput.get().getSiteCount();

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
        	// read-only: this loop only ever reads mutationCountsPerSite, so the defensive-copy
        	// variant would be pure overhead here -- and fetching it only in this branch (not
        	// unconditionally above) also skips the call entirely on the common reuse path
        	int[] mutationCountsPerSite = mutationStore.getMutationCountsPerSiteReadOnly();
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

		int numCat = cachedCategoryRates.length;
		boolean skipConsistencyCheck = cacheMutationLikelihoodInput.get()
				&& constantSiteConsistencyVerified
				&& !mutationStore.somethingIsDirty();
		double logP = computeConstantLogP(exitRate, zeroMutationSites, cachedLogFreq,
				skipConsistencyCheck, reuseClassification);
		
		// slow likelihood for sites with active mutations
		if (activeSites.length != 0) {
			
			double activeLogP = (numCat == 1) ? computeLogPForMutations(logQ, exitRate, activeSites, cachedLogFreq, ratesChangedThisCall)
					: computeLogPForMutationsWithGamma(logQ, exitRate, activeSites, cachedLogFreq,
							ratesChangedThisCall || categoriesChangedThisCall);
			if (activeLogP == Double.NEGATIVE_INFINITY) {
				return Double.NEGATIVE_INFINITY;
			}
			logP += activeLogP;
		}
		return logP;
	}

	private boolean traverse(Node node, byte[] currentState, int[] stateCounts,
            MutationStore mutationStore, double[] logQ, double[] exitRate,
		            double[] logPHolder, int[] activeSites, boolean ancestorDirty) {
		int nodeId = node.getNr();

		boolean thisNodeDirty = !node.isRoot() && node.isDirty() != Tree.IS_CLEAN;

		// only topology change can change the starting state on a branch (IS_FILTHY)
		// height change only (IS_DIRTY) only changes length
		boolean thisNodeTopologyChanged = !node.isRoot() && node.isDirty() >= Tree.IS_FILTHY;

		// check if mutation store is dirty along with node
		// ancestorDirty deals with rates, so check that too
		boolean trustworthy = branchCacheInitialized && !ancestorDirty && !thisNodeDirty && !mutationStore.somethingIsDirty();

		// if only height is changed, likelihood needs to be recalculated but tip consistency can't be broken, so don't check that again
		boolean discreteOutcomeUnchanged = branchCacheInitialized && !ancestorDirty
				&& thisNodeDirty && !thisNodeTopologyChanged
				&& !mutationStore.somethingIsDirty();

		if (trustworthy) {
			// branch's length and ancestor's identity unchanged
			// so can use cached value
			logPHolder[0] += cachedBranchLogP[currentBranchCacheIndex[nodeId]][nodeId];

			// find exit state to finish calculation, replaying the cached snapshot directly --
			// no re-sort, no MutationStore re-reads (see applyCachedBranchStateTransition)
			BranchStateSnapshot snapshot = applyCachedBranchStateTransition(nodeId, currentState, stateCounts);

			for (Node child : node.getChildren()) {
				if (!traverse(child, currentState, stateCounts, mutationStore, logQ, exitRate, logPHolder, activeSites, false /* ancestorDirty */) ) {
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
			if (node.isLeaf() && !discreteOutcomeUnchanged
					&& !checkTipConsistency(node, currentState, activeSites)) {
				return false;
			}

			// save branch contribution for future caching (no mutations -> nothing to backtrack)
			double zeroBranchLogP = logPHolder[0] - branchLogPBefore;
			currentBranchCacheIndex[nodeId] = 1 - currentBranchCacheIndex[nodeId];
			cachedBranchLogP[currentBranchCacheIndex[nodeId]][nodeId] = zeroBranchLogP;
			cachedBranchExitCount[currentBranchCacheIndex[nodeId]][nodeId] = 0;

			boolean zeroChildAncestorDirty = ancestorDirty || thisNodeTopologyChanged;
			for (Node child : node.getChildren()) {
				if (!traverse(child, currentState, stateCounts, mutationStore, logQ, exitRate, logPHolder, activeSites, zeroChildAncestorDirty)) {
					return false;
				}
			}
			return true;
		}

		traverseActiveCalls++;
		long ts0 = debug ? System.nanoTime() : 0;

		// access branch's mutation by site
		// scratch, reuse ,grow as needed to avoid new allocation for every branch
		if (scratchSiteOf[nodeId] == null || scratchSiteOf[nodeId].length < nMutationsOnBranch) {
			scratchSiteOf[nodeId] = new int[nMutationsOnBranch];
			scratchTimeOf[nodeId] = new double[nMutationsOnBranch];
			scratchToState[nodeId] = new byte[nMutationsOnBranch];
			scratchOrder[nodeId] = new int[nMutationsOnBranch];
			scratchDistinctSites[nodeId] = new int[nMutationsOnBranch];
			scratchEnteringStates[nodeId] = new byte[nMutationsOnBranch];
		}
		int[] siteOf = scratchSiteOf[nodeId];
		double[] timeOf = scratchTimeOf[nodeId];
		byte[] toStateOf = scratchToState[nodeId];
		for (int i = 0; i < nMutationsOnBranch; i++) {
			siteOf[i] = mutationStore.getSiteIndex(nodeId, i);
			timeOf[i] = mutationStore.getMutationTimes(nodeId, i);
			toStateOf[i] = mutationStore.getToState(nodeId, i);
		}

		if (debug) { long ts1 = System.nanoTime(); traverseReadNanos += ts1 - ts0; ts0 = ts1; }

		// sort them by time
	    int[] order = scratchOrder[nodeId];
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

		if (debug) { long ts1 = System.nanoTime(); traverseSortNanos += ts1 - ts0; ts0 = ts1; }

		// track the branch's start state pre-mutations
		int[] distinctSites = scratchDistinctSites[nodeId];
		byte[] enteringStates = scratchEnteringStates[nodeId];
		int distinctCount = 0;
		for (int k = 0; k < nMutationsOnBranch; k++) {
			if (k == 0 || siteOf[order[k]] != siteOf[order[k-1]]) {
				int site = siteOf[order[k]];
				distinctSites[distinctCount] = site;
				enteringStates[distinctCount] = currentState[site];
				distinctCount++;
			}
		}

		int[] mutatedCountByState = scratchMutatedCountByState;
		mutatedCountByState[0] = 0;
		mutatedCountByState[1] = 0;
		mutatedCountByState[2] = 0;
		mutatedCountByState[3] = 0;
		for (int d = 0; d < distinctCount; d++) {
			mutatedCountByState[enteringStates[d]]++;
		}

		for (int s = 0; s < 4; s++) {
			logPHolder[0] += -exitRate[s] * branchTime * (stateCounts[s] - mutatedCountByState[s]);
		}

		if (debug) { long ts1 = System.nanoTime(); traverseDistinctSetupNanos += ts1 - ts0; ts0 = ts1; }

		// next deal with the mutations chronologically
		int k = 0;
		while (k < nMutationsOnBranch) {
			int site = siteOf[order[k]];
			byte state = currentState[site];
			double lastTime = 0.0;
			
			while (k < nMutationsOnBranch && siteOf[order[k]] == site) {
				int index = order[k];
				double mutationTime = timeOf[index] * branchTime;
				byte toState = toStateOf[index];
				
				double delta = mutationTime - lastTime;
				if (delta < 0.0) {
					rejectedOutOfOrderOnBranch++;
					return false;
				}

			     double logQij = logQ[state*4 + toState];
			     if (logQij == Double.NEGATIVE_INFINITY) {
//			    	    System.err.println("visitBranch FAILED: nodeId=" + nodeId + " site=" + site
//			    	            + " fromState=" + state + " toState=" + toState + " q_ij=" + q_ij);
			             rejectedImpossibleSubstitution++;
			             return false; // negative infinity
			     }

			     logPHolder[0] += -exitRate[state] * delta + logQij;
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

		if (debug) { long ts1 = System.nanoTime(); traverseMutationLoopNanos += ts1 - ts0; ts0 = ts1; }

		if (node.isLeaf() && !discreteOutcomeUnchanged
				&& !checkTipConsistency(node, currentState, activeSites)) {
			return false;
		}

	    // save branch contribution for future caching
	    double branchLogP = logPHolder[0]  - branchLogPBefore;
	    currentBranchCacheIndex[nodeId] = 1 - currentBranchCacheIndex[nodeId];
	    cachedBranchLogP[currentBranchCacheIndex[nodeId]][nodeId] = branchLogP;
	    
	    int buf = currentBranchCacheIndex[nodeId];
	    if (cachedBranchExitSites[buf][nodeId] == null || cachedBranchExitSites[buf][nodeId].length < distinctCount) {
	    	cachedBranchExitSites[buf][nodeId] = new int[distinctCount];
	    	cachedBranchExitStates[buf][nodeId] = new byte[distinctCount];
	    }
	    
	    int[] exitSitesBuf = cachedBranchExitSites[buf][nodeId];
	    byte[] exitStatesBuf = cachedBranchExitStates[buf][nodeId];
	    for (int d = 0; d < distinctCount; d++) {
	    	exitSitesBuf[d] = distinctSites[d];
	    	exitStatesBuf[d] = currentState[distinctSites[d]];
	    }
	    
	    cachedBranchExitCount[buf][nodeId] = distinctCount;

		if (debug) { traverseCacheBookkeepingNanos += System.nanoTime() - ts0; }

	    boolean childAncestorDirty = ancestorDirty || thisNodeTopologyChanged;
	    for (Node child : node.getChildren()) {
	    	if (!traverse(child, currentState, stateCounts, mutationStore, logQ, exitRate, logPHolder, activeSites, childAncestorDirty)) {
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
	
	// diverged sites for gamma calculations
	private static final class LocalSiteSet {
		final int[] sites;
		int count = 0;
		LocalSiteSet(int capacity) {
			sites = new int[capacity];
		}
		void add(int local) {
			sites[count++] = local;
		}
	}

//	private boolean traverseWithGamma(Node node, byte[] currentState, int[] stateCounts,
//			boolean[] diverged, double[][] groupTotal, double[][] siteTotal,
//			LocalSiteSet divergedSites, boolean[] mutatingThisBranch, MutationStore mutationStore,
//			double[] logQ, double[] exitRate, double[] categRates, int numCat, int[] activeSites,
//			boolean ancestorDirty) {
//
//		int nodeId = node.getNr();
//
//		boolean thisNodeDirty = !node.isRoot() && node.isDirty() != Tree.IS_CLEAN;
//
//		// check if topology changed
//		boolean thisNodeTopologyChanged = !node.isRoot() && node.isDirty() >= Tree.IS_FILTHY;
//
//		// groupTotal and siteTotal are tree-wide
//		// for caching, can skip recomputing this branch but not walking through the tree
//		int gammaBuf = currentGammaCacheIndex[nodeId];
//		byte gammaMode = cachedGammaBranchMode[gammaBuf][nodeId];
//		boolean trustworthy = gammaBranchCacheInitialized && !ancestorDirty && !thisNodeDirty
//				&& !mutationStore.somethingIsDirty()
//				&& gammaMode != GAMMA_MODE_NONE;
//
//		if (debug) {
//			if (!gammaBranchCacheInitialized) diagMissNotInit++;
//			else if (ancestorDirty) diagMissAncestorDirty++;
//			else if (thisNodeDirty) diagMissThisNodeDirty++;
//			else if (mutationStore.somethingIsDirty()) diagMissMutationDirty++;
//			else if (gammaMode == GAMMA_MODE_NONE) diagMissNeverCached++;
//			else diagHit++;
//		}
//
//		if (trustworthy) {
//			double[][] delta = cachedGammaGroupDelta[gammaBuf][nodeId];
//
//			if (gammaMode == GAMMA_MODE_ZERO_MUT) {
//				// no divergence happens for branch with 0 mutations
//				// so group delta can be applied to the live pool immediately
//				for (int s = 0; s < 4; s++) {
//					if (stateCounts[s] == 0) continue;
//					for (int c = 0; c < numCat; c++) {
//						groupTotal[s][c] += delta[s][c];
//					}
//				}
//
//				for (int i = 0; i < divergedSites.count; i++) {
//					int local = divergedSites.sites[i];
//					byte s = currentState[activeSites[local]];
//					for (int c = 0; c < numCat; c++) {
//						siteTotal[local][c] += delta[s][c];
//					}
//				}
//
//				// don't need to check tip consistency here b/c trustworthy
//				for (Node child : node.getChildren()) {
//					if (!traverseWithGamma(child, currentState, stateCounts, diverged, groupTotal, siteTotal,
//							divergedSites, mutatingThisBranch, mutationStore, logQ, exitRate, categRates, numCat, activeSites,
//							false /* ancestorDirty */)) {
//						return false;
//					}
//				}
//				return true;
//			}
//
//			// GAMMA_MODE_WITH_MUT
//			// reconstruct mutations from cache
//			// first stateCounts bookkeeping, then group delta, then each site's cached contribution
//			// then sites that diverged somewhere but not mutating on this branch
//			int[] mutSiteIndices = cachedGammaMutSiteIndices[gammaBuf][nodeId];
//			byte[] mutExitStates = cachedGammaMutExitStates[gammaBuf][nodeId];
//			double[][] mutSiteDelta = cachedGammaMutSiteDelta[gammaBuf][nodeId];
//			int distinctCount = mutSiteIndices.length;
//			byte[] enteringStates = new byte[distinctCount];
//			int[] localIndices = new int[distinctCount];
//
//			for (int d = 0; d < distinctCount; d++) {
//				int site = mutSiteIndices[d];
//				int local = Arrays.binarySearch(activeSites, site);
//				localIndices[d] = local;
//				enteringStates[d] = currentState[site];
//				if (local >= 0) {
//					mutatingThisBranch[local] = true;
//					// reread which sites are diverged
//					// this depends on tree traversal so don't cache and reread it to be safe
//					if (!diverged[local]) {
//						byte s = enteringStates[d];
//						System.arraycopy(groupTotal[s], 0, siteTotal[local], 0, numCat);
//						diverged[local] = true;
//						divergedSites.add(local);
//						stateCounts[s]--;
//					}
//				}
//				currentState[site] = mutExitStates[d];
//			}
//
//			for (int s = 0; s < 4; s++) {
//				if (stateCounts[s] == 0) continue;
//				for (int c = 0; c < numCat; c++) {
//					groupTotal[s][c] += delta[s][c];
//				}
//			}
//
//			for (int d = 0; d < distinctCount; d++) {
//				int local = localIndices[d];
//				if (local < 0) continue;
//				double[] dvec = mutSiteDelta[d];
//				for (int c = 0; c < numCat; c++) {
//					siteTotal[local][c] += dvec[c];
//				}
//			}
//
//			for (int i = 0; i < divergedSites.count; i++) {
//				int local = divergedSites.sites[i];
//				if (mutatingThisBranch[local]) {
//					continue;
//				}
//				byte s = currentState[activeSites[local]];
//				for (int c = 0; c < numCat; c++) {
//					siteTotal[local][c] += delta[s][c];
//				}
//			}
//
//			// don't need to check tip consistency bc trustworthy
//			for (Node child : node.getChildren()) {
//				if (!traverseWithGamma(child, currentState, stateCounts, diverged, groupTotal, siteTotal,
//						divergedSites, mutatingThisBranch, mutationStore, logQ, exitRate, categRates, numCat, activeSites,
//						false /* ancestorDirty */)) {
//					return false;
//				}
//			}
//
//			for (int d = 0; d < distinctCount; d++) {
//				int site = mutSiteIndices[d];
//				int local = localIndices[d];
//				if (local >= 0) {
//					mutatingThisBranch[local] = false;
//				}
//				currentState[site] = enteringStates[d];
//			}
//			return true;
//		}
//
//		double branchTime = node.getLength() * branchRateModel.getRateForBranch(node);
//		int nMutationsOnBranch = mutationStore.getMutationCount(nodeId);
//
//		if (nMutationsOnBranch == 0) {
//			// need to recompute delta and cache it
//			int writeBuf = 1 - gammaBuf;
//			double[][] delta = cachedGammaGroupDelta[writeBuf][nodeId];
//			// preemptively calculate all possible bases for caching use later
//			for (int s = 0; s < 4; s++) {
//				for (int c = 0; c < numCat; c++) {
//					delta[s][c] = -exitRate[s] * branchTime * categRates[c];
//				}
//			}
//			cachedGammaBranchMode[writeBuf][nodeId] = GAMMA_MODE_ZERO_MUT;
//			currentGammaCacheIndex[nodeId] = writeBuf;
//
//			for (int s = 0; s < 4; s++) {
//				if (stateCounts[s] == 0) continue;
//				for (int c = 0; c < numCat; c++) {
//					groupTotal[s][c] += delta[s][c];
//				}
//			}
//
//				for (int i = 0; i < divergedSites.count; i++) {
//					int local = divergedSites.sites[i];
//					byte s = currentState[activeSites[local]];
//					for (int c = 0; c < numCat; c++) {
//						siteTotal[local][c] += delta[s][c];
//					}
//				}
//
//				if (node.isLeaf() && !checkTipConsistency(node, currentState, activeSites)) {
//					return false;
//				}
//
//				boolean zeroChildAncestorDirty = ancestorDirty || thisNodeTopologyChanged;
//				for (Node child : node.getChildren()) {
//					if (!traverseWithGamma(child, currentState, stateCounts, diverged, groupTotal, siteTotal,
//							divergedSites, mutatingThisBranch, mutationStore, logQ, exitRate, categRates, numCat, activeSites,
//							zeroChildAncestorDirty)) {
//						return false;
//					}
//				}
//				return true;
//			}
//
//			// this branch has mutations but only for some sites
//			// for the sites that don't have mutations, precalculate delta gain
//			int writeBuf = 1 - gammaBuf;
//			double[][] delta = cachedGammaGroupDelta[writeBuf][nodeId];
//			for (int s = 0; s < 4; s++) {
//				for (int c = 0; c < numCat; c++) {
//					delta[s][c] = -exitRate[s] * branchTime * categRates[c];
//				}
//			}
//
//			traverseGammaActiveCalls++;
//			long tg0 = debug ? System.nanoTime() : 0;
//
//			// sort mutations by time
//			// access branch's mutations by site
//			// scratch, reuse, grow as needed to avoid new allocation for every branch
//			if (scratchGammaSiteOf[nodeId] == null || scratchGammaSiteOf[nodeId].length < nMutationsOnBranch) {
//				scratchGammaSiteOf[nodeId] = new int[nMutationsOnBranch];
//				scratchGammaTimeOf[nodeId] = new double[nMutationsOnBranch];
//				scratchGammaToState[nodeId] = new byte[nMutationsOnBranch];
//				scratchGammaOrder[nodeId] = new int[nMutationsOnBranch];
//				scratchGammaDistinctSites[nodeId] = new int[nMutationsOnBranch];
//				scratchGammaDistinctLocalSites[nodeId] = new int[nMutationsOnBranch];
//				scratchGammaEnteringStates[nodeId] = new byte[nMutationsOnBranch];
//				scratchGammaWasAlreadyDiverged[nodeId] = new boolean[nMutationsOnBranch];
//			}
//			int[] siteOf = scratchGammaSiteOf[nodeId];
//			double[] timeOf = scratchGammaTimeOf[nodeId];
//			byte[] toStateOf = scratchGammaToState[nodeId];
//			for (int i = 0; i < nMutationsOnBranch; i++) {
//				siteOf[i] = mutationStore.getSiteIndex(nodeId, i);
//				timeOf[i] = mutationStore.getMutationTimes(nodeId, i);
//				toStateOf[i] = mutationStore.getToState(nodeId, i);
//			}
//
//			if (debug) { long tg1 = System.nanoTime(); traverseGammaReadNanos += tg1 - tg0; tg0 = tg1; }
//
//			// sort them by time
//		    int[] order = scratchGammaOrder[nodeId];
//		    for (int i = 0; i < nMutationsOnBranch; i++) order[i] = i;
//		    for (int i = 1; i < nMutationsOnBranch; i++) {
//		        int key = order[i];
//		        int keySite = siteOf[key];
//		        double keyTime = timeOf[key];
//		        int j = i - 1;
//		        while (j >= 0 && (siteOf[order[j]] > keySite
//		                || (siteOf[order[j]] == keySite && timeOf[order[j]] > keyTime))) {
//		            order[j + 1] = order[j];
//		            j--;
//		        }
//		        order[j + 1] = key;
//		    }
//
//			if (debug) { long tg1 = System.nanoTime(); traverseGammaSortNanos += tg1 - tg0; tg0 = tg1; }
//
//			// track the branch's start state pre-mutations
//			int[] distinctSites = scratchGammaDistinctSites[nodeId];
//			int[] distinctLocalSites = scratchGammaDistinctLocalSites[nodeId];
//			byte[] enteringStates = scratchGammaEnteringStates[nodeId];
//			int distinctCount = 0;
//			boolean[] wasAlreadyDiverged = scratchGammaWasAlreadyDiverged[nodeId];
//
//		    for (int k = 0; k < nMutationsOnBranch; k++) {
//		        if (k == 0 || siteOf[order[k]] != siteOf[order[k - 1]]) {
//		            int site = siteOf[order[k]];
//		            // local < 0 means branch has a mutation record for site that
//		            // activeSite cached classification doesn't currently list as active
//		            // don't touch siteTotal or mutatingThisBranch here
//		            // so this will get silently dropped later since only active sites will be dealt with here
//		            int local = Arrays.binarySearch(activeSites, site);
//		            distinctSites[distinctCount] = site;
//		            distinctLocalSites[distinctCount] = local;
//		            enteringStates[distinctCount] = currentState[site];
//		            if (local >= 0) {
//		                wasAlreadyDiverged[distinctCount] = diverged[local];
//		                mutatingThisBranch[local] = true;
//		                if (!diverged[local]) {
//		                    // first-ever divergence: check this site's individual total out of the group
//		                    byte s = enteringStates[distinctCount];
//		                    System.arraycopy(groupTotal[s], 0, siteTotal[local], 0, numCat); // start from groupTotal
//		                    // groupTotal now becomes an artefact because the site must have a mutation to enter this path
//		                    // so any values left in groupTotal are discarded
//		                    diverged[local] = true;
//		                    divergedSites.add(local);
//		                    stateCounts[s]--; // remove from state counts - state counts only 0 mutation sites
//		                }
//		            }
//		            distinctCount++;
//		        }
//		    }
//			
//			// add sites with 0 mutations, not diverged here
//			for (int s = 0; s < 4; s++) {
//				if (stateCounts[s] == 0) {
//					continue;
//				}
//				for (int c = 0; c < numCat; c++) {
//					groupTotal[s][c] += delta[s][c];
//				}
//			}
//
//			// already diverged sites not mutating on this branch need to get updated here
//			for (int i = 0; i < divergedSites.count; i++) {
//				int local = divergedSites.sites[i];
//				if (mutatingThisBranch[local]) {
//					continue; // walk below will deal with it
//				}
//				byte s = currentState[activeSites[local]];
//				for (int c = 0; c < numCat; c++) {
//					siteTotal[local][c] += delta[s][c];
//				}
//			}
//
//			if (debug) { long tg1 = System.nanoTime(); traverseGammaDistinctSetupNanos += tg1 - tg0; tg0 = tg1; }
//
//			// deal with mutations chronologically
//			// use scratch vector mutSiteDelta[dIdx] for likelihoods instead of siteTotal directly
//			double[][] mutSiteDelta = new double[distinctCount][numCat];
//			byte[] mutExitStates = new byte[distinctCount];
//			int k = 0;
//			int dIdx = 0;
//			while (k < nMutationsOnBranch) {
//				int site = siteOf[order[k]];
//				int local = distinctLocalSites[dIdx];
//				byte state = currentState[site];
//				double lastFraction = 0.0;
//				int mutationsForThisSite = 0;
//				double[] dvec = mutSiteDelta[dIdx];
//
//				while (k < nMutationsOnBranch && siteOf[order[k]] == site) {
//					int index = order[k];
//					double fraction = timeOf[index];
//					double fractionDelta = fraction - lastFraction;
//
//					byte toState = toStateOf[index];
//
//					if (fractionDelta < 0.0) {
//						rejectedOutOfOrderOnBranch++;
//						return false;
//					}
//
//				     double logQij = logQ[state*4 + toState];
//				     if (logQij == Double.NEGATIVE_INFINITY) {
////				    	    System.err.println("visitBranch FAILED: nodeId=" + nodeId + " site=" + site
////				    	            + " fromState=" + state + " toState=" + toState + " q_ij=" + q_ij);
//				             rejectedImpossibleSubstitution++;
//				             return false; // negative infinity
//				     }
//
//				     for (int c = 0; c < numCat; c++) {
//				    	 double delta_c = fractionDelta * branchTime * categRates[c];
//				    	 dvec[c] += -exitRate[state] * delta_c + logQij;
//				     }
//
//				     state = toState;
//				     lastFraction = fraction;
//				     mutationsForThisSite++;
//				     k++;
//				}
//
//				double finalFractionDelta = 1.0 - lastFraction;
//				if (finalFractionDelta < 0.0) {
//					rejectedBranchTimeOverflow++;
//					return false;
//				}
//
//				for (int c = 0; c < numCat; c++) {
//					double categoryBranchTime = branchTime * categRates[c];
//					dvec[c] += -exitRate[state] * (finalFractionDelta * categoryBranchTime);
//					if (mutationsForThisSite > 0) {
//						dvec[c] += mutationsForThisSite * Math.log(categoryBranchTime); // add the jacobian, scaled by rate
//					}
//				}
//				currentState[site] = state;
//				mutExitStates[dIdx] = state;
//
//				if (local >= 0) {
//					for (int c = 0; c < numCat; c++) {
//						siteTotal[local][c] += dvec[c];
//					}
//				}
//				dIdx++;
//		}
//
//		if (debug) { long tg1 = System.nanoTime(); traverseGammaMutationLoopNanos += tg1 - tg0; tg0 = tg1; }
//
//		if (node.isLeaf() && !checkTipConsistency(node, currentState, activeSites)) {
//			return false;
//		}
//
//		// cache the mutation effects
//		cachedGammaMutSiteIndices[writeBuf][nodeId] = Arrays.copyOf(distinctSites, distinctCount);
//		cachedGammaMutExitStates[writeBuf][nodeId] = mutExitStates;
//		cachedGammaMutSiteDelta[writeBuf][nodeId] = mutSiteDelta;
//		cachedGammaBranchMode[writeBuf][nodeId] = GAMMA_MODE_WITH_MUT;
//		currentGammaCacheIndex[nodeId] = writeBuf;
//
//		if (debug) { traverseGammaCacheBookkeepingNanos += System.nanoTime() - tg0; }
//
//		boolean childAncestorDirty = ancestorDirty || thisNodeTopologyChanged;
//		for (Node child : node.getChildren()) {
//			if (!traverseWithGamma(child, currentState, stateCounts, diverged, groupTotal, siteTotal,
//					divergedSites, mutatingThisBranch, mutationStore, logQ, exitRate, categRates, numCat, activeSites,
//					childAncestorDirty)) {
//				return false;
//			}
//		}
//
//		// backtrack: restore currentState/stateCounts so siblings see the correct entering state
//	    for (int d = 0; d < distinctCount; d++) {
//	        int site = distinctSites[d];
//	        int local = distinctLocalSites[d];
//	        if (local >= 0) {
//	            mutatingThisBranch[local] = false;
//	        }
//	        currentState[site] = enteringStates[d];
//	    }
//
//		return true;
//	}
	
	// TODO: trying new approach where likelihood for entire tree is calculated
	// by state and rate
	// and then tree traversal subtracts / adds mutation contributions as needed
	private boolean traverseWithGamma(Node node, byte[] currentState, int[] stateCounts,
			boolean[] diverged, double[][] groupTotal, double[][] siteTotal, double[][] siteLastTouchSnapshot,
			LocalSiteSet divergedSites, boolean[] mutatingThisBranch, MutationStore mutationStore,
			double[] logQ, double[] exitRate, double[] categRates, int numCat, int[] activeSites,
			boolean ancestorDirty) {

		int nodeId = node.getNr();

		boolean thisNodeDirty = !node.isRoot() && node.isDirty() != Tree.IS_CLEAN;

		// check if topology changed
		boolean thisNodeTopologyChanged = !node.isRoot() && node.isDirty() >= Tree.IS_FILTHY;

		// groupTotal and siteTotal are tree-wide
		// for caching, can skip recomputing this branch but not walking through the tree
		int gammaBuf = currentGammaCacheIndex[nodeId];
		byte gammaMode = cachedGammaBranchMode[gammaBuf][nodeId];
		boolean trustworthy = gammaBranchCacheInitialized && !ancestorDirty && !thisNodeDirty
				&& !mutationStore.somethingIsDirty()
				&& gammaMode != GAMMA_MODE_NONE;

		if (debug) {
			if (!gammaBranchCacheInitialized) diagMissNotInit++;
			else if (ancestorDirty) diagMissAncestorDirty++;
			else if (thisNodeDirty) diagMissThisNodeDirty++;
			else if (mutationStore.somethingIsDirty()) diagMissMutationDirty++;
			else if (gammaMode == GAMMA_MODE_NONE) diagMissNeverCached++;
			else diagHit++;
		}

		if (trustworthy) {
			double[][] delta = cachedGammaGroupDelta[gammaBuf][nodeId];

			if (gammaMode == GAMMA_MODE_ZERO_MUT) {
				// no site touches on this branch -- just fold this branch's contribution into
				// the shared group total, exactly like the fresh zero-mutation path does
				for (int s = 0; s < 4; s++) {
					for (int c = 0; c < numCat; c++) {
						groupTotal[s][c] += delta[s][c];
					}
				}

				// trustworthy: nothing changed since this branch was last computed, so tip
				// consistency can't have broken here -- no need to re-check
				for (Node child : node.getChildren()) {
					if (!traverseWithGamma(child, currentState, stateCounts, diverged, groupTotal, siteTotal, siteLastTouchSnapshot,
							divergedSites, mutatingThisBranch, mutationStore, logQ, exitRate, categRates, numCat, activeSites,
							false /* ancestorDirty */)) {
						return false;
					}
				}
				return true;
			}

			// GAMMA_MODE_WITH_MUT: replay this branch's mutation effects from the cache instead
			// of re-reading MutationStore, re-sorting, and recomputing dvec -- the catch-up /
			// dvec / re-snapshot logic itself is identical to the fresh path (see the mutation
			// loop below), just driven by cached per-site values instead of freshly computed ones
			int[] mutSiteIndices = cachedGammaMutSiteIndices[gammaBuf][nodeId];
			byte[] mutExitStates = cachedGammaMutExitStates[gammaBuf][nodeId];
			double[][] mutSiteDelta = cachedGammaMutSiteDelta[gammaBuf][nodeId];
			int distinctCount = mutSiteIndices.length;

			if (scratchGammaDistinctLocalSites[nodeId] == null || scratchGammaDistinctLocalSites[nodeId].length < distinctCount) {
				scratchGammaDistinctLocalSites[nodeId] = new int[distinctCount];
				scratchGammaEnteringStates[nodeId] = new byte[distinctCount];
			}
			int[] distinctLocalSites = scratchGammaDistinctLocalSites[nodeId];
			byte[] enteringStates = scratchGammaEnteringStates[nodeId];

			for (int d = 0; d < distinctCount; d++) {
				int site = mutSiteIndices[d];
				// reread which sites are diverged/active -- this depends on tree traversal
				// order and current mutation state, so don't cache it, reread it to be safe
				int local = Arrays.binarySearch(activeSites, site);
				distinctLocalSites[d] = local;
				byte enterState = currentState[site];
				enteringStates[d] = enterState;
				byte exitState = mutExitStates[d];

				if (local >= 0) {
					mutatingThisBranch[local] = true;
					if (!diverged[local]) {
						diverged[local] = true;
						divergedSites.add(local);
					}
					double[] dvec = mutSiteDelta[d];
					double[] running = siteTotal[local];
					double[] snapshot = siteLastTouchSnapshot[local];
					double[] groupAtEnter = groupTotal[enterState];
					double[] groupAtExitPreUpdate = groupTotal[exitState];
					double[] deltaAtExit = delta[exitState];
					for (int c = 0; c < numCat; c++) {
						running[c] += groupAtEnter[c] - snapshot[c];
						running[c] += dvec[c];
						snapshot[c] = groupAtExitPreUpdate[c] + deltaAtExit[c];
					}
				}
				currentState[site] = exitState;
			}

			// fold this branch's own contribution into the shared group total, now that every
			// site touched here has already caught up against the pre-branch value above
			for (int s = 0; s < 4; s++) {
				for (int c = 0; c < numCat; c++) {
					groupTotal[s][c] += delta[s][c];
				}
			}

			// trustworthy: no need to re-check tip consistency here
			for (Node child : node.getChildren()) {
				if (!traverseWithGamma(child, currentState, stateCounts, diverged, groupTotal, siteTotal, siteLastTouchSnapshot,
						divergedSites, mutatingThisBranch, mutationStore, logQ, exitRate, categRates, numCat, activeSites,
						false /* ancestorDirty */)) {
					return false;
				}
			}

			// backtrack: restore currentState so siblings see the correct entering state
			for (int d = 0; d < distinctCount; d++) {
				int site = mutSiteIndices[d];
				int local = distinctLocalSites[d];
				if (local >= 0) {
					mutatingThisBranch[local] = false;
				}
				currentState[site] = enteringStates[d];
			}

			return true;
		}

		double branchTime = node.getLength() * branchRateModel.getRateForBranch(node);
		int nMutationsOnBranch = mutationStore.getMutationCount(nodeId);

		if (nMutationsOnBranch == 0) {
			// need to recompute delta and cache it
			int writeBuf = 1 - gammaBuf;
			double[][] delta = cachedGammaGroupDelta[writeBuf][nodeId];
			// preemptively calculate all possible bases for caching use later
			for (int s = 0; s < 4; s++) {
				for (int c = 0; c < numCat; c++) {
					delta[s][c] = -exitRate[s] * branchTime * categRates[c];
				}
			}
			cachedGammaBranchMode[writeBuf][nodeId] = GAMMA_MODE_ZERO_MUT;
			currentGammaCacheIndex[nodeId] = writeBuf;

			for (int s = 0; s < 4; s++) {
				for (int c = 0; c < numCat; c++) {
					groupTotal[s][c] += delta[s][c];
				}
			}

				if (node.isLeaf() && !checkTipConsistency(node, currentState, activeSites)) {
					return false;
				}

				boolean zeroChildAncestorDirty = ancestorDirty || thisNodeTopologyChanged;
				for (Node child : node.getChildren()) {
					if (!traverseWithGamma(child, currentState, stateCounts, diverged, groupTotal, siteTotal, siteLastTouchSnapshot,
							divergedSites, mutatingThisBranch, mutationStore, logQ, exitRate, categRates, numCat, activeSites,
							zeroChildAncestorDirty)) {
						return false;
					}
				}
				return true;
			}

			// this branch has mutations but only for some sites
			// for the sites that don't have mutations, precalculate delta gain
			int writeBuf = 1 - gammaBuf;
			double[][] delta = cachedGammaGroupDelta[writeBuf][nodeId];
			for (int s = 0; s < 4; s++) {
				for (int c = 0; c < numCat; c++) {
					delta[s][c] = -exitRate[s] * branchTime * categRates[c];
				}
			}

			traverseGammaActiveCalls++;
			long tg0 = debug ? System.nanoTime() : 0;

			// sort mutations by time
			// access branch's mutations by site
			// scratch, reuse, grow as needed to avoid new allocation for every branch
			if (scratchGammaSiteOf[nodeId] == null || scratchGammaSiteOf[nodeId].length < nMutationsOnBranch) {
				scratchGammaSiteOf[nodeId] = new int[nMutationsOnBranch];
				scratchGammaTimeOf[nodeId] = new double[nMutationsOnBranch];
				scratchGammaToState[nodeId] = new byte[nMutationsOnBranch];
				scratchGammaOrder[nodeId] = new int[nMutationsOnBranch];
				scratchGammaDistinctSites[nodeId] = new int[nMutationsOnBranch];
				scratchGammaDistinctLocalSites[nodeId] = new int[nMutationsOnBranch];
				scratchGammaEnteringStates[nodeId] = new byte[nMutationsOnBranch];
				scratchGammaWasAlreadyDiverged[nodeId] = new boolean[nMutationsOnBranch];
			}
			int[] siteOf = scratchGammaSiteOf[nodeId];
			double[] timeOf = scratchGammaTimeOf[nodeId];
			byte[] toStateOf = scratchGammaToState[nodeId];
			for (int i = 0; i < nMutationsOnBranch; i++) {
				siteOf[i] = mutationStore.getSiteIndex(nodeId, i);
				timeOf[i] = mutationStore.getMutationTimes(nodeId, i);
				toStateOf[i] = mutationStore.getToState(nodeId, i);
			}

			if (debug) { long tg1 = System.nanoTime(); traverseGammaReadNanos += tg1 - tg0; tg0 = tg1; }

			// sort them by time
		    int[] order = scratchGammaOrder[nodeId];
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

			if (debug) { long tg1 = System.nanoTime(); traverseGammaSortNanos += tg1 - tg0; tg0 = tg1; }

			// track the branch's start state pre-mutations
			int[] distinctSites = scratchGammaDistinctSites[nodeId];
			int[] distinctLocalSites = scratchGammaDistinctLocalSites[nodeId];
			byte[] enteringStates = scratchGammaEnteringStates[nodeId];
			int distinctCount = 0;
			boolean[] wasAlreadyDiverged = scratchGammaWasAlreadyDiverged[nodeId];

		    for (int k = 0; k < nMutationsOnBranch; k++) {
		        if (k == 0 || siteOf[order[k]] != siteOf[order[k - 1]]) {
		            int site = siteOf[order[k]];
		            // local < 0 means branch has a mutation record for site that
		            // activeSite cached classification doesn't currently list as active
		            // don't touch siteTotal or mutatingThisBranch here
		            // so this will get silently dropped later since only active sites will be dealt with here
		            int local = Arrays.binarySearch(activeSites, site);
		            distinctSites[distinctCount] = site;
		            distinctLocalSites[distinctCount] = local;
		            enteringStates[distinctCount] = currentState[site];
		            if (local >= 0) {
		                wasAlreadyDiverged[distinctCount] = diverged[local];
		                mutatingThisBranch[local] = true;
		                if (!diverged[local]) {
		                    // first-ever divergence: siteTotal[local] and siteLastTouchSnapshot[local]
		                    // both start at their default 0.0 (freshly allocated); the uniform catch-up
		                    // applied in the mutation loop below (groupTotal[enteringState] - snapshot(=0))
		                    // then adds exactly groupTotal[enteringState], equivalent to the old direct
		                    // copy but without needing to touch every other diverged site on every branch
		                    diverged[local] = true;
		                    divergedSites.add(local);
		                }
		            }
		            distinctCount++;
		        }
		    }

			if (debug) { long tg1 = System.nanoTime(); traverseGammaDistinctSetupNanos += tg1 - tg0; tg0 = tg1; }

			// deal with mutations chronologically
			// use scratch vector mutSiteDelta[dIdx] for likelihoods instead of siteTotal directly
			double[][] mutSiteDelta = new double[distinctCount][numCat];
			byte[] mutExitStates = new byte[distinctCount];
			int k = 0;
			int dIdx = 0;
			while (k < nMutationsOnBranch) {
				int site = siteOf[order[k]];
				int local = distinctLocalSites[dIdx];
				byte state = currentState[site];
				double lastFraction = 0.0;
				int mutationsForThisSite = 0;
				double[] dvec = mutSiteDelta[dIdx];

				while (k < nMutationsOnBranch && siteOf[order[k]] == site) {
					int index = order[k];
					double fraction = timeOf[index];
					double fractionDelta = fraction - lastFraction;

					byte toState = toStateOf[index];

					if (fractionDelta < 0.0) {
						rejectedOutOfOrderOnBranch++;
						return false;
					}

				     double logQij = logQ[state*4 + toState];
				     if (logQij == Double.NEGATIVE_INFINITY) {
//				    	    System.err.println("visitBranch FAILED: nodeId=" + nodeId + " site=" + site
//				    	            + " fromState=" + state + " toState=" + toState + " q_ij=" + q_ij);
				             rejectedImpossibleSubstitution++;
				             return false; // negative infinity
				     }

				     for (int c = 0; c < numCat; c++) {
				    	 double delta_c = fractionDelta * branchTime * categRates[c];
				    	 dvec[c] += -exitRate[state] * delta_c + logQij;
				     }

				     state = toState;
				     lastFraction = fraction;
				     mutationsForThisSite++;
				     k++;
				}

				double finalFractionDelta = 1.0 - lastFraction;
				if (finalFractionDelta < 0.0) {
					rejectedBranchTimeOverflow++;
					return false;
				}

				for (int c = 0; c < numCat; c++) {
					double categoryBranchTime = branchTime * categRates[c];
					dvec[c] += -exitRate[state] * (finalFractionDelta * categoryBranchTime);
					if (mutationsForThisSite > 0) {
						dvec[c] += mutationsForThisSite * Math.log(categoryBranchTime); // add the jacobian, scaled by rate
					}
				}
				currentState[site] = state;
				mutExitStates[dIdx] = state;

				if (local >= 0) {
					// catch up to just before this branch (groupTotal here still holds the value as
					// of every branch strictly before this one -- this branch's own contribution to
					// groupTotal is applied once, unconditionally, after this whole loop finishes),
					// apply this branch's real, mutation-aware contribution, then re-snapshot against
					// the value groupTotal[newState] will hold right after its own post-loop update
					// (i.e. including this branch's own delta) so the NEXT touch (another mutation, or
					// the final readout) catches up starting from just after this branch, not before it
					byte enterState = enteringStates[dIdx];
					double[] running = siteTotal[local];
					double[] snapshot = siteLastTouchSnapshot[local];
					double[] groupAtEnter = groupTotal[enterState];
					double[] groupAtExitPreUpdate = groupTotal[state];
					double[] deltaAtExit = delta[state];
					for (int c = 0; c < numCat; c++) {
						running[c] += groupAtEnter[c] - snapshot[c];
						running[c] += dvec[c];
						snapshot[c] = groupAtExitPreUpdate[c] + deltaAtExit[c];
					}
				}
				dIdx++;
		}

		// add this branch's contribution to the shared group total unconditionally, now that every
		// site touched on this branch has already caught up against the pre-branch value above --
		// every currently-non-diverged site (any state) still needs credit for every branch in the
		// whole tree, and diverged sites get their own catch-up against this same value at their
		// next touch (another mutation, or the one-time final readout), so there is no more
		// per-branch, per-diverged-site loop
		for (int s = 0; s < 4; s++) {
			for (int c = 0; c < numCat; c++) {
				groupTotal[s][c] += delta[s][c];
			}
		}

		if (debug) { long tg1 = System.nanoTime(); traverseGammaMutationLoopNanos += tg1 - tg0; tg0 = tg1; }

		if (node.isLeaf() && !checkTipConsistency(node, currentState, activeSites)) {
			return false;
		}

		// cache the mutation effects
		cachedGammaMutSiteIndices[writeBuf][nodeId] = Arrays.copyOf(distinctSites, distinctCount);
		cachedGammaMutExitStates[writeBuf][nodeId] = mutExitStates;
		cachedGammaMutSiteDelta[writeBuf][nodeId] = mutSiteDelta;
		cachedGammaBranchMode[writeBuf][nodeId] = GAMMA_MODE_WITH_MUT;
		currentGammaCacheIndex[nodeId] = writeBuf;

		if (debug) { traverseGammaCacheBookkeepingNanos += System.nanoTime() - tg0; }

		boolean childAncestorDirty = ancestorDirty || thisNodeTopologyChanged;
		for (Node child : node.getChildren()) {
			if (!traverseWithGamma(child, currentState, stateCounts, diverged, groupTotal, siteTotal, siteLastTouchSnapshot,
					divergedSites, mutatingThisBranch, mutationStore, logQ, exitRate, categRates, numCat, activeSites,
					childAncestorDirty)) {
				return false;
			}
		}

		// backtrack: restore currentState/stateCounts so siblings see the correct entering state
	    for (int d = 0; d < distinctCount; d++) {
	        int site = distinctSites[d];
	        int local = distinctLocalSites[d];
	        if (local >= 0) {
	            mutatingThisBranch[local] = false;
	        }
	        currentState[site] = enteringStates[d];
	    }

		return true;
	}


	// holds info to reverse applyBranchStateTransition
	// touched sites, what state each site had when entering the branch
	private static final class BranchStateSnapshot {
		final int[] distinctSites;
		final byte[] enteringStates;
		final int count;
		BranchStateSnapshot(int[] distinctSites, byte[] enteringStates, int count) {
			this.distinctSites = distinctSites;
			this.enteringStates = enteringStates;
			this.count = count;
		}
	}

	// update states with cached states
	private BranchStateSnapshot applyCachedBranchStateTransition(int nodeId, byte[] currentState, int[] stateCounts) {
		int[] sites = cachedBranchExitSites[currentBranchCacheIndex[nodeId]][nodeId];
		int buf = currentBranchCacheIndex[nodeId];
		int count = cachedBranchExitCount[buf][nodeId];
		
		if (cachedBranchExitCount[buf][nodeId] == 0) {
			return null;
		}
		byte[] exitStates = cachedBranchExitStates[currentBranchCacheIndex[nodeId]][nodeId];
		byte[] enteringStates = new byte[cachedBranchExitCount[buf][nodeId]];
		// cachedBranchExitCount[buf][nodeId] = count
		for (int d = 0; d < cachedBranchExitCount[buf][nodeId]; d++) {
			int site = sites[d];
			byte entering = currentState[site];
			enteringStates[d] = entering;
			stateCounts[entering]--;
			stateCounts[exitStates[d]]++;
			currentState[site] = exitStates[d];
		}
		return new BranchStateSnapshot(sites, enteringStates, count);
	}

	// reverse applyBranchStateTransition
	private void undoBranchStateTransition(byte[] currentState, int[] stateCounts,
			BranchStateSnapshot snapshot) {
		if (snapshot == null) {
			return;
		}
		for (int d = 0; d < snapshot.count; d++) {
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
	private double computeLogPForMutations(double[] logQ, double[] exitRate, int[] activeSites, double[] logFreq,
			boolean ratesChangedThisCall) {
		MutationStore mutationStore = mutationStoreInput.get();
		final TreeInterface tree = treeInput.get();
		Node root = tree.getRoot();
		
		// reuse state values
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
			logPHolder[0] += logFreq[s];
		}

		for (Node child : root.getChildren()) {
			// seed ancestorDirty with ratesChangedThisCall
			// if subst model params change, every branch must recompute instead of using cached value under old model params
			if (!traverse(child, currentState, stateCounts, mutationStore, logQ, exitRate,
					logPHolder, activeSites, ratesChangedThisCall /* ancestorDirty */)) {
				return Double.NEGATIVE_INFINITY;
			}
		}

		// every branch that was reached above now has a freshly-written cache entry, so from
		// here on traverse() may trust cached entries wherever isDirty()/ancestorDirty say so
		branchCacheInitialized = true;

		return logPHolder[0];
	}
	
	// use instead of computeLogPForMutations when > 1 gamma rate cat
	private double computeLogPForMutationsWithGamma(double[] logQ, double[] exitRate, int[] activeSites, double[] logFreq,
			boolean ratesOrCategoriesChangedThisCall) {
		MutationStore mutationStore = mutationStoreInput.get();
		final TreeInterface tree = treeInput.get();
		Node root = tree.getRoot();

		// reuse state values
		byte[] currentState = scratchCurrentState;
		int[] stateCounts = scratchStateCounts;

		stateCounts[0] = 0;
		stateCounts[1] = 0;
		stateCounts[2] = 0;
		stateCounts[3] = 0;

		int numCat = cachedCategoryRates.length;
	    double[] categRates = cachedCategoryRates;
	    double[] categProportions = cachedCategoryProportions;

		if (cachedGammaGroupDelta == null) {
			// lazily allocated here (not initCore()) because numCat depends on
			// hasPropInvariantCategory, which is only guaranteed set by the time calculateLogP()
			// runs (see initAndValidate()'s comment) -- allocating in initCore() could under-size
			// these arrays if +I is added later than the first initCore() pass
			int nodeCount = tree.getNodeCount();
			cachedGammaGroupDelta = new double[2][nodeCount][4][numCat];
			cachedGammaBranchMode = new byte[2][nodeCount];
			cachedGammaMutSiteIndices = new int[2][nodeCount][];
			cachedGammaMutExitStates = new byte[2][nodeCount][];
			cachedGammaMutSiteDelta = new double[2][nodeCount][][];
			currentGammaCacheIndex = new int[nodeCount];
			storedGammaCacheIndex = new int[nodeCount];
			gammaBranchCacheInitialized = false;
		}

		int nActiveSites = activeSites.length;
		boolean[] diverged = new boolean[nActiveSites];
		double[][] groupTotal = new double[4][numCat]; // shared, DFS-order running total per state per category
		double[][] siteTotal = new double[nActiveSites][numCat]; // a diverged site's own accumulated total
		double[][] siteLastTouchSnapshot = new double[nActiveSites][numCat]; // groupTotal[state] as of that site's last touch

		LocalSiteSet divergedSites = new LocalSiteSet(nActiveSites);
		boolean[] mutatingThisBranch = new boolean[nActiveSites]; // clear after every branch has used it

		double freqLogPSum = 0.0;

		for (int site : activeSites) {
			byte s = mutationStore.getRootState(site);
			currentState[site] = s;
			stateCounts[s]++;
			freqLogPSum += logFreq[s];
		}

		for (Node child : root.getChildren()) {
			// seed ancestorDirty with ratesOrCategoriesChangedThisCall: if subst model, clock
			// rate, or site model (gamma shape/pInvar) params change, every branch's cached delta
			// is stale (categRates/exitRate feed every branch's delta table) and must recompute
			if (!traverseWithGamma(child, currentState, stateCounts, diverged, groupTotal, siteTotal, siteLastTouchSnapshot,
					divergedSites, mutatingThisBranch, mutationStore, logQ, exitRate, categRates, numCat, activeSites,
					ratesOrCategoriesChangedThisCall /* ancestorDirty */)) {
				return Double.NEGATIVE_INFINITY;
			}
		}

		// every branch that was reached above now has a freshly-written (or freshly-confirmed)
		// cache entry, so from here on traverseWithGamma() may trust cached entries wherever
		// isDirty()/ancestorDirty/mutationStore.somethingIsDirty() say so
		gammaBranchCacheInitialized = true;

		// one-time final catch-up per site against groupTotal, closing out everything since each
		// site's last touch (its own last mutation, or -- for the never-diverged case, which
		// shouldn't actually happen since every active site diverges -- since the start): a
		// never-diverged site has siteTotal/siteLastTouchSnapshot still at their default 0.0, so
		// this same formula reduces to plain groupTotal[rootState] for it, with no special-casing
		double activeLogP = freqLogPSum;
		for (int local = 0; local < nActiveSites; local++) {
			int site = activeSites[local];
			byte finalState = currentState[site];
			double[] running = siteTotal[local];
			double[] snapshot = siteLastTouchSnapshot[local];
			double[] groupFinal = groupTotal[finalState];

			double max = Double.NEGATIVE_INFINITY;
			double[] mixtureModelTerms = new double[numCat];

			for (int c = 0; c < numCat; c++) {
				double finalTotal = running[c] + (groupFinal[c] - snapshot[c]);
				mixtureModelTerms[c] = Math.log(categProportions[c]) + finalTotal;
				if (mixtureModelTerms[c] > max) {
					max = mixtureModelTerms[c];
				}
			}
			if (max == Double.NEGATIVE_INFINITY) {
				return Double.NEGATIVE_INFINITY;
			}

			double sumExp = 0.0;
			for (int c = 0; c < numCat; c++) {
				sumExp += Math.exp(mixtureModelTerms[c] - max);
			}
			activeLogP += max + Math.log(sumExp);
		}

		return activeLogP;
	}


	private double computeConstantLogP(double[] exitRate, int[] nConstantSites, double[] logFreq,
			boolean skipConsistencyCheck, boolean reuseClassification) {
		boolean unknowns = true;
		if (unknowns) {
			// do tree traversal to update which sites are known on each branch, uses caching to avoid recomputing things
			traverseUnknown(treeInput.get().getRoot());
		}
			     
		// no mutations so log likelihood = log(-\lambda) * tree length * nsites (with state s)
		// where lambda = exit rate of moving from current state to any other state
		MutationStore mutationStore = mutationStoreInput.get();
		
		final TreeInterface tree = treeInput.get();
		
		int numCat = cachedCategoryRates.length;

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
		int[] countAtState;
		int[] unknownCountAtState;
		byte[] currentState;
		List<Integer> unknownConstantSites;
		
//		int numCat = cachedCategoryRates.length;
//		double[] categoryRates = cachedCategoryRates;
//		int[][] countAtStateAndCategory = new int[4][numCat];
//		int[][] unknownCountAtStateAndCategory = new int[4][numCat];
		
		// reuse cached states
		if (reuseClassification && constantSiteRootStateCacheValid) {
			countAtState = cachedConstantSiteCountAtState;
			unknownCountAtState = cachedConstantSiteUnknownCountAtState;
			currentState = cachedConstantSiteRootState;
			unknownConstantSites = cachedConstantSiteUnknownList;
		}
		else {
			countAtState = new int[4];
			unknownCountAtState = new int[4];
			// allocate this every time
			// can't reuse the existing array because rejected proposal could persist
			// need this for store / restore
			currentState = new byte[dataInput.get().getSiteCount()];
			unknownConstantSites = new ArrayList<>();
			
			for (int site : nConstantSites) {
				byte rootState = mutationStore.getRootState(site);
				countAtState[rootState]++;
				currentState[site] = rootState;
				if (siteUnknownIndex[site] >= 0) {
					unknownConstantSites.add(site);
					unknownCountAtState[rootState]++;
				}
			}
			
			cachedConstantSiteCountAtState = countAtState;
			cachedConstantSiteUnknownCountAtState = unknownCountAtState;
			cachedConstantSiteRootState = currentState;
			cachedConstantSiteUnknownList = unknownConstantSites;
			constantSiteRootStateCacheValid = true;
		}

		// need to check if tips' observed states match root state
		// if skipConsistencyCheck = true, constant sites are known to be valid
		// non-mutation operators can't break tip consistency (this was set already)
		if (!skipConsistencyCheck) {
			Integer touched = (cacheMutationLikelihoodInput.get() && constantSiteConsistencyVerified)
					? mutationStore.getTouchedSite() : null;
			// make sure touched site has no mutations
			if (touched != null && mutationStore.getMutationCountAtSite(touched) == 0) {
				int[] onlyTouched = {touched};
			for (Node tip : tree.getExternalNodes()) {
				// only check tip consistency for the single touched site
				if (!checkTipConsistency(tip, currentState, onlyTouched)) {
					return Double.NEGATIVE_INFINITY;
				}
			}
			} else {
				for (Node tip : tree.getExternalNodes()) {
					// check consistency for all the constant sites
					if (!checkTipConsistency(tip, currentState, nConstantSites)) {
						return Double.NEGATIVE_INFINITY;
					}
				}
			}
			constantSiteConsistencyVerified = true;
		}
		// sites with no unknowns can just use the total branch length
		// sites with unknowns have to remove branch lengths that don't contribute to the likelihood
		double[] categRates = cachedCategoryRates;
		double[] categProportions = cachedCategoryProportions;

		for (int s = 0; s < 4; s++) {
			int nonUnknownCount = countAtState[s] - unknownCountAtState[s];

			double max = Double.NEGATIVE_INFINITY; // account for underflow; should happen rarely but just in case
			double[] mixtureModelTerms = new double[numCat];

			for (int c = 0; c < numCat; c++) {
				mixtureModelTerms[c] += Math.log(categProportions[c]) + (-exitRate[s] * totalBranchLength * categRates[c]); // TODO: can possibly simplify this at some point
				if (mixtureModelTerms[c] > max) {
					max = mixtureModelTerms[c];
				}
			}

			double sumExp = 0.0;
			for (int c = 0; c < numCat; c++) {
				sumExp += Math.exp(mixtureModelTerms[c] - max);
			}

			double mixtureModelTerm = max + Math.log(sumExp);

			logP += mixtureModelTerm * nonUnknownCount;
			logP += logFreq[s] * countAtState[s];
		}

		if (!unknownConstantSites.isEmpty()) {
			double[] effectiveLengths = effectiveBranchLengths(unknownConstantSites, totalBranchLength);
			for (int k = 0; k < unknownConstantSites.size(); k++) {
				if (effectiveLengths[k] == 0.0) {
					// if a site is only unknown, log likelihood should be 0
					// remove the base state frequency contribution
//					logP -= Math.log(freq[currentState[site]]);
					// or set logP = 0 to avoid unnecessary computation
					logP = 0.0;
				}
				
				int site = unknownConstantSites.get(k);
				byte state = currentState[site];

//				int numCat = cachedCategoryRates.length;
//				double[] categRates = cachedCategoryRates;
//				double[] categProportions = cachedCategoryProportions;

				double max = Double.NEGATIVE_INFINITY;
				double[] mixtureModelTerms = new double[numCat];

				for (int c = 0; c < numCat; c++) {
					mixtureModelTerms[c] = Math.log(categProportions[c]) + (-exitRate[state] * effectiveLengths[k] * categRates[c]);
					if (mixtureModelTerms[c] > max) {
						max = mixtureModelTerms[c];
					}
				}

				double sumExp = 0.0;
				for (int c = 0; c < numCat; c++) {
					sumExp += Math.exp(mixtureModelTerms[c] - max);
				}

				double mixtureModelTerm = max + Math.log(sumExp);

				logP += mixtureModelTerm;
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
	private double computeEMATLogPWithConstantSiteCache(double[] exitRate, double[] logQ, int touched) {
	    SubstitutionModel substModel = substModelInput.get();
	    MutationStore mutationStore = mutationStoreInput.get();
	    final TreeInterface tree = treeInput.get();
	    
		double totalBranchLength = 0.0;
		for (Node node : tree.getNodesAsArray()) {
			if (!node.isRoot()) {
				totalBranchLength += node.getLength()*branchRateModel.getRateForBranch(node);
			}
		}

		double[] logFreq = cachedLogFreq;

	    int nSites = dataInput.get().getSiteCount();
	    
	    int[] activeSites;
	    int touchedCount;
	    
	    if (siteClassificationValid) {
	    	activeSites = cachedActiveSites;
	    	touchedCount = mutationStore.getMutationCountAtSite(touched);
	    }
	    else {
	    	int[] mutationCountsPerSite = mutationStore.getMutationCountsPerSiteReadOnly();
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
			
	        int numCat = cachedCategoryRates.length;
	        double[] categRates = cachedCategoryRates;
	        double[] categProportions = cachedCategoryProportions;

	        double max = Double.NEGATIVE_INFINITY; // account for underflow; should happen rarely but just in case
	        double[] mixtureModelTerms = new double[numCat];

	        for (int c = 0; c < numCat; c++) {
	        	mixtureModelTerms[c] = Math.log(categProportions[c]) + (-exitRate[oldRoot] * branchLengthNoUnknowns * categRates[c]);
	        	if (mixtureModelTerms[c] > max) {
	        		max = mixtureModelTerms[c];
	        	}
	        }

	        double sumExp = 0.0;
	        for (int c = 0; c < numCat; c++) {
	        	sumExp += Math.exp(mixtureModelTerms[c] - max);
	        }

	        double mixtureModelTerm = max + Math.log(sumExp);

	        cachedConstantLogP -= (mixtureModelTerm + logFreq[oldRoot]);

	        cachedZeroMutationSites = withoutSite(cachedZeroMutationSites, touched);
	        cachedActiveSites = withSite(cachedActiveSites, touched);
	        activeSites = cachedActiveSites;
	        // constantSiteRootStateCacheValid belongs to computeConstantLogP so false here
	        constantSiteRootStateCacheValid = false;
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
	        
	        int numCat = cachedCategoryRates.length;
	        double[] categRates = cachedCategoryRates;
	        double[] categProportions = cachedCategoryProportions;

	        double max = Double.NEGATIVE_INFINITY;
	        double[] mixtureModelTerms = new double[numCat];

	        for (int c = 0; c < numCat; c++) {
	        	mixtureModelTerms[c] = Math.log(categProportions[c]) + (-exitRate[newRoot] * branchLengthNoUnknowns * categRates[c]);
	        	if (mixtureModelTerms[c] > max) {
	        		max = mixtureModelTerms[c];
	        	}
	        }

	        double sumExp = 0.0;
	        for (int c = 0; c < numCat; c++) {
	        	sumExp += Math.exp(mixtureModelTerms[c] - max);
	        }

	        double mixtureModelTerm = max + Math.log(sumExp);

	        cachedConstantLogP += mixtureModelTerm + logFreq[newRoot];

	        cachedZeroMutationSites = withSite(cachedZeroMutationSites, touched);
	        cachedActiveSites = withoutSite(cachedActiveSites, touched);
	        activeSites = cachedActiveSites;
	        // same reasoning as the other branch: this site just entered cachedZeroMutationSites,
	        // which computeConstantLogP's classification cache doesn't know about.
	        constantSiteRootStateCacheValid = false;
	    }
	    // else: touched site's class didn't change; cachedConstantLogP untouched; don't need to verify this

	    double total = cachedConstantLogP;
	    if (activeSites.length != 0) {
	        // reached only when !super.requiresRecalculation(), so Q/exitRate/branch-rate are
	        // guaranteed unchanged this call
	        int numCat = cachedCategoryRates.length;
	        double activeLogP = (numCat == 1) ? computeLogPForMutations(logQ, exitRate, activeSites, logFreq, false /* ratesChangedThisCall */)
	                : computeLogPForMutationsWithGamma(logQ, exitRate, activeSites, logFreq, false /* ratesOrCategoriesChangedThisCall */);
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
	
	// makes sure sites stay sorted
	private static int[] withSite(int[] sites, int site) {
		int[] copy = new int[sites.length + 1];
		int insertPos = 0;
		while (insertPos < sites.length && sites[insertPos] < site) {
			copy[insertPos] = sites[insertPos];
			insertPos++;
		}
		copy[insertPos] = site;
		System.arraycopy(sites, insertPos, copy, insertPos + 1, sites.length - insertPos);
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
	
	// 
	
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
		
		storedCachedLogQ = cachedLogQ;
		storedCachedExitRate = cachedExitRate;
		storedSubstModelCacheValid = substModelCacheValid;
		
		storedCachedLogFreq = cachedLogFreq;
		
		storedCachedCategoryRates = cachedCategoryRates;
		storedCachedCategoryProportions = cachedCategoryProportions;
		storedCategoryCacheValid = categoryCacheValid;
		
		storedCachedConstantSiteRootState = cachedConstantSiteRootState;
		storedCachedConstantSiteCountAtState = cachedConstantSiteCountAtState;
		storedCachedConstantSiteUnknownCountAtState = cachedConstantSiteUnknownCountAtState;
		storedCachedConstantSiteUnknownList = cachedConstantSiteUnknownList;
		storedConstantSiteRootStateCacheValid = constantSiteRootStateCacheValid;

		// currentBranchCacheIndex mutated in place (like BeerLikelihoodCore.store())
		System.arraycopy(currentBranchCacheIndex, 0, storedBranchCacheIndex, 0, currentBranchCacheIndex.length);

		if (currentGammaCacheIndex != null) {
			System.arraycopy(currentGammaCacheIndex, 0, storedGammaCacheIndex, 0, currentGammaCacheIndex.length);
		}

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
		
		cachedLogQ = storedCachedLogQ;
		cachedExitRate = storedCachedExitRate;
		substModelCacheValid = storedSubstModelCacheValid;
		
		cachedConstantSiteRootState = storedCachedConstantSiteRootState;
		cachedConstantSiteCountAtState = storedCachedConstantSiteCountAtState;
		cachedConstantSiteUnknownCountAtState = storedCachedConstantSiteUnknownCountAtState;
		cachedConstantSiteUnknownList = storedCachedConstantSiteUnknownList;
		constantSiteRootStateCacheValid = storedConstantSiteRootStateCacheValid;
		
		cachedLogFreq = storedCachedLogFreq;

		// pointer swap, not a copy: the buffer slot currentBranchCacheIndex pointed away from
		// during this (rejected) proposal was never overwritten (writes always go to the OTHER
		// slot, via 1 - index), so swapping back to it is a correct, free "undo"
		int[] tmpBranchCacheIndex = currentBranchCacheIndex;
		currentBranchCacheIndex = storedBranchCacheIndex;
		storedBranchCacheIndex = tmpBranchCacheIndex;

		// same free pointer-swap undo as currentBranchCacheIndex above
		if (currentGammaCacheIndex != null) {
			int[] tmpGammaCacheIndex = currentGammaCacheIndex;
			currentGammaCacheIndex = storedGammaCacheIndex;
			storedGammaCacheIndex = tmpGammaCacheIndex;
		}

		cachedCategoryRates = storedCachedCategoryRates;
		cachedCategoryProportions = storedCachedCategoryProportions;
		categoryCacheValid = storedCategoryCacheValid;

		constantCore.restore();

		super.restore();
	}
}
