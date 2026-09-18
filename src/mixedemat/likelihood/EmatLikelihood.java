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
			"mutation store instance managed by mcmc", Input.Validate.REQUIRED);

	public final Input<SubstitutionModel> substModelInput = new Input<>("substitutionModel",
			"substitution model used for likelihood calculations", Input.Validate.REQUIRED);

	public final Input<Boolean> constantSitesInput = new Input<>("constantSites",
			"if true, no mutations, and likelihood can be calculated from branch lengths only", false);

	public final Input<Boolean> cacheMutationLikelihoodInput = new Input<>("cacheMutationLikelihood",
			"if true, reuse per-site cached contributions ", false);

	private int[] taxonIndexByNodeNr; // map tip taxon indices to node number
	private int[][] observedStateByTaxon; // [taxonIndex][site] -> observed state, or -1/ambiguous

	protected ConstantLikelihoodCore constantCore; // core to compute the time spent as gaps or N

	// TODO: temporary debugging code
	private boolean debug = false;
	private long totalCalls = 0;
	// TEMPORARY diagnostic counters for investigating traverseWithGamma's cache hit
	// rate, remove before finalizing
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

	private double constantLogP;
	private double storedConstantLogP;

	// a non-mutation move can never break 0 mutation site tip consistency
	// don't need to check tip consistency for these cases (this saves time)
	private boolean constantSiteConsistencyVerified;
	private boolean storedConstantSiteConsistencyVerified;

	// a non-mutation move can never move sites between active and constant
	// don't need to make a new list of constant and active sites for these cases to
	// save time
	private int[] cachedZeroMutationSites;
	private int[] cachedActiveSites;
	private boolean siteClassificationValid;

	private int[] storedCachedZeroMutationSites;
	private int[] storedCachedActiveSites;
	private boolean storedSiteClassificationValid;

	private int[] unknownPatternIndex;
	private int nUnknownPatterns;
	private int[] siteUnknownIndex;

	private double[][] cachedLogQ;
	private double[] cachedExitRate;
	private double[] cachedLogFreq;
	private boolean substModelCacheValid; // initialize to false

	private double[][] storedCachedLogQ;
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
	private int[][] scratchOrder;
	private int[][] scratchDistinctSites;
	private byte[][] scratchEnteringStates;
	// can reuse mutatedCountByState because always size 4 and does not need to
	// survive recursion
	private int[] scratchMutatedCountByState;

	// per branch cache of the branch's log likelihood contribute
	// only use when no mutation or length changes and ancestral state has not
	// changed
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
	private int[][][] cachedBranchExitSites; // [buf][nodeId] -> distinct site indices touched
	private byte[][][] cachedBranchExitStates; // [buf][nodeId] -> exit state, parallel to the above
	private static final int[] EMPTY_SITES = new int[0];

	// per branch delta cache for traverseWithGamma()
	private static final byte GAMMA_MODE_NONE = 0; // no valid cache at this buffer slot
	private static final byte GAMMA_MODE_ZERO_MUT = 1; // Phase 1: branch had 0 mutations
	private static final byte GAMMA_MODE_WITH_MUT = 2; // Phase 2: branch had >0 mutations

	// cachedGammaGroupDelta[buf][nodeId][s][c] =
	// -exitRate[s]*branchTime*categRates[c] for that branch
	// valid when cachedGammaBranchMode[buf][nodeId] != GAMMA_MODE_NONE
	private double[][][][] cachedGammaGroupDelta; // [buf][nodeId] -> double[4][numCat]
	private byte[][] cachedGammaBranchMode; // [buf][nodeId]

	// for Phase 2 when cachedGammaBranchMode[buf][nodeId] == GAMMA_MODE_WITH_MUT
	// diverged is not cached - must be read each time
	private int[][][] cachedGammaMutSiteIndices; // [buf][nodeId] -> absolute site index
	private byte[][][] cachedGammaMutExitStates; // [buf][nodeId] -> this branch's exit state for that site
	private double[][][][] cachedGammaMutSiteDelta; // [buf][nodeId][distinctIdx] -> double[numCat], this branch's own
													// contribution to siteTotal (only meaningful if the site is
													// currently active)

	private int[] currentGammaCacheIndex;
	private int[] storedGammaCacheIndex;
	private boolean gammaBranchCacheInitialized = false;

	
	//NFM additions
	int contantPatternCount;

	// index of the pattern that is all A, all C, all G or all T with nothing unknown,
	// -1 until one is found since 0 is a valid index
	private int[] constantPatternIndexOfState;

	// total length * branch rate over the whole tree, accumulated by computeConstantLogP
	// and used by the corrections
	private double totalBranchLength;

	// the same object as constantCore when there is more than one rate category, null
	// otherwise. length * branch rate per node, which that core needs
	private GammaConstantLikelihoodCore gammaConstantCore;
	private double[] nodeBranchTimes;
	
	@Override
	public void initAndValidate() {
		super.initAndValidate();

		m_siteModel.setPropInvariantIsCategory(true); // set +I, will default to 0.0 if not provided in xml
		// super.initAndValidate() leaves branchRateModel unset when it finds a usable
		// Beagle instance and returns early, but EmatLikelihood always needs it
		// directly.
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
		likelihoodCore.initialize(nodeCount, dataInput.get().getPatternCount(), m_siteModel.getCategoryCount(), true,
				m_useAmbiguities.get());
		
		// count the number of patterns that are constant or constant +N;
		int nNonconstantPatterns = 0;

		for (int i = 0; i < patternCount; i++) {
			int codeOfPattern=-1;
			for (int taxon = 0; taxon < data.getTaxonCount(); taxon++) {
				int code = data.getPattern(taxon, i);
				if (code < data.getDataType().getStateCount()) {
					if (codeOfPattern == -1) {
						codeOfPattern = code;
					} else if (codeOfPattern != code) {
						nNonconstantPatterns++;
						// go on to next pattern
						break;
					}
				}
			}
			if (codeOfPattern == -1) {
				nNonconstantPatterns++;
			}
		}	
		
		contantPatternCount = patternCount-nNonconstantPatterns;
		constantPatternIndexOfState = new int[] { -1, -1, -1, -1 };
		byte[] stateOfPattern = new byte[patternCount-nNonconstantPatterns];
		int[] siteCountOfPattern = new int[patternCount-nNonconstantPatterns];
		boolean[][] leafIsUnknown = new boolean[data.getTaxonCount()][patternCount-nNonconstantPatterns];
		int j = 0;
		for (int i = 0; i < patternCount; i++) {
			int codeOfPattern=-1;
			boolean usePattern = true;
			for (int taxon = 0; taxon < data.getTaxonCount(); taxon++) {
				int code = data.getPattern(taxon, i);
				if (code < data.getDataType().getStateCount()) {
					if (codeOfPattern == -1) {
						codeOfPattern = code;
					} else if (codeOfPattern != code) {
						nNonconstantPatterns++;
						usePattern = false;
						// go on to next pattern
						break;
					}
				}
			}
			if (usePattern && codeOfPattern != -1) {
				stateOfPattern[j] = (byte) codeOfPattern;
				siteCountOfPattern[j] = data.getPatternWeight(i);

				boolean anyUnknown = false;
				for (int taxon = 0; taxon < data.getTaxonCount(); taxon++) {
					int code = data.getPattern(taxon, i);
					if (code >= data.getDataType().getStateCount()) {
						leafIsUnknown[taxon][j] = true;
						anyUnknown = true;
					}
				}

				// the pattern that is this state in every taxon, with nothing unknown;
				// non-constant patterns get folded into the one for their majority state
				if (!anyUnknown) {
					constantPatternIndexOfState[codeOfPattern] = j;
				}
				j++;
			}
		}

		for (int s = 0; s < 4; s++) {
			if (constantPatternIndexOfState[s] < 0) {
				throw new IllegalArgumentException("alignment " + data.getID()
						+ " has no fully known constant pattern for state " + s
						+ " (states are ordered A, C, G, T), so non-constant patterns cannot be"
						+ " folded into it");
			}
		}

		// a variable pattern is charged as if it were constant in its majority state, the
		// same state MutationStore seeds the root with, so its weight goes on that
		// state's pattern. variable sites carry at most one mutation, so the single
		// mutation correction is what puts them right again
		int[] observedStateCounts = new int[4];
		for (int i = 0; i < patternCount; i++) {
			int codeOfPattern = -1;
			boolean isConstant = true;
			observedStateCounts[0] = 0;
			observedStateCounts[1] = 0;
			observedStateCounts[2] = 0;
			observedStateCounts[3] = 0;

			for (int taxon = 0; taxon < data.getTaxonCount(); taxon++) {
				int code = data.getPattern(taxon, i);
				if (code < data.getDataType().getStateCount()) {
					observedStateCounts[code]++;
					if (codeOfPattern == -1) {
						codeOfPattern = code;
					} else if (codeOfPattern != code) {
						isConstant = false;
					}
				}
			}

			// constant patterns already have their own entry, all unknown ones contribute
			// nothing and have no state to be charged in
			if (isConstant) {
				continue;
			}

			// majority state, ties going to the lowest state, as in MutationStore
			byte majorityState = 0;
			int maxCount = -1;
			for (byte s = 0; s < 4; s++) {
				if (observedStateCounts[s] > maxCount) {
					maxCount = observedStateCounts[s];
					majorityState = s;
				}
			}

			siteCountOfPattern[constantPatternIndexOfState[majorityState]] += data.getPatternWeight(i);
		}

		// with a single rate the per edge state counts are enough, with more than one the
		// baseline has to be worked out per pattern and those counts are never used
		gammaConstantCore = m_siteModel.getCategoryCount() > 1 ? new GammaConstantLikelihoodCore() : null;
		constantCore = gammaConstantCore != null ? gammaConstantCore : new ConstantLikelihoodCore();
		constantCore.initialize(nodeCount, siteCountOfPattern, stateOfPattern);

		for (int i = 0; i < nodeCount; i++) {
			// initializes the boolean arrays for whether a pattern is N here.
			constantCore.initNodeUnknowns(i);
		}
		
		for (int taxon = 0; taxon < data.getTaxonCount(); taxon++) {
			constantCore.setLeafNodeUnknown(taxon, leafIsUnknown[taxon]);
		}

		
//		System.out.println(Arrays.toString(stateOfPattern));
//		System.out.println(Arrays.toString(siteCountOfPattern));
//		System.exit(0);
		
		//now, initilai
		
//		
//		
//		// separate sites into never ambiguous and ambiguous somewhere
//		// if never ambiguous, can calculate likelihood with regular tree length
//		// if ambiguous, need to track subtrees since unknown sites don't contribute to
//		// likelihood
//		unknownPatternIndex = new int[patternCount];
//		nUnknownPatterns = 0;
//
//		for (int i = 0; i < patternCount; i++) {
//			boolean unknownSomewhere = false;
//			int codeOfPattern=-1;
//			for (int taxon = 0; taxon < data.getTaxonCount(); taxon++) {
//				int code = data.getPattern(taxon, i);
//				if (code >= data.getDataType().getStateCount()) {
//					unknownSomewhere = true;
//					break;
//				}else {
//					if (stateOfPattern[i] == code)
//						System.err.println("Warning: pattern " + i + " has different states for taxon " + taxon + " and previous taxon");
//					stateOfPattern[i] = code;
//				}
//			}
//			unknownPatternIndex[i] = unknownSomewhere ? nUnknownPatterns++ : -1;
//		}
//		System.out.println(Arrays.toString(stateOfPattern));
//		System.exit(0);

//		siteUnknownIndex = new int[data.getSiteCount()];
//		for (int site = 0; site < data.getSiteCount(); site++) {
//			siteUnknownIndex[site] = unknownPatternIndex[data.getPatternIndex(site)];
//		}
//
//
//		// per-branch mutation-logP cache (see traverse()); starts uninitialized so the
//		// first
//		// computeLogPForMutations() call always does a full computation for every
//		// branch,
//		// populating every entry before branchCacheInitialized is set true
//		cachedBranchLogP = new double[2][nodeCount];
//		currentBranchCacheIndex = new int[nodeCount];
//		storedBranchCacheIndex = new int[nodeCount];
//		cachedBranchExitSites = new int[2][nodeCount][];
//		cachedBranchExitStates = new byte[2][nodeCount][];
//		branchCacheInitialized = false;
//
//		scratchCurrentState = new byte[data.getSiteCount()];
//		scratchStateCounts = new int[4];
//
//		scratchSiteOf = new int[nodeCount][];
//		scratchTimeOf = new double[nodeCount][];
//		scratchOrder = new int[nodeCount][];
//		scratchDistinctSites = new int[nodeCount][];
//		scratchEnteringStates = new byte[nodeCount][];
//		scratchMutatedCountByState = new int[4];
//
//		setStates(treeInput.get().getRoot(), patternCount);
		hasDirt = Tree.IS_FILTHY;
	}

	@Override
	protected void setStates(Node node, int patternCount) {
		// do nothing, as the states are initilaized above already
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
		m_siteModel.setPropInvariantIsCategory(true); // make sure pinvar 0 category is true; even if no pinvar, this
														// will still work

		// If alignment has 0 sites, return 0.0
		if (dataInput.get() == null || dataInput.get().getPatternCount() == 0
				|| dataInput.get().getPatternWeight(0) == 0) {
			return logP;
		}

		MutationStore mutationStore = mutationStoreInput.get();

		EigenDecomposition eigen = substModel.getEigenDecomposition(null);

		// calculate Q_ij = sum_k (V_ik & E_k * Vinv_kj)
		double[][] Q = new double[4][4];
		double[][] logQ = new double[4][4];
		double[] exitRate = new double[4];

		// per branch mutation cache doesn't know if subst model params changed (Q)
		// figure out Q here
		boolean substModelChangedThisCall = !substModelCacheValid
				|| ((CalculationNode) substModel).isDirtyCalculation();
		boolean branchRateChangedThisCall = (branchRateModel instanceof CalculationNode)
				&& ((CalculationNode) branchRateModel).isDirtyCalculation();
		boolean ratesChangedThisCall = substModelChangedThisCall || branchRateChangedThisCall;

		if (substModelChangedThisCall) {
			// eigenvalues and eigenvectors take base frequencies into account already
			double[] E = eigen.getEigenValues(); // real parts of eigenvalues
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

			for (int i = 0; i < 4; i++) {
				for (int j = 0; j < 4; j++) {
					logQ[i][j] = Math.log(Q[i][j]);
				}
			}

			// exit rate for state s = total rate of leaving s = -Q[s][s]
			for (int s = 0; s < 4; s++) {
				exitRate[s] = -Q[s][s];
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
		} else {
			logQ = cachedLogQ;
			exitRate = cachedExitRate;
		}

		boolean siteModelChangedThisCall = !categoryCacheValid || m_siteModel.isDirtyCalculation();
		if (siteModelChangedThisCall) {
			cachedCategoryRates = m_siteModel.getCategoryRates(null);
			cachedCategoryProportions = m_siteModel.getCategoryProportions(null);
			categoryCacheValid = true;
		}

//		if (cacheMutationLikelihoodInput.get() && !super.requiresRecalculation() && mutationStore.somethingIsDirty()) {
//			Integer touched = mutationStore.getTouchedSite();
//			if (touched != null) {
//				logP = computeEMATLogPWithConstantSiteCache(exitRate, logQ, touched);
//				return logP;
//			}
//		}

		logP = 0.0;
		
		// one rate category or several picks the whole set of paths below
		boolean gamma = cachedCategoryRates.length > 1;

		double clogP = gamma ? computeConstantLogPGamma(exitRate, cachedLogFreq)
				: computeConstantLogPSingleCat(exitRate, cachedLogFreq);
		double slogP = gamma ? computeSingleMutationLogPGamma(logQ, exitRate, cachedLogFreq)
				: computeSingleMutationLogPSingleCat(logQ, exitRate, cachedLogFreq);
		double mlogP = gamma ? computeMultipleMutationLogPGamma(logQ, exitRate, cachedLogFreq)
				: computeMultipleMutationLogPSingleCat(logQ, exitRate, cachedLogFreq);
		
		logP = clogP + slogP + mlogP;
//		System.err.println("logP = " + logP + " = " + clogP + " + " + slogP + " + " + mlogP + " " + mutationStoreInput.get().getTouchedSite() + " " + mutationStoreInput.get().siteIndices.length);

//		// otherwise, calculate EMAT likelihood across all sites
//		logP = computeEMATLogP(logQ, exitRate, ratesChangedThisCall, siteModelChangedThisCall);
		return logP;
	}

	private double computeEMATLogP(double[][] logQ, double[] exitRate, boolean ratesChangedThisCall,
			boolean categoriesChangedThisCall) {

		totalCalls++;
		if (debug && totalCalls % 1000 == 0) {
			System.err.println("EmatLikelihood calls=" + totalCalls + " branchTimeOverflow="
					+ rejectedBranchTimeOverflow + " outOfOrder=" + rejectedOutOfOrderOnBranch + " impossibleSubst="
					+ rejectedImpossibleSubstitution + " tipMismatch=" + rejectedTipMismatch);
			System.err.println("  diagHit=" + diagHit + " diagMissNotInit=" + diagMissNotInit
					+ " diagMissAncestorDirty=" + diagMissAncestorDirty + " diagMissThisNodeDirty="
					+ diagMissThisNodeDirty + " diagMissMutationDirty=" + diagMissMutationDirty
					+ " diagMissNeverCached=" + diagMissNeverCached);
		}
		
//		double mlogP = computeMultipleSiteLogPCorrection();
		

//		int nSites = dataInput.get().getSiteCount();

//		// figure out which sites have 0 mutations
//		// because this can change as sites move between classes
//		// only mutation operators can move a site zero <-> active, so check if
//		// reclassification is necessary
//		boolean reuseClassification = cacheMutationLikelihoodInput.get() && siteClassificationValid
//				&& !mutationStore.somethingIsDirty();
//		int[] zeroMutationSites;
//		int[] activeSites;
//
//		if (reuseClassification) {
//			zeroMutationSites = cachedZeroMutationSites;
//			activeSites = cachedActiveSites;
//		} else {
//			// read-only: this loop only ever reads mutationCountsPerSite, so the
//			// defensive-copy
//			// variant would be pure overhead here -- and fetching it only in this branch
//			// (not
//			// unconditionally above) also skips the call entirely on the common reuse path
//			int[] mutationCountsPerSite = mutationStore.getMutationCountsPerSiteReadOnly();
//			int zeroCount = 0;
//			int activeCount = 0;
//
//			for (int site = 0; site < nSites; site++) {
//				if (mutationCountsPerSite[site] == 0) {
//					zeroCount++;
//				} else {
//					activeCount++;
//				}
//			}
//
//			zeroMutationSites = new int[zeroCount];
//			activeSites = new int[activeCount];
//
//			int z_i = 0; // next free slot in zeroMutationSites
//			int a_i = 0; // next free slot in activeSites
//
//			for (int site = 0; site < nSites; site++) {
//				if (mutationCountsPerSite[site] == 0) {
//					zeroMutationSites[z_i++] = site;
//				} else {
//					activeSites[a_i++] = site;
//				}
//			}
//
//			cachedZeroMutationSites = zeroMutationSites;
//			cachedActiveSites = activeSites;
//			siteClassificationValid = true;
//		}
//
//		// fast likelihood for constant sites (constant = currently have 0 mutations).
//		// only mutation operators can break tip consistency, so
//		// constantSiteConsistencyVerified can skip that check
//		boolean skipConsistencyCheck = cacheMutationLikelihoodInput.get() && constantSiteConsistencyVerified
//				&& !mutationStore.somethingIsDirty();
//		double logP = computeConstantLogP(exitRate, zeroMutationSites, cachedLogFreq, skipConsistencyCheck,
//				reuseClassification);
//
//		// slow likelihood for sites with active mutations
//		if (activeSites.length != 0) {
//			int numCat = cachedCategoryRates.length;
//			double activeLogP = (numCat == 1)
//					? computeLogPForMutations(logQ, exitRate, activeSites, cachedLogFreq, ratesChangedThisCall)
//					: computeLogPForMutationsWithGamma(logQ, exitRate, activeSites, cachedLogFreq,
//							ratesChangedThisCall || categoriesChangedThisCall);
//			if (activeLogP == Double.NEGATIVE_INFINITY) {
//				return Double.NEGATIVE_INFINITY;
//			}
//			logP += activeLogP;
//		}
		return logP;
	}

//	private boolean traverse(Node node, byte[] currentState, int[] stateCounts, MutationStore mutationStore,
//			double[][] logQ, double[] exitRate, double[] logPHolder, int[] activeSites, boolean ancestorDirty) {
//		int nodeId = node.getNr();
//
//		boolean thisNodeDirty = !node.isRoot() && node.isDirty() != Tree.IS_CLEAN;
//
//		// only topology change can change the starting state on a branch (IS_FILTHY)
//		// height change only (IS_DIRTY) only changes length
//		boolean thisNodeTopologyChanged = !node.isRoot() && node.isDirty() >= Tree.IS_FILTHY;
//
//		// check if mutation store is dirty along with node
//		// ancestorDirty deals with rates, so check that too
//		boolean trustworthy = branchCacheInitialized && !ancestorDirty && !thisNodeDirty
//				&& !mutationStore.somethingIsDirty();
//
//		// if only height is changed, likelihood needs to be recalculated but tip
//		// consistency can't be broken, so don't check that again
//		boolean discreteOutcomeUnchanged = branchCacheInitialized && !ancestorDirty && thisNodeDirty
//				&& !thisNodeTopologyChanged && !mutationStore.somethingIsDirty();
//
//		if (trustworthy) {
//			// branch's length and ancestor's identity unchanged
//			// so can use cached value
//			logPHolder[0] += cachedBranchLogP[currentBranchCacheIndex[nodeId]][nodeId];
//
//			// find exit state to finish calculation, replaying the cached snapshot directly
//			// --
//			// no re-sort, no MutationStore re-reads (see applyCachedBranchStateTransition)
//			BranchStateSnapshot snapshot = applyCachedBranchStateTransition(nodeId, currentState, stateCounts);
//
//			for (Node child : node.getChildren()) {
//				if (!traverse(child, currentState, stateCounts, mutationStore, logQ, exitRate, logPHolder, activeSites,
//						false /* ancestorDirty */)) {
//					return false;
//				}
//			}
//
//			undoBranchStateTransition(currentState, stateCounts, snapshot);
//			return true;
//		}
//
//		double branchLogPBefore = logPHolder[0];
//
//		double branchRate = branchRateModel.getRateForBranch(node);
//		double branchTime = node.getLength() * branchRate;
//
//		int nMutationsOnBranch = mutationStore.getMutationCount(nodeId);
//
//		// Jacobian correction because mutation times are stored as fractions of branch
//		// length [0,1] rather than absolute time
//		// m = relative mutation time, t = absolute mutation time, l = branch length
//		// t = m * l
//		// dt_i / dm_i = l
//		// full Jacobian accounts for all mutations = l^n
//
//		if (nMutationsOnBranch > 0) {
//			logPHolder[0] += nMutationsOnBranch * Math.log(branchTime);
//		}
//
//		if (nMutationsOnBranch == 0) {
//			// don't need to waste time allocating anything
//			for (int s = 0; s < 4; s++) {
//				logPHolder[0] += -exitRate[s] * branchTime * stateCounts[s];
//			}
//			if (node.isLeaf() && !discreteOutcomeUnchanged && !checkTipConsistency(node, currentState, activeSites)) {
//				return false;
//			}
//
//			// save branch contribution for future caching (no mutations -> nothing to
//			// backtrack)
//			double zeroBranchLogP = logPHolder[0] - branchLogPBefore;
//			currentBranchCacheIndex[nodeId] = 1 - currentBranchCacheIndex[nodeId];
//			cachedBranchLogP[currentBranchCacheIndex[nodeId]][nodeId] = zeroBranchLogP;
//			cachedBranchExitSites[currentBranchCacheIndex[nodeId]][nodeId] = EMPTY_SITES;
//
//			boolean zeroChildAncestorDirty = ancestorDirty || thisNodeTopologyChanged;
//			for (Node child : node.getChildren()) {
//				if (!traverse(child, currentState, stateCounts, mutationStore, logQ, exitRate, logPHolder, activeSites,
//						zeroChildAncestorDirty)) {
//					return false;
//				}
//			}
//			return true;
//		}
//
//		// access branch's mutation by site
//		// scratch, reuse ,grow as needed to avoid new allocation for every branch
//		if (scratchSiteOf[nodeId] == null || scratchSiteOf[nodeId].length < nMutationsOnBranch) {
//			scratchSiteOf[nodeId] = new int[nMutationsOnBranch];
//			scratchTimeOf[nodeId] = new double[nMutationsOnBranch];
//			scratchOrder[nodeId] = new int[nMutationsOnBranch];
//			scratchDistinctSites[nodeId] = new int[nMutationsOnBranch];
//			scratchEnteringStates[nodeId] = new byte[nMutationsOnBranch];
//		}
//		int[] siteOf = scratchSiteOf[nodeId];
//		double[] timeOf = scratchTimeOf[nodeId];
//		for (int i = 0; i < nMutationsOnBranch; i++) {
//			siteOf[i] = mutationStore.getSiteIndex(nodeId, i);
//			timeOf[i] = mutationStore.getMutationTimes(nodeId, i);
//		}
//
//		// sort them by time
//		int[] order = scratchOrder[nodeId];
//		for (int i = 0; i < nMutationsOnBranch; i++)
//			order[i] = i;
//		for (int i = 1; i < nMutationsOnBranch; i++) {
//			int key = order[i];
//			int keySite = siteOf[key];
//			double keyTime = timeOf[key];
//			int j = i - 1;
//			while (j >= 0
//					&& (siteOf[order[j]] > keySite || (siteOf[order[j]] == keySite && timeOf[order[j]] > keyTime))) {
//				order[j + 1] = order[j];
//				j--;
//			}
//			order[j + 1] = key;
//		}
//
//		// track the branch's start state pre-mutations
//		int[] distinctSites = scratchDistinctSites[nodeId];
//		byte[] enteringStates = scratchEnteringStates[nodeId];
//		int distinctCount = 0;
//		for (int k = 0; k < nMutationsOnBranch; k++) {
//			if (k == 0 || siteOf[order[k]] != siteOf[order[k - 1]]) {
//				int site = siteOf[order[k]];
//				distinctSites[distinctCount] = site;
//				enteringStates[distinctCount] = currentState[site];
//				distinctCount++;
//			}
//		}
//
//		int[] mutatedCountByState = scratchMutatedCountByState;
//		mutatedCountByState[0] = 0;
//		mutatedCountByState[1] = 0;
//		mutatedCountByState[2] = 0;
//		mutatedCountByState[3] = 0;
//		for (int d = 0; d < distinctCount; d++) {
//			mutatedCountByState[enteringStates[d]]++;
//		}
//
//		for (int s = 0; s < 4; s++) {
//			logPHolder[0] += -exitRate[s] * branchTime * (stateCounts[s] - mutatedCountByState[s]);
//		}
//
//		// next deal with the mutations chronologically
//		int k = 0;
//		while (k < nMutationsOnBranch) {
//			int site = siteOf[order[k]];
//			byte state = currentState[site];
//			double lastTime = 0.0;
//
//			while (k < nMutationsOnBranch && siteOf[order[k]] == site) {
//				int index = order[k];
//				double mutationTime = timeOf[index] * branchTime;
//				byte toState = mutationStore.getToState(nodeId, index);
//
//				double delta = mutationTime - lastTime;
//				if (delta < 0.0) {
//					rejectedOutOfOrderOnBranch++;
//					return false;
//				}
//
//				double logQij = logQ[state][toState];
//				if (logQij == Double.NEGATIVE_INFINITY) {
////			    	    System.err.println("visitBranch FAILED: nodeId=" + nodeId + " site=" + site
////			    	            + " fromState=" + state + " toState=" + toState + " q_ij=" + q_ij);
//					rejectedImpossibleSubstitution++;
//					return false; // negative infinity
//				}
//
//				logPHolder[0] += -exitRate[state] * delta + logQij;
//				stateCounts[state]--;
//				stateCounts[toState]++;
//
//				state = toState;
//				lastTime = mutationTime;
//				k++;
//			}
//
//			double finalDelta = branchTime - lastTime;
//			if (finalDelta < 0.0) {
//				rejectedBranchTimeOverflow++;
//				return false;
//			}
//			logPHolder[0] += -exitRate[state] * finalDelta;
//			currentState[site] = state;
//		}
//
//		if (node.isLeaf() && !discreteOutcomeUnchanged && !checkTipConsistency(node, currentState, activeSites)) {
//			return false;
//		}
//
//		// save branch contribution for future caching
//		double branchLogP = logPHolder[0] - branchLogPBefore;
//		currentBranchCacheIndex[nodeId] = 1 - currentBranchCacheIndex[nodeId];
//		cachedBranchLogP[currentBranchCacheIndex[nodeId]][nodeId] = branchLogP;
//
//		byte[] exitStates = new byte[distinctCount];
//		for (int d = 0; d < distinctCount; d++) {
//			exitStates[d] = currentState[distinctSites[d]];
//		}
//		cachedBranchExitSites[currentBranchCacheIndex[nodeId]][nodeId] = Arrays.copyOf(distinctSites, distinctCount);
//		cachedBranchExitStates[currentBranchCacheIndex[nodeId]][nodeId] = exitStates;
//
//		boolean childAncestorDirty = ancestorDirty || thisNodeTopologyChanged;
//		for (Node child : node.getChildren()) {
//			if (!traverse(child, currentState, stateCounts, mutationStore, logQ, exitRate, logPHolder, activeSites,
//					childAncestorDirty)) {
//				return false;
//			}
//		}
//
//		// backtrack: restore currentState/stateCounts so siblings see the correct
//		// entering state
//		for (int d = 0; d < distinctCount; d++) {
//			int site = distinctSites[d];
//			byte original = enteringStates[d];
//			stateCounts[currentState[site]]--;
//			currentState[site] = original;
//			stateCounts[original]++;
//		}
//
//		return true;
//	}
//
//	// diverged sites for gamma calculations
//	private static final class LocalSiteSet {
//		final int[] sites;
//		int count = 0;
//
//		LocalSiteSet(int capacity) {
//			sites = new int[capacity];
//		}
//
//		void add(int local) {
//			sites[count++] = local;
//		}
//	}
//
//	private boolean traverseWithGamma(Node node, byte[] currentState, int[] stateCounts, boolean[] diverged,
//			double[][] groupTotal, double[][] siteTotal, LocalSiteSet divergedSites, boolean[] mutatingThisBranch,
//			MutationStore mutationStore, double[][] logQ, double[] exitRate, double[] categRates, int numCat,
//			int[] activeSites, boolean ancestorDirty) {
//
//		int nodeId = node.getNr();
//
//		boolean thisNodeDirty = !node.isRoot() && node.isDirty() != Tree.IS_CLEAN;
//
//		// check if topology changed
//		boolean thisNodeTopologyChanged = !node.isRoot() && node.isDirty() >= Tree.IS_FILTHY;
//
//		// groupTotal and siteTotal are tree-wide
//		// for caching, can skip recomputing this branch but not walking through the
//		// tree
//		int gammaBuf = currentGammaCacheIndex[nodeId];
//		byte gammaMode = cachedGammaBranchMode[gammaBuf][nodeId];
//		boolean trustworthy = gammaBranchCacheInitialized && !ancestorDirty && !thisNodeDirty
//				&& !mutationStore.somethingIsDirty() && gammaMode != GAMMA_MODE_NONE;
//
//		if (debug) {
//			if (!gammaBranchCacheInitialized)
//				diagMissNotInit++;
//			else if (ancestorDirty)
//				diagMissAncestorDirty++;
//			else if (thisNodeDirty)
//				diagMissThisNodeDirty++;
//			else if (mutationStore.somethingIsDirty())
//				diagMissMutationDirty++;
//			else if (gammaMode == GAMMA_MODE_NONE)
//				diagMissNeverCached++;
//			else
//				diagHit++;
//		}
//
//		if (trustworthy) {
//			double[][] delta = cachedGammaGroupDelta[gammaBuf][nodeId];
//
//			if (gammaMode == GAMMA_MODE_ZERO_MUT) {
//				// no divergence happens for branch with 0 mutations
//				// so group delta can be applied to the live pool immediately
//				for (int s = 0; s < 4; s++) {
//					if (stateCounts[s] == 0)
//						continue;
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
//							divergedSites, mutatingThisBranch, mutationStore, logQ, exitRate, categRates, numCat,
//							activeSites, false /* ancestorDirty */)) {
//						return false;
//					}
//				}
//				return true;
//			}
//
//			// GAMMA_MODE_WITH_MUT
//			// reconstruct mutations from cache
//			// first stateCounts bookkeeping, then group delta, then each site's cached
//			// contribution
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
//				if (stateCounts[s] == 0)
//					continue;
//				for (int c = 0; c < numCat; c++) {
//					groupTotal[s][c] += delta[s][c];
//				}
//			}
//
//			for (int d = 0; d < distinctCount; d++) {
//				int local = localIndices[d];
//				if (local < 0)
//					continue;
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
//				if (!traverseWithGamma(child, currentState, stateCounts, diverged, groupTotal, siteTotal, divergedSites,
//						mutatingThisBranch, mutationStore, logQ, exitRate, categRates, numCat, activeSites,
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
//				if (stateCounts[s] == 0)
//					continue;
//				for (int c = 0; c < numCat; c++) {
//					groupTotal[s][c] += delta[s][c];
//				}
//			}
//
//			for (int i = 0; i < divergedSites.count; i++) {
//				int local = divergedSites.sites[i];
//				byte s = currentState[activeSites[local]];
//				for (int c = 0; c < numCat; c++) {
//					siteTotal[local][c] += delta[s][c];
//				}
//			}
//
//			if (node.isLeaf() && !checkTipConsistency(node, currentState, activeSites)) {
//				return false;
//			}
//
//			boolean zeroChildAncestorDirty = ancestorDirty || thisNodeTopologyChanged;
//			for (Node child : node.getChildren()) {
//				if (!traverseWithGamma(child, currentState, stateCounts, diverged, groupTotal, siteTotal, divergedSites,
//						mutatingThisBranch, mutationStore, logQ, exitRate, categRates, numCat, activeSites,
//						zeroChildAncestorDirty)) {
//					return false;
//				}
//			}
//			return true;
//		}
//
//		// this branch has mutations but only for some sites
//		// for the sites that don't have mutations, precalculate delta gain
//		int writeBuf = 1 - gammaBuf;
//		double[][] delta = cachedGammaGroupDelta[writeBuf][nodeId];
//		for (int s = 0; s < 4; s++) {
//			for (int c = 0; c < numCat; c++) {
//				delta[s][c] = -exitRate[s] * branchTime * categRates[c];
//			}
//		}
//
//		// sort mutations by time
//		// access branch's mutations by site
//		int[] siteOf = new int[nMutationsOnBranch];
//		double[] timeOf = new double[nMutationsOnBranch];
//		for (int i = 0; i < nMutationsOnBranch; i++) {
//			siteOf[i] = mutationStore.getSiteIndex(nodeId, i);
//			timeOf[i] = mutationStore.getMutationTimes(nodeId, i);
//		}
//
//		// sort them by time
//		int[] order = new int[nMutationsOnBranch];
//		for (int i = 0; i < nMutationsOnBranch; i++)
//			order[i] = i;
//		for (int i = 1; i < nMutationsOnBranch; i++) {
//			int key = order[i];
//			int keySite = siteOf[key];
//			double keyTime = timeOf[key];
//			int j = i - 1;
//			while (j >= 0
//					&& (siteOf[order[j]] > keySite || (siteOf[order[j]] == keySite && timeOf[order[j]] > keyTime))) {
//				order[j + 1] = order[j];
//				j--;
//			}
//			order[j + 1] = key;
//		}
//
//		// track the branch's start state pre-mutations
//		int[] distinctSites = new int[nMutationsOnBranch];
//		int[] distinctLocalSites = new int[nMutationsOnBranch];
//		byte[] enteringStates = new byte[nMutationsOnBranch];
//		int distinctCount = 0;
//		boolean[] wasAlreadyDiverged = new boolean[nMutationsOnBranch];
//
//		for (int k = 0; k < nMutationsOnBranch; k++) {
//			if (k == 0 || siteOf[order[k]] != siteOf[order[k - 1]]) {
//				int site = siteOf[order[k]];
//				// local < 0 means branch has a mutation record for site that
//				// activeSite cached classification doesn't currently list as active
//				// don't touch siteTotal or mutatingThisBranch here
//				// so this will get silently dropped later since only active sites will be dealt
//				// with here
//				int local = Arrays.binarySearch(activeSites, site);
//				distinctSites[distinctCount] = site;
//				distinctLocalSites[distinctCount] = local;
//				enteringStates[distinctCount] = currentState[site];
//				if (local >= 0) {
//					wasAlreadyDiverged[distinctCount] = diverged[local];
//					mutatingThisBranch[local] = true;
//					if (!diverged[local]) {
//						// first-ever divergence: check this site's individual total out of the group
//						byte s = enteringStates[distinctCount];
//						System.arraycopy(groupTotal[s], 0, siteTotal[local], 0, numCat); // start from groupTotal
//						// groupTotal now becomes an artefact because the site must have a mutation to
//						// enter this path
//						// so any values left in groupTotal are discarded
//						diverged[local] = true;
//						divergedSites.add(local);
//						stateCounts[s]--; // remove from state counts - state counts only 0 mutation sites
//					}
//				}
//				distinctCount++;
//			}
//		}
//
//		// add sites with 0 mutations, not diverged here
//		for (int s = 0; s < 4; s++) {
//			if (stateCounts[s] == 0) {
//				continue;
//			}
//			for (int c = 0; c < numCat; c++) {
//				groupTotal[s][c] += delta[s][c];
//			}
//		}
//
//		// already diverged sites not mutating on this branch need to get updated here
//		for (int i = 0; i < divergedSites.count; i++) {
//			int local = divergedSites.sites[i];
//			if (mutatingThisBranch[local]) {
//				continue; // walk below will deal with it
//			}
//			byte s = currentState[activeSites[local]];
//			for (int c = 0; c < numCat; c++) {
//				siteTotal[local][c] += delta[s][c];
//			}
//		}
//
//		// deal with mutations chronologically
//		// use scratch vector mutSiteDelta[dIdx] for likelihoods instead of siteTotal
//		// directly
//		double[][] mutSiteDelta = new double[distinctCount][numCat];
//		byte[] mutExitStates = new byte[distinctCount];
//		int k = 0;
//		int dIdx = 0;
//		while (k < nMutationsOnBranch) {
//			int site = siteOf[order[k]];
//			int local = distinctLocalSites[dIdx];
//			byte state = currentState[site];
//			double lastFraction = 0.0;
//			int mutationsForThisSite = 0;
//			double[] dvec = mutSiteDelta[dIdx];
//
//			while (k < nMutationsOnBranch && siteOf[order[k]] == site) {
//				int index = order[k];
//				double fraction = timeOf[index];
//				double fractionDelta = fraction - lastFraction;
//
//				byte toState = mutationStore.getToState(nodeId, index);
//
//				if (fractionDelta < 0.0) {
//					rejectedOutOfOrderOnBranch++;
//					return false;
//				}
//
//				double logQij = logQ[state][toState];
//				if (logQij == Double.NEGATIVE_INFINITY) {
////				    	    System.err.println("visitBranch FAILED: nodeId=" + nodeId + " site=" + site
////				    	            + " fromState=" + state + " toState=" + toState + " q_ij=" + q_ij);
//					rejectedImpossibleSubstitution++;
//					return false; // negative infinity
//				}
//
//				for (int c = 0; c < numCat; c++) {
//					double delta_c = fractionDelta * branchTime * categRates[c];
//					dvec[c] += -exitRate[state] * delta_c + logQij;
//				}
//
//				state = toState;
//				lastFraction = fraction;
//				mutationsForThisSite++;
//				k++;
//			}
//
//			double finalFractionDelta = 1.0 - lastFraction;
//			if (finalFractionDelta < 0.0) {
//				rejectedBranchTimeOverflow++;
//				return false;
//			}
//
//			for (int c = 0; c < numCat; c++) {
//				double categoryBranchTime = branchTime * categRates[c];
//				dvec[c] += -exitRate[state] * (finalFractionDelta * categoryBranchTime);
//				if (mutationsForThisSite > 0) {
//					dvec[c] += mutationsForThisSite * Math.log(categoryBranchTime); // add the jacobian, scaled by rate
//				}
//			}
//			currentState[site] = state;
//			mutExitStates[dIdx] = state;
//
//			if (local >= 0) {
//				for (int c = 0; c < numCat; c++) {
//					siteTotal[local][c] += dvec[c];
//				}
//			}
//			dIdx++;
//		}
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
//		boolean childAncestorDirty = ancestorDirty || thisNodeTopologyChanged;
//		for (Node child : node.getChildren()) {
//			if (!traverseWithGamma(child, currentState, stateCounts, diverged, groupTotal, siteTotal, divergedSites,
//					mutatingThisBranch, mutationStore, logQ, exitRate, categRates, numCat, activeSites,
//					childAncestorDirty)) {
//				return false;
//			}
//		}
//
//		// backtrack: restore currentState/stateCounts so siblings see the correct
//		// entering state
//		for (int d = 0; d < distinctCount; d++) {
//			int site = distinctSites[d];
//			int local = distinctLocalSites[d];
//			if (local >= 0) {
//				mutatingThisBranch[local] = false;
//			}
//			currentState[site] = enteringStates[d];
//		}
//
//		return true;
//	}
//
//	// holds info to reverse applyBranchStateTransition
//	// touched sites, what state each site had when entering the branch
//	
//	private static final class BranchStateSnapshot {
//		final int[] distinctSites;
//		final byte[] enteringStates;
//
//		BranchStateSnapshot(int[] distinctSites, byte[] enteringStates) {
//			this.distinctSites = distinctSites;
//			this.enteringStates = enteringStates;
//		}
//	}
//
//	// update states with cached states
//	
//	private BranchStateSnapshot applyCachedBranchStateTransition(int nodeId, byte[] currentState, int[] stateCounts) {
//		int[] sites = cachedBranchExitSites[currentBranchCacheIndex[nodeId]][nodeId];
//		if (sites.length == 0) {
//			return null;
//		}
//		byte[] exitStates = cachedBranchExitStates[currentBranchCacheIndex[nodeId]][nodeId];
//		byte[] enteringStates = new byte[sites.length];
//		for (int d = 0; d < sites.length; d++) {
//			int site = sites[d];
//			byte entering = currentState[site];
//			enteringStates[d] = entering;
//			stateCounts[entering]--;
//			stateCounts[exitStates[d]]++;
//			currentState[site] = exitStates[d];
//		}
//		return new BranchStateSnapshot(sites, enteringStates);
//	}
//
//	// reverse applyBranchStateTransition
//	
//	private void undoBranchStateTransition(byte[] currentState, int[] stateCounts, BranchStateSnapshot snapshot) {
//		if (snapshot == null) {
//			return;
//		}
//		for (int d = 0; d < snapshot.distinctSites.length; d++) {
//			int site = snapshot.distinctSites[d];
//			byte original = snapshot.enteringStates[d];
//			stateCounts[currentState[site]]--;
//			currentState[site] = original;
//			stateCounts[original]++;
//		}
//	}
//
//	// check if mutation history is consistent with sampled tips
//	
//	private boolean checkTipConsistency(Node tip, byte[] currentState, int[] activeSites) {
//		int[] observedStates = observedStateByTaxon[taxonIndexByNodeNr[tip.getNr()]];
//		for (int site : activeSites) {
//			int observedState = observedStates[site];
//			if (observedState >= 0 && observedState < 4 && observedState != currentState[site]) {
//				rejectedTipMismatch++;
//				return false;
//			}
//		}
//		return true;
//	}
//
//	// this function calculates logP for a site with at least one mutation
//	
//	private double computeLogPForMutations(double[][] logQ, double[] exitRate, int[] activeSites, double[] logFreq,
//			boolean ratesChangedThisCall) {
//		MutationStore mutationStore = mutationStoreInput.get();
//		final TreeInterface tree = treeInput.get();
//		Node root = tree.getRoot();
//
//		// reuse state values
//		byte[] currentState = scratchCurrentState;
//		int[] stateCounts = scratchStateCounts;
//
//		stateCounts[0] = 0;
//		stateCounts[1] = 0;
//		stateCounts[2] = 0;
//		stateCounts[3] = 0;
//
//		double[] logPHolder = { 0.0 };
//
//		for (int site : activeSites) {
//			byte s = mutationStore.getRootState(site);
//			currentState[site] = s;
//			stateCounts[s]++;
//			logPHolder[0] += logFreq[s];
//		}
//
//		for (Node child : root.getChildren()) {
//			// seed ancestorDirty with ratesChangedThisCall
//			// if subst model params change, every branch must recompute instead of using
//			// cached value under old model params
//			if (!traverse(child, currentState, stateCounts, mutationStore, logQ, exitRate, logPHolder, activeSites,
//					ratesChangedThisCall /* ancestorDirty */)) {
//				return Double.NEGATIVE_INFINITY;
//			}
//		}
//
//		// every branch that was reached above now has a freshly-written cache entry, so
//		// from
//		// here on traverse() may trust cached entries wherever isDirty()/ancestorDirty
//		// say so
//		branchCacheInitialized = true;
//
//		return logPHolder[0];
//	}
//
//	// use instead of computeLogPForMutations when > 1 gamma rate cat
//	
//	private double computeLogPForMutationsWithGamma(double[][] logQ, double[] exitRate, int[] activeSites,
//			double[] logFreq, boolean ratesOrCategoriesChangedThisCall) {
//		MutationStore mutationStore = mutationStoreInput.get();
//		final TreeInterface tree = treeInput.get();
//		Node root = tree.getRoot();
//
//		// reuse state values
//		byte[] currentState = scratchCurrentState;
//		int[] stateCounts = scratchStateCounts;
//
//		stateCounts[0] = 0;
//		stateCounts[1] = 0;
//		stateCounts[2] = 0;
//		stateCounts[3] = 0;
//
//		int numCat = cachedCategoryRates.length;
//		double[] categRates = cachedCategoryRates;
//		double[] categProportions = cachedCategoryProportions;
//
//		if (cachedGammaGroupDelta == null) {
//			// lazily allocated here (not initCore()) because numCat depends on
//			// hasPropInvariantCategory, which is only guaranteed set by the time
//			// calculateLogP()
//			// runs (see initAndValidate()'s comment) -- allocating in initCore() could
//			// under-size
//			// these arrays if +I is added later than the first initCore() pass
//			int nodeCount = tree.getNodeCount();
//			cachedGammaGroupDelta = new double[2][nodeCount][4][numCat];
//			cachedGammaBranchMode = new byte[2][nodeCount];
//			cachedGammaMutSiteIndices = new int[2][nodeCount][];
//			cachedGammaMutExitStates = new byte[2][nodeCount][];
//			cachedGammaMutSiteDelta = new double[2][nodeCount][][];
//			currentGammaCacheIndex = new int[nodeCount];
//			storedGammaCacheIndex = new int[nodeCount];
//			gammaBranchCacheInitialized = false;
//		}
//
//		int nActiveSites = activeSites.length;
//		boolean[] diverged = new boolean[nActiveSites];
//		double[][] groupTotal = new double[4][numCat]; // running total per state per category
//		double[][] siteTotal = new double[nActiveSites][numCat];
//
//		LocalSiteSet divergedSites = new LocalSiteSet(nActiveSites);
//		boolean[] mutatingThisBranch = new boolean[nActiveSites]; // clear after every branch has used it
//
//		double freqLogPSum = 0.0;
//
//		for (int site : activeSites) {
//			byte s = mutationStore.getRootState(site);
//			currentState[site] = s;
//			stateCounts[s]++;
//			freqLogPSum += logFreq[s];
//		}
//
//		for (Node child : root.getChildren()) {
//			// seed ancestorDirty with ratesOrCategoriesChangedThisCall: if subst model,
//			// clock
//			// rate, or site model (gamma shape/pInvar) params change, every branch's cached
//			// delta
//			// is stale (categRates/exitRate feed every branch's delta table) and must
//			// recompute
//			if (!traverseWithGamma(child, currentState, stateCounts, diverged, groupTotal, siteTotal, divergedSites,
//					mutatingThisBranch, mutationStore, logQ, exitRate, categRates, numCat, activeSites,
//					ratesOrCategoriesChangedThisCall /* ancestorDirty */)) {
//				return Double.NEGATIVE_INFINITY;
//			}
//		}
//
//		// every branch that was reached above now has a freshly-written (or
//		// freshly-confirmed)
//		// cache entry, so from here on traverseWithGamma() may trust cached entries
//		// wherever
//		// isDirty()/ancestorDirty/mutationStore.somethingIsDirty() say so
//		gammaBranchCacheInitialized = true;
//
//		// every active site has diverged by now
//		double activeLogP = freqLogPSum;
//		for (int local = 0; local < nActiveSites; local++) {
//			double max = Double.NEGATIVE_INFINITY;
//			double[] mixtureModelTerms = new double[numCat];
//
//			for (int c = 0; c < numCat; c++) {
//				mixtureModelTerms[c] = Math.log(categProportions[c]) + siteTotal[local][c];
//				if (mixtureModelTerms[c] > max) {
//					max = mixtureModelTerms[c];
//				}
//			}
//			if (max == Double.NEGATIVE_INFINITY) {
//				return Double.NEGATIVE_INFINITY;
//			}
//
//			double sumExp = 0.0;
//			for (int c = 0; c < numCat; c++) {
//				sumExp += Math.exp(mixtureModelTerms[c] - max);
//			}
//			activeLogP += max + Math.log(sumExp);
//		}
//
//		return activeLogP;
//	}
//	
	// constant sites with a single rate category.
	// the exponent is additive across edges when there is one rate, so the per edge state
	// counts collapse the whole baseline into one number
	private double computeConstantLogPSingleCat(double[] exitRate, double[] logFreq) {
		// tree traversal to update which sites are known on each branch, cached so it only
		// runs when the topology changed
		traverseUnknown(treeInput.get().getRoot());

		final TreeInterface tree = treeInput.get();

		double totalExitRate = 0.0;

		// the corrections need the total length of the tree, so accumulate it here rather
		// than walking the nodes a second time
		totalBranchLength = 0.0;

		for (Node node : tree.getNodesAsArray()) {
			if (node.isRoot()) {
				continue;
			}
			int[] siteCount = constantCore.getNodePatternCount(node.getNr());
			double branchExitRate = -exitRate[0] * siteCount[0];
			branchExitRate -= exitRate[1] * siteCount[1];
			branchExitRate -= exitRate[2] * siteCount[2];
			branchExitRate -= exitRate[3] * siteCount[3];

			double branchTime = node.getLength() * branchRateModel.getRateForBranch(node);
			totalBranchLength += branchTime;
			totalExitRate += branchExitRate * branchTime;
		}

		constantLogP = totalExitRate + rootFrequencyLogP(logFreq);
		return constantLogP;
	}

	// constant sites with several rate categories.
	// the log of the mixture sits outside the sum over categories, so the per edge counts
	// are no use and the core works the baseline out one pattern at a time
	private double computeConstantLogPGamma(double[] exitRate, double[] logFreq) {
		traverseUnknown(treeInput.get().getRoot());

		final TreeInterface tree = treeInput.get();

		if (nodeBranchTimes == null || nodeBranchTimes.length != tree.getNodeCount()) {
			nodeBranchTimes = new double[tree.getNodeCount()];
		}

		totalBranchLength = 0.0;

		for (Node node : tree.getNodesAsArray()) {
			if (node.isRoot()) {
				nodeBranchTimes[node.getNr()] = 0.0;
				continue;
			}
			double branchTime = node.getLength() * branchRateModel.getRateForBranch(node);
			nodeBranchTimes[node.getNr()] = branchTime;
			totalBranchLength += branchTime;
		}

		constantLogP = gammaConstantCore.calculateConstantLogP(nodeBranchTimes, totalBranchLength,
				exitRate, cachedCategoryRates, cachedCategoryProportions) + rootFrequencyLogP(logFreq);
		return constantLogP;
	}

	// every site contributes the equilibrium frequency of its root state, whatever the
	// rate category
	private double rootFrequencyLogP(double[] logFreq) {
		int[] totalStateCount = constantCore.getATGCcount();

		double logP = 0.0;
		for (int s = 0; s < 4; s++) {
			logP += logFreq[s] * totalStateCount[s];
		}
		return logP;
	}

	
	// correction for one site, summed over the rate categories.
	// charged is what the constant calculation billed the site per unit category rate,
	// event is the part the mutations add that does not scale with the category,
	// difference is the exit rate part that does, and nMutations gives each event its
	// log(categRate), since the event rate is branchRate * categRate * q
	private double categoryCorrection(double charged, double event, double difference, int nMutations) {
		int numCat = cachedCategoryRates.length;

		// with a single rate the charged part cancels and nothing needs summing
		if (numCat == 1) {
			return event + difference;
		}

		double[] categRates = cachedCategoryRates;
		double[] categProportions = cachedCategoryProportions;

		double[] with = new double[numCat];
		double[] without = new double[numCat];

		double maxWith = Double.NEGATIVE_INFINITY;
		double maxWithout = Double.NEGATIVE_INFINITY;

		for (int c = 0; c < numCat; c++) {
			without[c] = Math.log(categProportions[c]) + charged * categRates[c];
			with[c] = without[c] + event + nMutations * Math.log(categRates[c])
					+ difference * categRates[c];

			if (with[c] > maxWith) {
				maxWith = with[c];
			}
			if (without[c] > maxWithout) {
				maxWithout = without[c];
			}
		}

		double sumWith = 0.0;
		double sumWithout = 0.0;
		for (int c = 0; c < numCat; c++) {
			sumWith += Math.exp(with[c] - maxWith);
			sumWithout += Math.exp(without[c] - maxWithout);
		}

		return (maxWith + Math.log(sumWith)) - (maxWithout + Math.log(sumWithout));
	}

	// sites with one mutation, single rate category.
	// the site was charged as constant in the from state over the whole tree, so
	// everything above the mutation cancels and only the exit rate difference below it is
	// left, plus the event
	private double computeSingleMutationLogPSingleCat(double[][] logQ, double[] exitRate, double[] logFreq) {
		MutationStore mutationStore = mutationStoreInput.get();
		final TreeInterface tree = treeInput.get();

		double logPcorrection = 0.0;

		// the store is branch major, so sweeping the branches finds the single mutation
		// and the branch it sits on in one pass
		for (Node node : tree.getNodesAsArray()) {
			if (node.isRoot()) {
				continue;
			}
			int nodeId = node.getNr();
			int count = mutationStore.getMutationCount(nodeId);

			for (int index = 0; index < count; index++) {
				int site = mutationStore.getSiteIndex(nodeId, index);
				if (mutationStore.getMutationCountAtSite(site) != 1) {
					continue;
				}

				byte from = mutationStore.getFromState(nodeId, index);
				byte to = mutationStore.getToState(nodeId, index);

				// a single mutation on an internal branch would put two or more tips in
				// the derived state, which makes the site parsimony informative and sends
				// it to the Felsenstein likelihood instead, so the branch is a tip branch
				// and the only length in the to state is the part of it below the
				// mutation (times run 0 = parent end, 1 = child end)
				double branchTime = node.getLength() * branchRateModel.getRateForBranch(node);
				double branchLength = (1.0 - mutationStore.getMutationTimes(nodeId, index)) * branchTime;

				// log(branchTime) carries both the branch rate scaling of logQ and the
				// Jacobian for times being stored as a fraction of the branch rather than
				// absolute time
				logPcorrection += logQ[from][to] + Math.log(branchTime)
						+ (exitRate[from] - exitRate[to]) * branchLength;
			}
		}

		return logPcorrection;
	}

	// sites with one mutation, several rate categories.
	// the category is shared by everything at a site, so the mutation tilts the whole site
	// towards the faster categories and the charged part no longer cancels
	private double computeSingleMutationLogPGamma(double[][] logQ, double[] exitRate, double[] logFreq) {
		MutationStore mutationStore = mutationStoreInput.get();
		final TreeInterface tree = treeInput.get();

		double logPcorrection = 0.0;

		for (Node node : tree.getNodesAsArray()) {
			if (node.isRoot()) {
				continue;
			}
			int nodeId = node.getNr();
			int count = mutationStore.getMutationCount(nodeId);

			for (int index = 0; index < count; index++) {
				int site = mutationStore.getSiteIndex(nodeId, index);
				if (mutationStore.getMutationCountAtSite(site) != 1) {
					continue;
				}

				byte from = mutationStore.getFromState(nodeId, index);
				byte to = mutationStore.getToState(nodeId, index);

				double branchTime = node.getLength() * branchRateModel.getRateForBranch(node);
				double branchLength = (1.0 - mutationStore.getMutationTimes(nodeId, index)) * branchTime;

				double event = logQ[from][to] + Math.log(branchTime);
				double difference = (exitRate[from] - exitRate[to]) * branchLength;

				logPcorrection += categoryCorrection(-exitRate[from] * totalBranchLength, event,
						difference, 1);
			}
		}

		return logPcorrection;
	}

	// what a two mutation site contributes, kept apart from the combining so that the
	// single category and the gamma path can put it together their own way
	private record TwoMutationPieces(double charged, double event, double difference, double freqDiff) {}

	// the sites carrying more than one mutation
	private Set<Integer> collectMultiSites() {
		MutationStore mutationStore = mutationStoreInput.get();
		final TreeInterface tree = treeInput.get();

		Set<Integer> multiSites = new HashSet<>();
		for (Node node : tree.getNodesAsArray()) {
			if (node.isRoot()) {
				continue;
			}
			int nodeId = node.getNr();
			int count = mutationStore.getMutationCount(nodeId);
			for (int index = 0; index < count; index++) {
				int site = mutationStore.getSiteIndex(nodeId, index);
				if (mutationStore.getMutationCountAtSite(site) > 1) {
					multiSites.add(site);
				}
			}
		}
		return multiSites;
	}

	// works out which arrangement a two mutation site is in and returns its pieces, or
	// null when neither closed form covers it:
	//  - both events on one branch but the second not returning to baseState
	//  - both branches below the root but turning to different states
	//  - the two events on branches that are not both children of the root, which is the
	//    nested pair the detour and triangle operators can make
	private TwoMutationPieces twoMutationPieces(int site, double[][] logQ, double[] exitRate, double[] logFreq) {
		MutationStore mutationStore = mutationStoreInput.get();
		final TreeInterface tree = treeInput.get();

		// the state the constant calculation assumed for the whole tree
		byte baseState = mutationStore.getRootState(site);

		// find the branches carrying the mutations, one entry per branch
		int[] mutationNodes = new int[2];
		int found = 0;
		for (Node node : tree.getNodesAsArray()) {
			if (node.isRoot()) {
				continue;
			}
			int nodeId = node.getNr();
			int count = mutationStore.getMutationCount(nodeId);
			for (int index = 0; index < count; index++) {
				if (mutationStore.getSiteIndex(nodeId, index) == site) {
					mutationNodes[found++] = nodeId;
					break;
				}
			}
		}

		// both events on the same branch
		if (found == 1) {
			Node node = tree.getNode(mutationNodes[0]);
			int nodeId = node.getNr();
			int count = mutationStore.getMutationCount(nodeId);

			// the two events on this branch, in time order
			int first = -1;
			int second = -1;
			for (int index = 0; index < count; index++) {
				if (mutationStore.getSiteIndex(nodeId, index) != site) {
					continue;
				}
				if (first < 0) {
					first = index;
				} else {
					second = index;
				}
			}
			if (mutationStore.getMutationTimes(nodeId, first) > mutationStore.getMutationTimes(nodeId, second)) {
				int swap = first;
				first = second;
				second = swap;
			}

			byte mid = mutationStore.getToState(nodeId, first);
			byte end = mutationStore.getToState(nodeId, second);

			// only a round trip leaves everything below the second event back in
			// baseState, so that only the stretch between the two events differs from
			// what the constant calculation charged
			if (end != baseState) {
				return null;
			}

			double length = node.getLength() * branchRateModel.getRateForBranch(node);
			double between = mutationStore.getMutationTimes(nodeId, second)
					- mutationStore.getMutationTimes(nodeId, first);

			// both events sit on this branch, so the branch rate scaling and the fraction
			// to time Jacobian each count twice
			double event = logQ[baseState][mid] + logQ[mid][baseState] + 2.0 * Math.log(length);
			double difference = (exitRate[baseState] - exitRate[mid]) * between * length;

			return new TwoMutationPieces(-exitRate[baseState] * totalBranchLength, event, difference, 0.0);
		}

		// the root was flipped and the branch below it turns back on each side
		if (found == 2) {
			Node node1 = tree.getNode(mutationNodes[0]);
			Node node2 = tree.getNode(mutationNodes[1]);

			if (!node1.getParent().isRoot() || !node2.getParent().isRoot()) {
				return null;
			}

			int nodeId1 = node1.getNr();
			int nodeId2 = node2.getNr();

			int index1 = -1;
			for (int index = 0; index < mutationStore.getMutationCount(nodeId1); index++) {
				if (mutationStore.getSiteIndex(nodeId1, index) == site) {
					index1 = index;
					break;
				}
			}
			int index2 = -1;
			for (int index = 0; index < mutationStore.getMutationCount(nodeId2); index++) {
				if (mutationStore.getSiteIndex(nodeId2, index) == site) {
					index2 = index;
					break;
				}
			}

			byte chargedState = mutationStore.getToState(nodeId1, index1);
			if (mutationStore.getToState(nodeId2, index2) != chargedState) {
				return null;
			}

			double branchTime1 = node1.getLength() * branchRateModel.getRateForBranch(node1);
			double branchTime2 = node2.getLength() * branchRateModel.getRateForBranch(node2);

			// only the stretches above the two events are in the flipped state
			double above = mutationStore.getMutationTimes(nodeId1, index1) * branchTime1
					+ mutationStore.getMutationTimes(nodeId2, index2) * branchTime2;

			// the two events sit on different branches, so each takes the branch rate
			// scaling and Jacobian of its own branch
			double event = logQ[baseState][chargedState] * 2
					+ Math.log(branchTime1) + Math.log(branchTime2);
			double difference = (exitRate[chargedState] - exitRate[baseState]) * above;

			// unlike the other cases the root is not in the state that was charged, so the
			// frequency term does not cancel. it does not depend on the category
			return new TwoMutationPieces(-exitRate[chargedState] * totalBranchLength, event, difference,
					logFreq[baseState] - logFreq[chargedState]);
		}

		return null;
	}

	// sites with more than one mutation, single rate category
	private double computeMultipleMutationLogPSingleCat(double[][] logQ, double[] exitRate, double[] logFreq) {
		Set<Integer> multiSites = collectMultiSites();
		if (multiSites.isEmpty()) {
			return 0.0;
		}

		MutationStore mutationStore = mutationStoreInput.get();
		double logPcorrection = 0.0;

		for (int site : multiSites) {
			// three or more mutations at one site has no closed form here yet
			if (mutationStore.getMutationCountAtSite(site) != 2) {
				return Double.NEGATIVE_INFINITY;
			}

			TwoMutationPieces pieces = twoMutationPieces(site, logQ, exitRate, logFreq);
			if (pieces == null) {
				return Double.NEGATIVE_INFINITY;
			}

			logPcorrection += pieces.freqDiff() + pieces.event() + pieces.difference();
		}

		return logPcorrection;
	}

	// sites with more than one mutation, several rate categories
	private double computeMultipleMutationLogPGamma(double[][] logQ, double[] exitRate, double[] logFreq) {
		Set<Integer> multiSites = collectMultiSites();
		if (multiSites.isEmpty()) {
			return 0.0;
		}

		MutationStore mutationStore = mutationStoreInput.get();
		double logPcorrection = 0.0;

		for (int site : multiSites) {
			if (mutationStore.getMutationCountAtSite(site) != 2) {
				return Double.NEGATIVE_INFINITY;
			}

			TwoMutationPieces pieces = twoMutationPieces(site, logQ, exitRate, logFreq);
			if (pieces == null) {
				return Double.NEGATIVE_INFINITY;
			}

			logPcorrection += pieces.freqDiff()
					+ categoryCorrection(pieces.charged(), pieces.event(), pieces.difference(), 2);
		}

		return logPcorrection;
	}
	// calculate effective branch lengths for a single site, removing branch lengths
	// for unknowns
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

	protected int traverseUnknown(final Node node) {

		int update = (node.isDirty() | hasDirt);

		int nodeIndex = node.getNr();

		// First update the transition probability matrix(ices) for this branch
		// if (!node.isRoot() && (update != Tree.IS_CLEAN || branchTime !=
		// m_StoredBranchLengths[nodeIndex])) {
		if (!node.isRoot() && (update >= Tree.IS_DIRTY)) {
			update |= Tree.IS_DIRTY;
		}

		// If the node is internal, update the partial likelihoods.
		if (!node.isLeaf()) {

			// Traverse down the two child nodes
			Node child1 = node.getLeft(); // Two children
			int update1 = traverseUnknown(child1);

			Node child2 = node.getRight();
			int update2 = traverseUnknown(child2);

			// Do not do any recomputation if the topology didn't change
			if (update1 > Tree.IS_DIRTY|| update2 > Tree.IS_DIRTY) {

				final int childNum1 = child1.getNr();
				final int childNum2 = child2.getNr();

				constantCore.setNodePartialsForUpdate(nodeIndex);
				update |= (update1 | update2);

				constantCore.calculatePartials(nodeIndex, childNum1, childNum2);
			}
		}
		return update;
	}

//	// caches constant sites that didn't get modified in the proposal
//	private double computeEMATLogPWithConstantSiteCache(double[] exitRate, double[][] logQ, int touched) {
//		SubstitutionModel substModel = substModelInput.get();
//		MutationStore mutationStore = mutationStoreInput.get();
//		final TreeInterface tree = treeInput.get();
//
//		double totalBranchLength = 0.0;
//		for (Node node : tree.getNodesAsArray()) {
//			if (!node.isRoot()) {
//				totalBranchLength += node.getLength() * branchRateModel.getRateForBranch(node);
//			}
//		}
//
//		double[] logFreq = cachedLogFreq;
//
//		int nSites = dataInput.get().getSiteCount();
//
//		int[] activeSites;
//		int touchedCount;
//
//		if (siteClassificationValid) {
//			activeSites = cachedActiveSites;
//			touchedCount = mutationStore.getMutationCountAtSite(touched);
//		} else {
//			int[] mutationCountsPerSite = mutationStore.getMutationCountsPerSiteReadOnly();
//			int zeroCount = 0;
//			int activeCount = 0;
//
//			// shouldn't get here but just in case, initialize active sites one by one
//
//			for (int site = 0; site < nSites; site++) {
//				if (mutationCountsPerSite[site] == 0) {
//					zeroCount++;
//				} else {
//					activeCount++;
//				}
//			}
//
//			int[] zeroMutationSitesFallback = new int[zeroCount];
//			activeSites = new int[activeCount];
//			int z_i = 0; // next free slot in zeroMutationSites
//			int a_i = 0; // next free slot in activesites
//
//			for (int site = 0; site < nSites; site++) {
//				if (mutationCountsPerSite[site] == 0) {
//					zeroMutationSitesFallback[z_i++] = site;
//				} else {
//					activeSites[a_i++] = site;
//				}
//			}
//
//			cachedZeroMutationSites = zeroMutationSitesFallback;
//			cachedActiveSites = activeSites;
//			siteClassificationValid = true;
//			touchedCount = mutationCountsPerSite[touched];
//		}
//
//		boolean isConstantNow = touchedCount == 0;
//		boolean wasConstant = mutationStore.wasTouchedSiteConstant();
//
//		if (wasConstant && !isConstantNow) {
//			// site left the constant class: subtract its old contribution
//			byte oldRoot = mutationStore.getTouchedSiteOldRootState();
//
//			double branchLengthNoUnknowns = effectiveBranchLength(touched, totalBranchLength);
//
//			int numCat = cachedCategoryRates.length;
//			double[] categRates = cachedCategoryRates;
//			double[] categProportions = cachedCategoryProportions;
//
//			double max = Double.NEGATIVE_INFINITY; // account for underflow; should happen rarely but just in case
//			double[] mixtureModelTerms = new double[numCat];
//
//			for (int c = 0; c < numCat; c++) {
//				mixtureModelTerms[c] = Math.log(categProportions[c])
//						+ (-exitRate[oldRoot] * branchLengthNoUnknowns * categRates[c]);
//				if (mixtureModelTerms[c] > max) {
//					max = mixtureModelTerms[c];
//				}
//			}
//
//			double sumExp = 0.0;
//			for (int c = 0; c < numCat; c++) {
//				sumExp += Math.exp(mixtureModelTerms[c] - max);
//			}
//
//			double mixtureModelTerm = max + Math.log(sumExp);
//
//			cachedConstantLogP -= (mixtureModelTerm + logFreq[oldRoot]);
//
//			cachedZeroMutationSites = withoutSite(cachedZeroMutationSites, touched);
//			cachedActiveSites = withSite(cachedActiveSites, touched);
//			activeSites = cachedActiveSites;
//			// constantSiteRootStateCacheValid belongs to computeConstantLogP so false here
//			constantSiteRootStateCacheValid = false;
//		} else if (!wasConstant && isConstantNow) {
//			// site entered the constant class
//			// add its contribution but first verify its consistency (don't trust the
//			// operator got this right)
//			byte newRoot = mutationStore.getRootState(touched);
//			byte[] currentState = new byte[nSites];
//			currentState[touched] = newRoot;
//			for (Node tip : treeInput.get().getExternalNodes()) {
//				if (!checkTipConsistency(tip, currentState, new int[] { touched })) {
//					return Double.NEGATIVE_INFINITY;
//				}
//			}
//
//			double branchLengthNoUnknowns = effectiveBranchLength(touched, totalBranchLength);
//
//			int numCat = cachedCategoryRates.length;
//			double[] categRates = cachedCategoryRates;
//			double[] categProportions = cachedCategoryProportions;
//
//			double max = Double.NEGATIVE_INFINITY;
//			double[] mixtureModelTerms = new double[numCat];
//
//			for (int c = 0; c < numCat; c++) {
//				mixtureModelTerms[c] = Math.log(categProportions[c])
//						+ (-exitRate[newRoot] * branchLengthNoUnknowns * categRates[c]);
//				if (mixtureModelTerms[c] > max) {
//					max = mixtureModelTerms[c];
//				}
//			}
//
//			double sumExp = 0.0;
//			for (int c = 0; c < numCat; c++) {
//				sumExp += Math.exp(mixtureModelTerms[c] - max);
//			}
//
//			double mixtureModelTerm = max + Math.log(sumExp);
//
//			cachedConstantLogP += mixtureModelTerm + logFreq[newRoot];
//
//			cachedZeroMutationSites = withSite(cachedZeroMutationSites, touched);
//			cachedActiveSites = withoutSite(cachedActiveSites, touched);
//			activeSites = cachedActiveSites;
//			// same reasoning as the other branch: this site just entered
//			// cachedZeroMutationSites,
//			// which computeConstantLogP's classification cache doesn't know about.
//			constantSiteRootStateCacheValid = false;
//		}
//		// else: touched site's class didn't change; cachedConstantLogP untouched; don't
//		// need to verify this
//
//		double total = cachedConstantLogP;
//		if (activeSites.length != 0) {
//			// reached only when !super.requiresRecalculation(), so Q/exitRate/branch-rate
//			// are
//			// guaranteed unchanged this call
//			int numCat = cachedCategoryRates.length;
//			double activeLogP = (numCat == 1)
//					? computeLogPForMutations(logQ, exitRate, activeSites, logFreq, false /* ratesChangedThisCall */)
//					: computeLogPForMutationsWithGamma(logQ, exitRate, activeSites, logFreq,
//							false /* ratesOrCategoriesChangedThisCall */);
//			if (Double.isInfinite(activeLogP)) {
//				return Double.NEGATIVE_INFINITY;
//			}
//			total += activeLogP;
//		}
//		return total;
//	}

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
//		storedConstantLogP = constantLogP;
//		storedConstantSiteConsistencyVerified = constantSiteConsistencyVerified;
//
//		storedCachedZeroMutationSites = cachedZeroMutationSites;
//		storedCachedActiveSites = cachedActiveSites;
//		storedSiteClassificationValid = siteClassificationValid;
//
//		storedCachedLogQ = cachedLogQ;
//		storedCachedExitRate = cachedExitRate;
//		storedSubstModelCacheValid = substModelCacheValid;
//
//		storedCachedLogFreq = cachedLogFreq;
//
//		storedCachedCategoryRates = cachedCategoryRates;
//		storedCachedCategoryProportions = cachedCategoryProportions;
//		storedCategoryCacheValid = categoryCacheValid;
//
//		storedCachedConstantSiteRootState = cachedConstantSiteRootState;
//		storedCachedConstantSiteCountAtState = cachedConstantSiteCountAtState;
//		storedCachedConstantSiteUnknownCountAtState = cachedConstantSiteUnknownCountAtState;
//		storedCachedConstantSiteUnknownList = cachedConstantSiteUnknownList;
//		storedConstantSiteRootStateCacheValid = constantSiteRootStateCacheValid;
//
//		// currentBranchCacheIndex mutated in place (like BeerLikelihoodCore.store())
//		System.arraycopy(currentBranchCacheIndex, 0, storedBranchCacheIndex, 0, currentBranchCacheIndex.length);
//
//		if (currentGammaCacheIndex != null) {
//			System.arraycopy(currentGammaCacheIndex, 0, storedGammaCacheIndex, 0, currentGammaCacheIndex.length);
//		}

		constantCore.store();

		super.store();
	}

	@Override
	public void restore() {
//		constantLogP = storedConstantLogP;
//		constantSiteConsistencyVerified = storedConstantSiteConsistencyVerified;
//
//		cachedZeroMutationSites = storedCachedZeroMutationSites;
//		cachedActiveSites = storedCachedActiveSites;
//		siteClassificationValid = storedSiteClassificationValid;
//
//		cachedLogQ = storedCachedLogQ;
//		cachedExitRate = storedCachedExitRate;
//		substModelCacheValid = storedSubstModelCacheValid;
//
//		cachedConstantSiteRootState = storedCachedConstantSiteRootState;
//		cachedConstantSiteCountAtState = storedCachedConstantSiteCountAtState;
//		cachedConstantSiteUnknownCountAtState = storedCachedConstantSiteUnknownCountAtState;
//		cachedConstantSiteUnknownList = storedCachedConstantSiteUnknownList;
//		constantSiteRootStateCacheValid = storedConstantSiteRootStateCacheValid;
//
//		cachedLogFreq = storedCachedLogFreq;
//
//		// pointer swap, not a copy: the buffer slot currentBranchCacheIndex pointed
//		// away from
//		// during this (rejected) proposal was never overwritten (writes always go to
//		// the OTHER
//		// slot, via 1 - index), so swapping back to it is a correct, free "undo"
//		int[] tmpBranchCacheIndex = currentBranchCacheIndex;
//		currentBranchCacheIndex = storedBranchCacheIndex;
//		storedBranchCacheIndex = tmpBranchCacheIndex;
//
//		// same free pointer-swap undo as currentBranchCacheIndex above
//		if (currentGammaCacheIndex != null) {
//			int[] tmpGammaCacheIndex = currentGammaCacheIndex;
//			currentGammaCacheIndex = storedGammaCacheIndex;
//			storedGammaCacheIndex = tmpGammaCacheIndex;
//		}
//
//		cachedCategoryRates = storedCachedCategoryRates;
//		cachedCategoryProportions = storedCachedCategoryProportions;
//		categoryCacheValid = storedCategoryCacheValid;

		constantCore.restore();

		super.restore();
	}
}
