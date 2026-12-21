package mixedemat.likelihood;

import mixedemat.kernels.ConstantLikelihoodCore;
import mixedemat.kernels.GammaConstantLikelihoodCore;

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

	protected ConstantLikelihoodCore constantCore; // core to compute the time spent as gaps or N

	private double constantLogP;
	private double storedConstantLogP;


	// the constant baseline depends on the tree, the clock and the model, but not on the
	// mutations, so a move that touched nothing but the mutation store can reuse it
	private boolean constantLogPValid;
	private boolean storedConstantLogPValid;

	// what the traversal works out depends only on the tree shape, the node heights and
	// the branch rates. a substitution model or rate category move leaves it alone and
	// needs no more than the final combination redone
	private boolean noUnknownTraversalNeeded;
	private boolean storedNoUnknownTraversalNeeded;

	private double[][] cachedLogQ;
	private double[] cachedExitRate;
	private double[] cachedLogFreq;
	private boolean substModelCacheValid; // initialize to false

	private double[] cachedCategoryRates;
	private double[] cachedCategoryProportions;
	/**
	 * The logs of the two arrays above. categoryCorrection runs once per mutation site and
	 * took the log of every category rate and proportion each time, which with four gamma
	 * categories is eight logs per site for values that only change when the site model
	 * does. They are cached here, alongside the rates themselves and under the same
	 * invalidation, leaving only the log-sum-exp that genuinely varies.
	 */
	private double[] cachedLogCategoryRates;
	private double[] cachedLogCategoryProportions;
	private boolean categoryCacheValid = false;

	// reusable scratch buffers for categoryCorrection, avoiding a pair of fresh
	// allocations on every call (one call per active mutation site per calculateLogP())
	private double[] categoryCorrectionWith;
	private double[] categoryCorrectionWithout;

	private int[] siteUnknownIndex;
	private int[] unknownPatternIndex;
	private int nUnknownPatterns;

	// unfolded means per node / unknown pattern
	// used by isUnknownBranch / strandedMutationExists
	// to check mutation can't go on an unknown branch and can't get stranded after a topology move splits a pair
	// call these in traverseUnknown and traverseUnknownGamma to avoid extra traversals
	// a bitset per node, 64 patterns to a word, so a parent is the AND of its children one
	// word at a time
	private long[][][] unfoldedIsUnknown; // [buffer][nodeIndex][compactIndex >>> 6]
	private int nUnknownWords;
	private int[] unfoldedCurrentIndex;
	private int[] unfoldedStoredIndex;
	private boolean[][] leafUnknownForPattern; // [taxonIndex][compactIndex], static once built

	// keep track of whether topology has changed and unknowns need to be updated
	private int unknownTraversalUpdate = Tree.IS_CLEAN;
	
	// track mutation consistency
	private int[] derivedTaxonId;
	private byte[] derivedTaxonValue;
	private List<Node>[] rootToLeafPath;

	// the reference state constant base likelihood assumes
	private byte[] siteReferenceState;
	
	// taxon index of every leaf node
	private int[] leafTaxonIndex;
	
	// to speed up consistency checks
	private byte[] endStateBuf;
	private byte[] latestMutationState; // state most recent mutation leaves
	private int[]stackBuf;

	private int[] parentAccepted;          // parent id of every node in the last accepted state; root is -1
	private boolean parentAcceptedReady = false;
	private boolean[] siteAffected;        // sites a topology move could have made inconsistent
	private int[] affectedList;            // the entries of siteAffected that are true, to clear them cheaply
	private int affectedCount = 0;
	private boolean topologyChangedThisProposal = false;
	private boolean checkAllSites = true;  // full check until the first accepted evaluation (initial state, direct calls in tests)

	// -Demat.shadowCheck=true audits the pruning: it also runs the full check on the sites it skips
	private static final boolean SHADOW_CHECK = Boolean.getBoolean("emat.shadowCheck");
	private static final boolean NO_PRUNE = Boolean.getBoolean("emat.noPrune");
	private long shadowChecks, shadowViolations;
	private final StringBuilder moveDesc = new StringBuilder(); // audit only: what the current topology proposal did
	private boolean[] siteWasBad;                               // audit only: sites that were inconsistent in the last accepted state
	private long unflaggedParentChanges;                        // audit only: parent changes that no node was flagged FILTHY for

	//NFM additions

	// index of the pattern that is all A, all C, all G or all T with nothing unknown,
	// -1 until one is found since 0 is a valid index
	private int[] constantPatternIndexOfState;

	// total length * branch rate over the whole tree, accumulated by computeConstantLogP
	// and used by the corrections. stored alongside constantLogP, since skipping that
	// call leaves this holding the value from whenever it last ran
	private double totalBranchLength;

	// the pattern of the gamma constant core that each data pattern is charged in: its own pattern if it
	// is constant, the fully known pattern of its majority state if it is variable, -1 if all unknown
	private int[] corePatternOfDataPattern;
	private double storedTotalBranchLength;

	// exactly one of constantCore and gammaConstantCore is built, depending on the number
	// of rate categories. they share no state
	private GammaConstantLikelihoodCore gammaConstantCore;

	// length * branch rate above each node, 0 at the root, handed to the gamma core
	private double[] gammaBranchLength;

	// total sites per state across all patterns, for the root frequency term
	private int[] totalStateCount;
	
	// to speed up consistency check
	private int[] oldChain;   // scratch: ancestor branches below moved node in last accepted tree
	private int[] newChain;   // scratch: the same in the proposed tree; needed to only check some mutations
	
	private long topoMoves, affectedTotal, fullChecks;
	private long calcCount = 0;

	@Override
	public void initAndValidate() {
		// EmatLikelihood must never use BEAGLE: it discards the Felsenstein core and
		// computes the likelihood from the explicit mutation history instead. If
		// TreeLikelihood.initAndValidate() succeeds in building a Beagle instance it
		// returns early, leaving m_siteModel and the other Java core fields null, which
		// then NPEs on the next line. Force the plain Java implementation so those fields
		// are always populated, whether or not the BEAGLE library is installed.
		implementationInput.setValue("beast.base.evolution.likelihood.TreeLikelihood", this);

		String previousJavaOnly = System.getProperty("java.only");
		System.setProperty("java.only", "true");
		try {
			super.initAndValidate();
		} finally {
			if (previousJavaOnly == null) {
				System.clearProperty("java.only");
			} else {
				System.setProperty("java.only", previousJavaOnly);
			}
		}

		m_siteModel.setPropInvariantIsCategory(true); // set +I, will default to 0.0 if not provided in xml
		// super.initAndValidate() leaves branchRateModel unset when it finds a usable
		// Beagle instance and returns early, but EmatLikelihood always needs it
		// directly.
		beagle = null;
		if (branchRateModel == null) {
			branchRateModel = branchRateModelInput.get() != null ? branchRateModelInput.get() : new StrictClockModel();
		}
		buildLeafTaxonIndex(); // build this to reuse in the later consistency check
		
		if (SHADOW_CHECK) {
		    Runtime.getRuntime().addShutdownHook(new Thread(() -> System.err.println(
		        "SHADOW pruned tip-consistency audit: " + shadowChecks + " skipped sites checked, " + shadowViolations + " violations")));
		}
	}

	protected void initCore() {
		// +I adds a zero-rate category, so it changes the category count. calculateLogP()
		// decides between the single rate and the gamma path on that count, and so does
		// the core chosen below, so it has to be settled before either reads it -- this
		// runs from super.initAndValidate(), which is before initAndValidate() gets to it
		m_siteModel.setPropInvariantIsCategory(true);

		final int nodeCount = treeInput.get().getNodeCount();
		final int patternCount = dataInput.get().getPatternCount();
		final Alignment data = dataInput.get();

		// TODO: added this line to get code to build / run for now with no N sites
		likelihoodCore.initialize(nodeCount, dataInput.get().getPatternCount(), m_siteModel.getCategoryCount(), true,
				m_useAmbiguities.get());
		
		  unknownPatternIndex = new int[patternCount];
		  nUnknownPatterns = 0;
		
		// count the number of patterns that are constant or constant +N;
		int nNonconstantPatterns = 0;

		for (int i = 0; i < patternCount; i++) {
			boolean unknownSomewhere = false;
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
				if (code >= data.getDataType().getStateCount()) {
					unknownSomewhere = true;
				}
			}
			if (codeOfPattern == -1) {
				nNonconstantPatterns++;
			}
			 unknownPatternIndex[i] = unknownSomewhere ? nUnknownPatterns++ : -1;
		}

		// find site's derived taxon and value for tip consistency check later
		// find by comparing majority state to taxon state
		int[] derivedTaxonIdByPattern = new int[patternCount];
		byte[] derivedTaxonValueByPattern = new byte[patternCount];
		byte[] majorityStateByPattern = new byte[patternCount];
		Arrays.fill(derivedTaxonIdByPattern, -1);

		int stateCount = data.getDataType().getStateCount();
		int[] stateCounts = new int[stateCount];
		for (int i = 0; i < patternCount; i++) {
			Arrays.fill(stateCounts, 0);
			for (int taxon = 0; taxon < data.getTaxonCount(); taxon++) {
				int code = data.getPattern(taxon, i);
				if (code < stateCount) {
					stateCounts[code]++;
				}
			}
			int majorityState = -1;
			int majorityCount = -1;
			for (int s = 0; s < stateCount; s++) {
				if (stateCounts[s] > majorityCount) {
					majorityCount = stateCounts[s];
					majorityState = s;
				}
			}
			if (majorityState < 0) {
				continue; // every taxon unknown at this site, nothing to identify
			}
			majorityStateByPattern[i] = (byte) majorityState;
			for (int taxon = 0; taxon < data.getTaxonCount(); taxon++) {
				int code = data.getPattern(taxon, i);
				if (code < stateCount && code != majorityState) {
					// at most one derived taxon can enter emat
					derivedTaxonIdByPattern[i] = taxon;
					derivedTaxonValueByPattern[i] = (byte) code;
					break;
				}
			}
		}

		// MutationStore indexes mutations by site, not pattern
		// expand patterns out to sites to initialize derivedTaxonId, derivedTaxonValue and
		// siteReferenceState
		derivedTaxonId = new int[data.getSiteCount()];
		derivedTaxonValue = new byte[data.getSiteCount()];
		siteReferenceState = new byte[data.getSiteCount()];
		for (int site = 0; site < data.getSiteCount(); site++) {
			int patternIndex = data.getPatternIndex(site);
			derivedTaxonId[site] = derivedTaxonIdByPattern[patternIndex];
			derivedTaxonValue[site] = derivedTaxonValueByPattern[patternIndex];
			siteReferenceState[site] = majorityStateByPattern[patternIndex];
		}

		// unfolded per taxon / pattern that has missing data anywhere
		// used to seed unfoldedIsUnknown at the leaves for isUnknownBranch / strandedMutationExists
		leafUnknownForPattern = new boolean[data.getTaxonCount()][nUnknownPatterns];
		for (int i = 0; i < patternCount; i++) {
			int compactIndex = unknownPatternIndex[i];
			if (compactIndex < 0) {
				continue;
			}
			for (int taxon = 0; taxon < data.getTaxonCount(); taxon++) {
				leafUnknownForPattern[taxon][compactIndex] = data.getPattern(taxon, i) >= data.getDataType().getStateCount();
			}
		}

		nUnknownWords = (nUnknownPatterns + 63) >>> 6;
		unfoldedIsUnknown = new long[2][nodeCount][nUnknownWords];
		unfoldedCurrentIndex = new int[nodeCount];
		unfoldedStoredIndex = new int[nodeCount];
		// leaf node numbers correspond directly to taxon indices in this codebase's convention
		// (see the existing constantCore.setLeafNodeUnknown(taxon, ...) call below, which relies
		// on the same assumption)
		for (int taxon = 0; taxon < data.getTaxonCount(); taxon++) {
			for (int p = 0; p < nUnknownPatterns; p++) {
				if (leafUnknownForPattern[taxon][p]) {
					unfoldedIsUnknown[0][taxon][p >>> 6] |= 1L << p;
					unfoldedIsUnknown[1][taxon][p >>> 6] |= 1L << p;
				}
			}
		}

		constantPatternIndexOfState = new int[] { -1, -1, -1, -1 };
		// add 4 extra slots to leave room for a zero-weight placeholder if alignment doesn't have data for a base
		// this gets trimmed back once real count of slots used is known
		byte[] stateOfPattern = new byte[patternCount-nNonconstantPatterns+4];
		int[] siteCountOfPattern = new int[patternCount-nNonconstantPatterns+4];
		boolean[][] leafIsUnknown = new boolean[data.getTaxonCount()][patternCount-nNonconstantPatterns+4];
		corePatternOfDataPattern = new int[patternCount];
		Arrays.fill(corePatternOfDataPattern, -1);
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
				corePatternOfDataPattern[i] = j;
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

		// if an alignment has no constant pattern with one of the 4 bases
		// add a zero-weight placeholder to precalculate the constant value
		// in case it's needed later
		for (byte s = 0; s < 4; s++) {
			if (constantPatternIndexOfState[s] < 0) {
				stateOfPattern[j] = s;
				siteCountOfPattern[j] = 0;
				for (int taxon = 0; taxon < data.getTaxonCount(); taxon++) {
					leafIsUnknown[taxon][j] = false;
				}
				constantPatternIndexOfState[s] = j;
				j++;
			}
		}

		if (j < stateOfPattern.length) {
			stateOfPattern = Arrays.copyOf(stateOfPattern, j);
			siteCountOfPattern = Arrays.copyOf(siteCountOfPattern, j);
			for (int taxon = 0; taxon < data.getTaxonCount(); taxon++) {
				leafIsUnknown[taxon] = Arrays.copyOf(leafIsUnknown[taxon], j);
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
			corePatternOfDataPattern[i] = constantPatternIndexOfState[majorityState];
		}

		// the root frequency term needs the total sites per state, which is the same on
		// both paths and cheaper to keep here than to ask a core for
		totalStateCount = new int[4];
		for (int m = 0; m < stateOfPattern.length; m++) {
			totalStateCount[stateOfPattern[m]] += siteCountOfPattern[m];
		}

		// with a single rate the per edge state counts are enough, with more than one the
		// baseline has to be worked out per pattern and those counts are never used. the
		// two cores share nothing, so exactly one of them is built
		if (m_siteModel.getCategoryCount() > 1) {
			constantCore = null;
			gammaConstantCore = new GammaConstantLikelihoodCore();
			gammaConstantCore.initialize(nodeCount, siteCountOfPattern, stateOfPattern);
			gammaBranchLength = new double[nodeCount];

			for (int i = 0; i < nodeCount; i++) {
				gammaConstantCore.initNodeUnknowns(i);
			}
			for (int taxon = 0; taxon < data.getTaxonCount(); taxon++) {
				gammaConstantCore.setLeafNodeUnknown(taxon, leafIsUnknown[taxon]);
			}
		} else {
			gammaConstantCore = null;
			constantCore = new ConstantLikelihoodCore();
			constantCore.initialize(nodeCount, siteCountOfPattern, stateOfPattern);

			for (int i = 0; i < nodeCount; i++) {
				// initializes the boolean arrays for whether a pattern is N here.
				constantCore.initNodeUnknowns(i);
			}
			for (int taxon = 0; taxon < data.getTaxonCount(); taxon++) {
				constantCore.setLeafNodeUnknown(taxon, leafIsUnknown[taxon]);
			}
		}
		
		  siteUnknownIndex = new int[data.getSiteCount()];
		  for (int site = 0; site < data.getSiteCount(); site++) {
			  siteUnknownIndex[site] = unknownPatternIndex[data.getPatternIndex(site)];
		  }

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
		// progress print (calls, topology moves, affected sites, traversals) disabled; uncomment to re-enable
//		if (++calcCount % 100000 == 0) {
//		    System.err.println("calls " + calcCount + ", topology moves " + topoMoves
//		        + ", mean affected sites " + (double) affectedTotal / Math.max(1, topoMoves)
//		        + ", traversals " + fullChecks + " (" + (double) fullChecks / Math.max(1, topoMoves) + " per move)");
//		}
		
		
		
		SubstitutionModel substModel = substModelInput.get();
		m_siteModel.setPropInvariantIsCategory(true); // make sure pinvar 0 category is true; even if no pinvar, this
												// will still work
		
		buildRootToLeafPaths();
		
		// If alignment has 0 sites, return 0.0
		// a site pattern can have weight 0 but non-0 alignment when fullyConstantSites=felsenstein
		// so also check the total
		if (dataInput.get() == null || dataInput.get().getPatternCount() == 0
		        || (totalStateCount[0] + totalStateCount[1] + totalStateCount[2] + totalStateCount[3]) == 0) {
		    logP = 0.0;
		    return logP;
		}
		

		EigenDecomposition eigen = substModel.getEigenDecomposition(null);

		// calculate Q_ij = sum_k (V_ik & E_k * Vinv_kj)
		double[][] Q = new double[4][4];
		double[][] logQ = new double[4][4];
		double[] exitRate = new double[4];

		// per branch mutation cache doesn't know if subst model params changed (Q)
		// figure out Q here
		boolean substModelChangedThisCall = !substModelCacheValid
				|| ((CalculationNode) substModel).isDirtyCalculation();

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
			cachedLogCategoryRates = new double[cachedCategoryRates.length];
			cachedLogCategoryProportions = new double[cachedCategoryProportions.length];
			for (int c = 0; c < cachedCategoryRates.length; c++) {
				cachedLogCategoryRates[c] = Math.log(cachedCategoryRates[c]);
				cachedLogCategoryProportions[c] = Math.log(cachedCategoryProportions[c]);
			}
			categoryCacheValid = true;
		}

		logP = 0.0;
		
		// one rate category or several picks the whole set of paths below
		boolean gamma = cachedCategoryRates.length > 1;

		// nothing in the constant baseline depends on the mutations, so a move that only
		// touched the mutation store reuses the last one
		double clogP;
		if (constantLogPValid) {
			clogP = constantLogP;
		} else {
			clogP = gamma ? computeConstantLogPGamma(exitRate, cachedLogFreq)
					: computeConstantLogPSingleCat(exitRate, cachedLogFreq);
			constantLogPValid = true;
		}

		double slogP = gamma ? computeSingleMutationLogPGamma(logQ, exitRate, cachedLogFreq)
				: computeSingleMutationLogPSingleCat(logQ, exitRate, cachedLogFreq);
		double mlogP = gamma ? computeMultipleMutationLogPGamma(logQ, exitRate, cachedLogFreq)
				: computeMultipleMutationLogPSingleCat(logQ, exitRate, cachedLogFreq);

		if (unknownTraversalUpdate != Tree.IS_CLEAN && strandedMutationExists()) {
			return Double.NEGATIVE_INFINITY;
		}

		logP = clogP + slogP + mlogP;
		return logP;
	}

	// constant sites with a single rate category.
	// the exponent is additive across edges when there is one rate, so the per edge state
	// counts collapse the whole baseline into one number
	private double computeConstantLogPSingleCat(double[] exitRate, double[] logFreq) {
		// which sites are known on each branch, skipped entirely when only the model
		// changed since that leaves the geometry alone
		if (!noUnknownTraversalNeeded) {
			unknownTraversalUpdate = traverseUnknown(treeInput.get().getRoot());
			noUnknownTraversalNeeded = true;
		} else {
			unknownTraversalUpdate = Tree.IS_CLEAN;
		}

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
		// the unknown lengths only move with the geometry, so a substitution model or
		// gamma shape change needs nothing but the combination below
		final TreeInterface tree = treeInput.get();

		totalBranchLength = 0.0;

		for (Node node : tree.getNodesAsArray()) {
			double length = node.isRoot() ? 0.0 : node.getLength() * branchRateModel.getRateForBranch(node);
			gammaBranchLength[node.getNr()] = length;
			totalBranchLength += length;
		}

		if (!noUnknownTraversalNeeded) {
			// the walk only rebuilds the unknown subtrees below a topology change, the
			// lengths they cover are then brought up to date branch by branch
			unknownTraversalUpdate = traverseUnknownGamma(tree.getRoot());
			gammaConstantCore.updateBranchLengths(gammaBranchLength);
			noUnknownTraversalNeeded = true;
		}
		else {
			unknownTraversalUpdate = Tree.IS_CLEAN;
		}

		constantLogP = gammaConstantCore.calculateConstantLogP(totalBranchLength,
				exitRate, cachedCategoryRates, cachedCategoryProportions) + rootFrequencyLogP(logFreq);
		return constantLogP;
	}

	// every site contributes the equilibrium frequency of its root state, whatever the
	// rate category
	private double rootFrequencyLogP(double[] logFreq) {
		double logP = 0.0;
		for (int s = 0; s < 4; s++) {
			logP += logFreq[s] * totalStateCount[s];
		}
		return logP;
	}

	// the length the constant baseline exposed this site to: the whole tree less the branches
	// the site's pattern is unknown on (only the gamma path needs it, as the single rate
	// correction does not use the charged length)
	private double knownLength(int site) {
		if (gammaConstantCore == null) {
			return totalBranchLength;
		}
		int corePattern = corePatternOfDataPattern[dataInput.get().getPatternIndex(site)];
		return corePattern < 0 ? totalBranchLength : totalBranchLength - gammaConstantCore.getUnknownLength(corePattern);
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
		double[] logCategRates = cachedLogCategoryRates;
		double[] logCategProportions = cachedLogCategoryProportions;

		if (categoryCorrectionWith == null || categoryCorrectionWith.length != numCat) {
			categoryCorrectionWith = new double[numCat];
			categoryCorrectionWithout = new double[numCat];
		}
		double[] with = categoryCorrectionWith;
		double[] without = categoryCorrectionWithout;

		double maxWith = Double.NEGATIVE_INFINITY;
		double maxWithout = Double.NEGATIVE_INFINITY;

		for (int c = 0; c < numCat; c++) {
			without[c] = logCategProportions[c] + charged * categRates[c];
			with[c] = without[c] + event + nMutations * logCategRates[c]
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
				
				if (!node.isLeaf()) {
					// mutations may be on internal nodes (can happen if root state is not the most common tip state)
					TwoMutationPieces pieces = notClosedFormPieces(site, logQ, exitRate, logFreq);
					if (pieces == null) {
						return Double.NEGATIVE_INFINITY;
					}
					logPcorrection += pieces.freqDiff() + pieces.event() + pieces.difference();
					continue;
				}

				byte recordedRoot = mutationStore.getRootState(site);
				byte from = recordedRoot; // entering state must be the root state for 1 mutation on a tip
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
			if (count == 0) {
				continue;
			}

			// the branch is the same for every mutation on it, so its time, that time's log
			// and whether the node is a tip are read once here rather than per mutation
			final boolean isLeaf = node.isLeaf();
			final double branchTime = node.getLength() * branchRateModel.getRateForBranch(node);
			final double logBranchTime = Math.log(branchTime);

			for (int index = 0; index < count; index++) {
				int site = mutationStore.getSiteIndex(nodeId, index);
				if (mutationStore.getMutationCountAtSite(site) != 1) {
					continue;
				}
				
				if (!isLeaf) {
					// mutations may be on internal nodes (can happen if root state is not the most common tip state)
					TwoMutationPieces pieces = notClosedFormPieces(site, logQ, exitRate, logFreq);
					if (pieces == null) {
						return Double.NEGATIVE_INFINITY;
					}
					logPcorrection += pieces.freqDiff()
					        + categoryCorrection(pieces.charged(), pieces.event(), pieces.difference(), 1);
					continue;
				}

				byte recordedRoot = mutationStore.getRootState(site);
				byte from = recordedRoot; // from always equals root for 1 mutation on a tip
				byte to = mutationStore.getToState(nodeId, index);

				double branchLength = (1.0 - mutationStore.getMutationTimes(nodeId, index)) * branchTime;

				double event = logQ[from][to] + logBranchTime;
				double difference = (exitRate[from] - exitRate[to]) * branchLength;

				logPcorrection += categoryCorrection(-exitRate[from] * knownLength(site), event,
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
		// except root flip case, where baseState is what the root was changed to
		byte baseState = mutationStore.getRootState(site);
		byte referenceState = findFlipReferenceState(site, baseState);

		// find the branches carrying the mutations, one entry per branch
		// (the caller already checked getMutationCountAtSite(site) == 2)
		int[] branches = mutationStore.getMutationBranchesAtSiteReadOnly(site);
		int[] mutationNodes = new int[2];
		int found;
		if (branches[0] == branches[1]) {
			found = 1;
			mutationNodes[0] = branches[0];
		} else {
			found = 2;
			mutationNodes[0] = branches[0];
			mutationNodes[1] = branches[1];
		}

		// both events on the same branch
		if (found == 1) {
			if (referenceState != baseState) {
				return notClosedFormPieces(site, logQ, exitRate, logFreq);
			}
			   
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
				// if there are only 2 mutations for the site and they are on the same branch
				// they will usually be on a tip branch, so this is the only affected branch
				if (!node.isLeaf()) {
					// mutations may be on internal nodes (can happen if root state is not the most common tip state)
					return notClosedFormPieces(site, logQ, exitRate, logFreq);
				}
				double length = node.getLength() * branchRateModel.getRateForBranch(node);
				double between = mutationStore.getMutationTimes(nodeId, second)
						- mutationStore.getMutationTimes(nodeId, first);
				double lastIncrement = 1.0 - mutationStore.getMutationTimes(nodeId, second); // last bit at end of branch after 2nd mutation
				
				// both events sit on this branch, so the branch rate scaling and the fraction
				// to time Jacobian each count twice
				// also must account for the change of state
				double event = logQ[baseState][mid] + logQ[mid][end] + 2.0 * Math.log(length);
				double difference = length * (((exitRate[baseState] - exitRate[mid])*between) + ((exitRate[baseState] - exitRate[end])*lastIncrement));
				
				return new TwoMutationPieces(-exitRate[baseState] * knownLength(site), event, difference ,0.0);
			}

			// this is a round trip pair
			double length = node.getLength() * branchRateModel.getRateForBranch(node);
			double between = mutationStore.getMutationTimes(nodeId, second)
					- mutationStore.getMutationTimes(nodeId, first);

			// both events sit on this branch, so the branch rate scaling and the fraction
			// to time Jacobian each count twice
			double event = logQ[baseState][mid] + logQ[mid][baseState] + 2.0 * Math.log(length);
			double difference = (exitRate[baseState] - exitRate[mid]) * between * length;

			return new TwoMutationPieces(-exitRate[baseState] * knownLength(site), event, difference, 0.0);
		}

		// the root was flipped and the branch below it turns back on each side
		if (found == 2) {
			Node node1 = tree.getNode(mutationNodes[0]);
			Node node2 = tree.getNode(mutationNodes[1]);

			if (!node1.getParent().isRoot() || !node2.getParent().isRoot()) {
				if (referenceState != baseState) {
					return notClosedFormPieces(site, logQ, exitRate, logFreq);
				}
				   
				// mutations can be on different branches but this not be a root flip
				if (!node1.isLeaf() || !node2.isLeaf()) {
					// mutations can be on different branches but one or more of the branches is internal
					return notClosedFormPieces(site, logQ, exitRate, logFreq);
				}
				
				// two mutations on different tip nodes
				byte to1 = mutationStore.getToState(node1.getNr(), 0);
				byte to2 = mutationStore.getToState(node2.getNr(), 0);

				double branchTime1 = node1.getLength() * branchRateModel.getRateForBranch(node1);
				double branchTime2 = node2.getLength() * branchRateModel.getRateForBranch(node2);
				
				double event1 = logQ[baseState][to1] + Math.log(branchTime1);
				double event2 = logQ[baseState][to2] + Math.log(branchTime2);
				
				// index is 0 because we know this is the only mutation on the branch
				double branchLength1 = (1.0 - mutationStore.getMutationTimes(node1.getNr(), 0)) * branchTime1;
				double branchLength2 = (1.0 - mutationStore.getMutationTimes(node2.getNr(), 0)) * branchTime2;

				double difference1 = (exitRate[baseState] - exitRate[to1]) * branchLength1;
				double difference2 = (exitRate[baseState] - exitRate[to2]) * branchLength2;
				
				// no freqDiff because the root did not change
				return new TwoMutationPieces(-exitRate[baseState] * knownLength(site), event1 + event2, difference1 + difference2, 0.0);
			}

			if (!node1.isLeaf() || !node2.isLeaf()) {
				// root flip but child branch(es) is internal
				return notClosedFormPieces(site, logQ, exitRate, logFreq);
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
				// mutations may be on root's children but end in different states
				return notClosedFormPieces(site, logQ, exitRate, logFreq);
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
			return new TwoMutationPieces(-exitRate[chargedState] * knownLength(site), event, difference,
					logFreq[baseState] - logFreq[chargedState]);
		}

		return null;
	}
	
	// use for case of 3+ mutations or edge cases where mutations are on internal branches
	// not covered easily by closed form expressions
	private TwoMutationPieces notClosedFormPieces(int site, double[][] logQ, double[] exitRate, double[] logFreq) {
		MutationStore mutationStore = mutationStoreInput.get();
		final TreeInterface tree = treeInput.get();
		
		// traverse tree and add all branches that descend from a branch with a mutation
		// those branches will inherit a state different from the base state
		
		// the state the root is in now after the proposal
		byte recordedRoot = mutationStore.getRootState(site);
		
		// the state the constant calculation assumed for the whole tree
		byte referenceState = findFlipReferenceState(site, recordedRoot);
		
		double freqDiff = (referenceState == recordedRoot) ? 0.0
				: logFreq[recordedRoot] - logFreq[referenceState];
		double charged = -exitRate[referenceState] * knownLength(site); // charged is constant site category rate
		
		
		// collect all branches with mutations
		int[] branchesWithMutations = mutationStore.getMutationBranchesAtSiteReadOnly(site);
		int mutationCount = mutationStore.getMutationCountAtSite(site);
		
		if (mutationCount >= 1) {
			// only need to check consistency when there is an internal mutation
			if (siteHasInternalMutation(site)) {
				// if they are all tip branches, there's no way to break consistency
				if (!allTipsConsistent(site)) {
					return null;
				}
			}
		}
		
		// make a map of mutation counts by branch
		Map<Integer, Integer> mutationCountByBranch = new HashMap<>();
		for (int i = 0; i < mutationCount; i++) {
			// increment a counter for this key
			// if key is not in the map, stores value
			// if key is there, replaces existing value with incremented value
		    mutationCountByBranch.merge(branchesWithMutations[i], 1, Integer::sum);
		}
		
		// get the ancestors of every branch with a mutation
		// use this to avoid uninvolved siblings
		Set<Integer> mutationBackbone = new HashSet<>();
		for (int nodeId : mutationCountByBranch.keySet()) {
			Node n = tree.getNode(nodeId);
			while (n != null && mutationBackbone.add(n.getNr()) ) {
				n = n.getParent();
			}
		}
		
		double[] accumulated = new double[2]; // [event, difference]
		boolean[] invalid = new boolean[1];
		
		for (int nodeId : mutationCountByBranch.keySet()) {
			Node node = tree.getNode(nodeId);
			if (isNestedUnderAnotherMutation(node, mutationCountByBranch.keySet())) {
				continue; // the ancestor reached it already
			}
			
			// get branch's true entering state traced from root
			byte enteringState = enteringStateFor(node, site, recordedRoot);
			walkMutations(node, referenceState, enteringState, site, mutationBackbone, mutationCountByBranch, 
					logQ, exitRate, accumulated, invalid);
			if (invalid[0]) {
				return null;
			}
		}
		
		// every unmutated branch reached from the root without crossing a mutation is in the root
		// state, but the constant baseline charged it at the reference state: correct for that.
		// the walk stops at a mutated branch (walkMutations picks up from there), and skips branches
		// the baseline never charged because they are unknown
		if (recordedRoot != referenceState) {
			double rootStateCorrection = exitRate[referenceState] - exitRate[recordedRoot];
			java.util.ArrayDeque<Node> pending = new java.util.ArrayDeque<>();
			pending.push(tree.getRoot());
			while (!pending.isEmpty()) {
				Node parent = pending.pop();
				for (Node child : parent.getChildren()) {
					int childId = child.getNr();
					if (mutationCountByBranch.containsKey(childId) || isUnknownBranch(childId, site)) {
						continue;
					}
					accumulated[1] += rootStateCorrection * child.getLength() * branchRateModel.getRateForBranch(child);
					pending.push(child);
				}
			}
		}

        return new TwoMutationPieces(charged, accumulated[0], accumulated[1], freqDiff);
      	}
	
	// true if some ancestor of this node also has a mutation at this site
	private boolean isNestedUnderAnotherMutation(Node node, Set<Integer> mutationBearingSet) {
		Node n = node.getParent();
		while (n != null) {
			if (mutationBearingSet.contains(n.getNr())) {
				return true;
			}
			n = n.getParent();
		}
		return false;
	}
	
	// sites with more than one mutation, single rate category
	private double computeMultipleMutationLogPSingleCat(double[][] logQ, double[] exitRate, double[] logFreq) {
		Set<Integer> multiSites = collectMultiSites();
		if (multiSites.isEmpty()) {
			return 0.0;
		}
		
		TwoMutationPieces pieces;

		MutationStore mutationStore = mutationStoreInput.get();
		double logPcorrection = 0.0;

		for (int site : multiSites) {
			// small tree traversal for 3+ mutations needed
			if (mutationStore.getMutationCountAtSite(site) != 2) {
				pieces = notClosedFormPieces(site, logQ, exitRate, logFreq);
			}
			else {
				pieces = twoMutationPieces(site, logQ, exitRate, logFreq);
			}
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
		
		TwoMutationPieces pieces;
		int nMutations = 2;

		MutationStore mutationStore = mutationStoreInput.get();
		double logPcorrection = 0.0;

		for (int site : multiSites) {
			int count = mutationStore.getMutationCountAtSite(site);
			if (count != 2) {
				pieces = notClosedFormPieces(site, logQ, exitRate, logFreq);
				nMutations = count;
			}
			else {
				pieces = twoMutationPieces(site, logQ, exitRate, logFreq);
				nMutations = 2;
			}
			if (pieces == null) {
				return Double.NEGATIVE_INFINITY;
			}

			logPcorrection += pieces.freqDiff()
					+ categoryCorrection(pieces.charged(), pieces.event(), pieces.difference(), nMutations);
		}

		return logPcorrection;
	}
	
	// mini traversal through only branches with mutations and their children
	// avoid going through unaffected parts of the tree
	private byte walkMutations(Node node, byte referenceState, byte inheritedState, int site,
			Set<Integer> mutationBackbone, Map<Integer, Integer> mutationCountByBranch, double[][] logQ,
			double[] exitRate, double[] accumulated, boolean[] invalid) {
		
		MutationStore mutationStore = mutationStoreInput.get();
		
		int nodeId = node.getNr();
		double branchTime = node.getLength() * branchRateModel.getRateForBranch(node);
		
		Integer found = mutationCountByBranch.get(nodeId);
		byte endState;
		
		if (found == null) {
			// there's no mutation on this branch for this site
			// an unknown branch has no exposure to charge: it was left out of the baseline
			if (inheritedState != referenceState && !isUnknownBranch(nodeId, site)) {
				accumulated[1] += (exitRate[referenceState] - exitRate[inheritedState]) * branchTime;
			}
			endState = inheritedState;
		}
		else {
			int[] index = new int[found];
			int count = mutationStore.getMutationCount(nodeId);
			int k = 0;
			for (int i = 0; i < count; i++) {
				if (mutationStore.getSiteIndex(nodeId, i) == site) {
					index[k++] = i;
				}
			}
			
			// sort mutations by time
			for (int a = 1; a < index.length; a++) {
				int v = index[a];
				double t = mutationStore.getMutationTimes(nodeId, v);
				int b = a - 1;
				
				while (b >= 0 && mutationStore.getMutationTimes(nodeId,  index[b]) > t) {
					index[b+1] = index[b];
					b--;
				}
				index[b+1] = v;
			}
			
			byte segmentState = inheritedState;
			double segmentStart = 0.0;
			for (int i : index) {
				double t = mutationStore.getMutationTimes(nodeId, i);
				byte to = mutationStore.getToState(nodeId, i);
				if (to == segmentState) {
					// topology move can break mutation history
					invalid[0] = true;
					return inheritedState;
				}
				if (segmentState != referenceState) {
					accumulated[1] += (exitRate[referenceState] - exitRate[segmentState]) * (t - segmentStart) * branchTime;
				}
				accumulated[0] += logQ[segmentState][to] + Math.log(branchTime);
				segmentState = to;
				segmentStart = t;
			}
			if (segmentState != referenceState) {
				accumulated[1] += (exitRate[referenceState] - exitRate[segmentState]) * (1.0 - segmentStart) * branchTime;
			}
			endState = segmentState;
		}

		// check branch's derived state against the real data if it's a leaf
		if (node.isLeaf() && !isUnknownBranch(nodeId, site)
				&& dataInput.get().getPattern(leafTaxonIndex[nodeId], dataInput.get().getPatternIndex(site)) != endState) {
			invalid[0] = true;
			return endState;
		}

		if (!node.isLeaf()) {
			// recurse into parts of tree that are different from the constant baseline
			Node left = node.getLeft();
			Node right = node.getRight();
			if ((endState != referenceState || mutationBackbone.contains(left.getNr())) && !isUnknownBranch(left.getNr(), site)) {
				walkMutations(left, referenceState, endState, site, mutationBackbone, mutationCountByBranch,
	                    logQ, exitRate, accumulated, invalid);
			}
			if ((endState != referenceState || mutationBackbone.contains(right.getNr())) && !isUnknownBranch(right.getNr(), site)) {
				walkMutations(right, referenceState, endState, site, mutationBackbone, mutationCountByBranch,
	                    logQ, exitRate, accumulated, invalid);
			}
		}

		return endState;
	}

	protected int traverseUnknown(final Node node) {

		int update = (node.isDirty() | hasDirt);

		int nodeIndex = node.getNr();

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
				updateUnfoldedIsUnknown(nodeIndex, childNum1, childNum2);
			}
		}
		return update;
	}

	// same walk for the gamma core, which tracks the unknown subtrees but keeps no per
	// edge state counts, since those are no use once the categories are integrated over.
	// the unknown subtrees only depend on the topology, so like traverseUnknown() this
	// only rebuilds below a filthy child. the lengths they cover are the core's
	// updateBranchLengths(), which picks up height moves without any walk
	protected int traverseUnknownGamma(final Node node) {

		int update = (node.isDirty() | hasDirt);

		int nodeIndex = node.getNr();

		if (!node.isRoot() && (update >= Tree.IS_DIRTY)) {
			update |= Tree.IS_DIRTY;
		}

		if (!node.isLeaf()) {

			Node child1 = node.getLeft();
			int update1 = traverseUnknownGamma(child1);

			Node child2 = node.getRight();
			int update2 = traverseUnknownGamma(child2);

			if (update1 > Tree.IS_DIRTY || update2 > Tree.IS_DIRTY) {

				final int childNum1 = child1.getNr();
				final int childNum2 = child2.getNr();

				update |= (update1 | update2);

				gammaConstantCore.calculateUnknownPartials(nodeIndex, childNum1, childNum2);
				updateUnfoldedIsUnknown(nodeIndex, childNum1, childNum2);
			}
		}
		return update;
	}

	@Override
	public boolean requiresRecalculation() {
		// check if MutationStore changed
		MutationStore mutationStore = mutationStoreInput.get();
		
		if (!parentAcceptedReady) {
		    refreshParentAccepted();
		    parentAcceptedReady = true;
		}

		// anything the base class reports is the tree, the clock or the model, all of
		// which the constant baseline is built from
		boolean otherDirty = super.requiresRecalculation();
		if (otherDirty) {
			constantLogPValid = false;

			// only the geometry invalidates the traversal: the tree itself, or the branch
			// rates, since the traversal works in length * branch rate. a substitution
			// model or gamma shape move reaches here too but changes neither
			boolean treeDirty = treeInput.get().somethingIsDirty();
			boolean ratesDirty = (branchRateModel instanceof CalculationNode)
					&& ((CalculationNode) branchRateModel).isDirtyCalculation();

			if (ratesDirty) {
				hasDirt = Tree.IS_DIRTY;
			}
			
			if (treeDirty || ratesDirty) {
				noUnknownTraversalNeeded = false;
			}
		}
		
		topologyChangedThisProposal = false;
		clearAffected();                                   // marks belong to this proposal only
		if (SHADOW_CHECK) {
		    moveDesc.setLength(0);
		}

		for (Node nd : treeInput.get().getNodesAsArray()) {
		    int parentNow = nd.isRoot() ? -1 : nd.getParent().getNr();
		    if (parentNow == parentAccepted[nd.getNr()]) {
		        continue;
		    }
		    topologyChangedThisProposal = true;

		    int oldLen = 0, newLen = 0;
		    int nodeCount = parentAccepted.length;
		    for (int a = parentAccepted[nd.getNr()]; a >= 0 && parentAccepted[a] >= 0 && oldLen < nodeCount; a = parentAccepted[a]) {
		        oldChain[oldLen++] = a;
		    }
		    for (Node a = nd.getParent(); a != null && !a.isRoot() && newLen < nodeCount; a = a.getParent()) {
		        newChain[newLen++] = a.getNr();
		    }

		    int fullOldLen = oldLen, fullNewLen = newLen;       // audit only: lengths before peeling

		    // the chains meet and share everything above that point; peel off the shared top
		    while (oldLen > 0 && newLen > 0 && oldChain[oldLen - 1] == newChain[newLen - 1]) {
		        oldLen--;
		        newLen--;
		    }

		    if (SHADOW_CHECK) {
		        moveDesc.append(" [f=").append(nd.getNr())
		            .append(" oldParent=").append(parentAccepted[nd.getNr()])
		            .append(" newParent=").append(nd.isRoot() ? -1 : nd.getParent().getNr())
		            .append(" oldChain=").append(java.util.Arrays.toString(java.util.Arrays.copyOf(oldChain, fullOldLen)))
		            .append(" newChain=").append(java.util.Arrays.toString(java.util.Arrays.copyOf(newChain, fullNewLen)))
		            .append(" marked(old/new)=").append(oldLen).append("/").append(newLen).append("]");
		    }
		    for (int i = 0; i < oldLen; i++) markSitesOnBranch(oldChain[i]);
		    for (int i = 0; i < newLen; i++) markSitesOnBranch(newChain[i]);
		}
		
		if (topologyChangedThisProposal) {                 // once per proposal, not once per filthy node
		    topoMoves++;
		    affectedTotal += affectedCount;
		}
		
		return otherDirty || mutationStore.somethingIsDirty();
	}
	
	private void clearAffected() {
	    for (int i = 0; i < affectedCount; i++) {
	        siteAffected[affectedList[i]] = false;
	    }
	    affectedCount = 0;
	}
	
	private void markSitesOnBranch(int nodeId) {
		MutationStore mutationStore = mutationStoreInput.get();
		for (int i = 0, c = mutationStore.getMutationCount(nodeId); i < c; i++) {
			int site = mutationStore.getSiteIndex(nodeId, i);
	        if (!siteAffected[site]) {
	            siteAffected[site] = true;
	            affectedList[affectedCount++] = site;
	        }
		}
	}
	
	private void refreshParentAccepted() {
	    for (Node n : treeInput.get().getNodesAsArray()) {
	        parentAccepted[n.getNr()] = n.isRoot() ? -1 : n.getParent().getNr();
	    }
	}
	
	@Override
	protected void accept() {
	    if (SHADOW_CHECK && parentAcceptedReady) {
	        // audit: parentAccepted is still the previous accepted tree here. every node whose parent differs
	        // from it should have been flagged FILTHY by the operator; report the ones that were not
	        for (Node n : treeInput.get().getNodesAsArray()) {
	            int now = n.isRoot() ? -1 : n.getParent().getNr();
	            if (now != parentAccepted[n.getNr()] && (n.isDirty() & Tree.IS_FILTHY) == 0) {
	                unflaggedParentChanges++;
	                if (unflaggedParentChanges <= 20) {
	                    System.err.println("UNFLAGGED PARENT CHANGE: node " + n.getNr()
	                        + " parentAccepted=" + parentAccepted[n.getNr()] + " parentNow=" + now
	                        + " dirtyFlag=" + n.isDirty() + " topologyChangedThisProposal=" + topologyChangedThisProposal
	                        + " move=" + moveDesc);
	                }
	            }
	        }
	    }
	    if (!parentAcceptedReady || topologyChangedThisProposal) {
	        refreshParentAccepted();
	        parentAcceptedReady = true;
	    }
	    checkAllSites = false;     // after first iteration only affected sites need the check

	    if (SHADOW_CHECK) {
	        // audit: after every accepted proposal, run the full check on every site and report each site that
	        // is newly inconsistent. moveDesc / topologyChangedThisProposal / store dirtiness then describe the
	        // proposal that created the problem
	        MutationStore auditStore = mutationStoreInput.get();
	        int auditSites = dataInput.get().getSiteCount();
	        for (int site = 0; site < auditSites; site++) {
	            boolean bad = !fullSiteCheck(site);
	            if (bad && !siteWasBad[site]) {
	                System.err.println("ACCEPTED INCONSISTENT: site " + site
	                    + " topologyChanged=" + topologyChangedThisProposal
	                    + " storeDirty=" + auditStore.somethingIsDirty()
	                    + " mutationCount=" + auditStore.getMutationCountAtSite(site)
	                    + " rootState=" + auditStore.getRootState(site)
	                    + " move=" + moveDesc);
	            }
	            siteWasBad[site] = bad;
	        }
	    }
	    super.accept();
	}
	
	private boolean topologyChanged() {
		for (Node node : treeInput.get().getNodesAsArray()) {
			if ((node.isDirty() & Tree.IS_FILTHY) != 0) {
				return true;
			}
		}
		return false;
	}
	
	public boolean isUnknownBranch(int nodeId, int site) {
		int compactIndex = siteUnknownIndex[site];
		if (compactIndex < 0) {
			return false; // site has no missing data so branch is not unknown
		}
		return unfoldedBit(unfoldedCurrentIndex, nodeId, compactIndex);
	}

	private boolean unfoldedBit(int[] bufferIndex, int nodeId, int compactIndex) {
		return (unfoldedIsUnknown[bufferIndex[nodeId]][nodeId][compactIndex >>> 6] & (1L << compactIndex)) != 0;
	}

	// called from traverseUnknown or traverseUnknownGamma to avoid extra traversals
	// if both children are unknown, parent is unknown
	private void updateUnfoldedIsUnknown(int node, int left, int right) {
		unfoldedCurrentIndex[node] = 1 - unfoldedCurrentIndex[node];
		long[] parent = unfoldedIsUnknown[unfoldedCurrentIndex[node]][node];
		long[] c1 = unfoldedIsUnknown[unfoldedCurrentIndex[left]][left];
		long[] c2 = unfoldedIsUnknown[unfoldedCurrentIndex[right]][right];
		for (int w = 0; w < nUnknownWords; w++) {
			parent[w] = c1[w] & c2[w];
		}
	}

	// a mutation sitting on a branch that is unknown for its site is stranded: the
	// likelihood marginalises that branch away, and every operator refuses to touch an
	// unknown branch, so the mutation can never be moved or removed again. rejecting the
	// proposal keeps the chain out of a state it has no way back out of
	//
	// no before/after comparison is needed. every operator checks isUnknownBranch() before
	// placing a mutation, so a mutation can only ever have arrived on a known branch, and
	// finding one on an unknown branch already means the branch turned unknown under it
	//
	// only sites carrying more than one mutation can reach that state. a site with exactly
	// one mutation has it on the derived taxon's tip branch, and a tip is unknown only when
	// that taxon is an N, which the data fixes and no topology move can change. the store
	// keeps that set, so nothing here walks the tree or the alignment
	private boolean strandedMutationExists() {
		MutationStore mutationStore = mutationStoreInput.get();
		int[] sites = mutationStore.getMultiMutationSitesReadOnly();
		int siteCount = mutationStore.getMultiMutationSiteCount();

		for (int i = 0; i < siteCount; i++) {
			int site = sites[i];

			int compactIndex = siteUnknownIndex[site];
			if (compactIndex < 0) {
				continue; // site has no missing data, so no branch is unknown for it
			}

			int[] branches = mutationStore.getMutationBranchesAtSiteReadOnly(site);
			int branchCount = mutationStore.getMutationCountAtSite(site);

			for (int k = 0; k < branchCount; k++) {
				if (unfoldedBit(unfoldedCurrentIndex, branches[k], compactIndex)) {
					return true;
				}
			}
		}
		return false;
	}

	// get the reference state assumed for this site, obtained directly from the data
	private byte findFlipReferenceState(int site, byte recordedRoot) {
	    return siteReferenceState[site];
	}

	private boolean allTipsConsistent(int site) {
	    if (!NO_PRUNE && !checkAllSites && !siteAffected[site]) {
	        if (SHADOW_CHECK) {                       // audit: the skipped site should still be consistent
	            shadowChecks++;
	            if (!fullSiteCheck(site)) {
	                shadowViolations++;
	                if (shadowViolations <= 20) {
	                    MutationStore ms = mutationStoreInput.get();
	                    int filthy = 0;
	                    for (Node n : treeInput.get().getNodesAsArray()) {
	                        if ((n.isDirty() & Tree.IS_FILTHY) != 0) filthy++;
	                    }
	                    StringBuilder sb = new StringBuilder();
	                    int[] br = ms.getMutationBranchesAtSiteReadOnly(site);
	                    for (int i = 0, c = ms.getMutationCountAtSite(site); i < c; i++) {
	                        Node bn = treeInput.get().getNode(br[i]);
		                        sb.append(br[i]).append("(parentNow=").append(bn.isRoot() ? -1 : bn.getParent().getNr())
		                            .append(",parentAccepted=").append(parentAccepted[br[i]]).append(") ");
	                    }
	                    Node rootNow = treeInput.get().getRoot();
		                    StringBuilder rootKids = new StringBuilder();         // root children in the last accepted tree
		                    int rootAccepted = -1;
		                    for (int i = 0; i < parentAccepted.length; i++) {
		                        if (parentAccepted[i] < 0) rootAccepted = i;
		                    }
		                    for (int i = 0; i < parentAccepted.length; i++) {
		                        if (parentAccepted[i] == rootAccepted) rootKids.append(i).append(' ');
		                    }
		                    System.err.println("SHADOW violation: site " + site
		                        + " move=" + moveDesc
		                        + " rootNow=" + rootNow.getNr() + " rootChildrenNow=[" + rootNow.getLeft().getNr() + "," + rootNow.getRight().getNr() + "]"
		                        + " rootAccepted=" + rootAccepted + " rootChildrenAccepted=[" + rootKids + "]"
	                        + " topologyChanged=" + topologyChangedThisProposal
	                        + " filthyNodes=" + filthy
	                        + " storeDirty=" + ms.somethingIsDirty()
	                        + " rootNr=" + treeInput.get().getRoot().getNr()
	                        + " mutationBranches=[" + sb + "]"
	                        + " siteWasMarked=" + siteAffected[site]);
	                }
	            }
	        }
	        return true;
	    }
	    return fullSiteCheck(site);
	}
	
	private boolean fullSiteCheck(int site) {
	    MutationStore mutationStore = mutationStoreInput.get();
	    int[] counts = mutationStore.getMutationCountsPerSiteReadOnly();
	    fullChecks++;
	    return !(counts[site] > 0 && siteHasInternalMutation(site)
	            && !tipsConsistentForSite(site, mutationStore.getRootState(site)));
	}
	
	private void buildLeafTaxonIndex() {
		TreeInterface tree = treeInput.get();
		Alignment data = dataInput.get();
		int nodeCount = tree.getNodeCount();
		
		parentAccepted = new int[nodeCount];
		siteAffected = new boolean[data.getSiteCount()];
		affectedList = new int[data.getSiteCount()];
		
		leafTaxonIndex = new int[tree.getNodeCount()];
		Arrays.fill(leafTaxonIndex, -1);
		for (Node leaf : tree.getExternalNodes()) {
			leafTaxonIndex[leaf.getNr()] = getTaxonIndex(leaf.getID(), data);
		}
		
	    // scratch arrays for tipsConsistentForSite
	    endStateBuf = new byte[nodeCount];
	    latestMutationState = new byte[nodeCount];
	    Arrays.fill(latestMutationState, (byte) -1);   // -1 = no mutation at this site on this branch
	    stackBuf = new int[nodeCount];
	    
	    parentAccepted = new int[nodeCount];
	    oldChain = new int[nodeCount];
	    siteWasBad = new boolean[data.getSiteCount()];
	    newChain = new int[nodeCount];
	    siteAffected = new boolean[data.getSiteCount()];
	    affectedList = new int[data.getSiteCount()];
	}
	
	private boolean tipsConsistentForSite(int site, byte recordedRoot) {
		MutationStore mutationStore = mutationStoreInput.get();
		int[] branches = mutationStore.getMutationBranchesAtSiteReadOnly(site);
		int nMutationsAtSite = mutationStore.getMutationCountAtSite(site);
		
		for (int i = 0; i < nMutationsAtSite; i++) {
			latestMutationState[branches[i]] = lastToStateOnBranch(branches[i], site, (byte) 0);
		}
		try {
			Alignment data = dataInput.get();
		    TreeInterface tree = treeInput.get();
		    int stateCount = data.getDataType().getStateCount();
		    int patternIndex = data.getPatternIndex(site);
	
		    Node root = tree.getRoot();
		    endStateBuf[root.getNr()] = recordedRoot;
		    int top = 0;
		    stackBuf[top++] = root.getNr();
		    while (top > 0) {
		    	Node parent = tree.getNode(stackBuf[--top]);
		        for (Node child : parent.getChildren()) {
		            int id = child.getNr();
		            endStateBuf[id] = latestMutationState[id] >= 0 ? latestMutationState[id] : endStateBuf[parent.getNr()];
		            if (child.isLeaf()) {
		                int code = data.getPattern(leafTaxonIndex[child.getNr()], patternIndex);
		                if (code < stateCount && code != endStateBuf[id]) {
		                    return false;
		                }
		            } else {
		                stackBuf[top++] = id;
		            }
		        }
		    }
		    return true;
		}
		finally {
	        for (int i = 0; i < nMutationsAtSite; i++) {
	            latestMutationState[branches[i]] = -1;        // reset
	        }
		}
		
	}

	// resets per-node path cache
	// don't rebuild each time for efficiency
	private void buildRootToLeafPaths() {
		rootToLeafPath = new List[treeInput.get().getNodeCount()];
	}

	// build root to node path for any node
	// parent -> child
	private List<Node> getRootToLeafPath(int nodeId) {
		List<Node> path = rootToLeafPath[nodeId];
		if (path != null) {
			return path;
		}
		path = new ArrayList<>();
		for (Node n = treeInput.get().getNode(nodeId); !n.isRoot(); n = n.getParent()) {
			path.add(n);
		}
		Collections.reverse(path); // root's child first, target node last
		rootToLeafPath[nodeId] = path;
		return path;
	}

	// check if site has an internal mutations
	// leaf only mutations can't be broken by topology changes
	private boolean siteHasInternalMutation(int site) {
		MutationStore mutationStore = mutationStoreInput.get();
		TreeInterface tree = treeInput.get();
		int[] branches = mutationStore.getMutationBranchesAtSiteReadOnly(site);
		int count = mutationStore.getMutationCountAtSite(site);
		for (int i = 0; i < count; i++) {
			if (!tree.getNode(branches[i]).isLeaf()) {
				return true;
			}
		}
		return false;
	}

	// get state entering node starting from root
	public byte enteringStateFor(Node node, int site, byte recordedRoot) {
	    // site with a single mutation must have the mutation on the tip
	    // so the entering state must be the root
	    if (mutationStoreInput.get().getMutationCountAtSite(site) == 1
	    		&& mutationStoreInput.get().getMutationBranchesAtSiteReadOnly(site)[0] == node.getNr()) {
	    	// also verify this branch has the mutation
	    	// can only break in the case of a uniform root flip
	    	return recordedRoot;
	    }
	    
	    byte state = recordedRoot;
	    
	    for (Node n : getRootToLeafPath(node.getParent().getNr())) {
	        state = lastToStateOnBranch(n.getNr(), site, state);
	    }
	    return state;
	}
	
	public double[][] getLogQ() {
		SubstitutionModel substModel = substModelInput.get();
		EigenDecomposition eigen = substModel.getEigenDecomposition(null);
		
		// calculate Q_ij = sum_k (V_ik & E_k * Vinv_kj)
		double[][] Q = new double[4][4];
		double[][] logQ = new double[4][4];
		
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
		
		return logQ;
	}
	
	// get single branch's state after applying the mutations at the site
	private byte lastToStateOnBranch(int nodeId, int site, byte inheritedState) {
		MutationStore mutationStore = mutationStoreInput.get();
		int count = mutationStore.getMutationCount(nodeId);
		int latestIndex = -1;
		double latestTime = -1.0;
		for (int i = 0; i < count; i++) {
			if (mutationStore.getSiteIndex(nodeId, i) != site) {
				continue;
			}
			double t = mutationStore.getMutationTimes(nodeId, i);
			if (t > latestTime) {
				latestTime = t;
				latestIndex = i;
			}
		}
		return latestIndex < 0 ? inheritedState : mutationStore.getToState(nodeId, latestIndex);
	}

	@Override
	public void store() {
		storedConstantLogP = constantLogP;
		storedConstantLogPValid = constantLogPValid;
		storedNoUnknownTraversalNeeded = noUnknownTraversalNeeded;
		storedTotalBranchLength = totalBranchLength;

		if (constantCore != null) {
			constantCore.store();
		} else {
			gammaConstantCore.store();
		}

		System.arraycopy(unfoldedCurrentIndex, 0, unfoldedStoredIndex, 0, unfoldedCurrentIndex.length);

		super.store();
	}

	@Override
	public void restore() {
		constantLogP = storedConstantLogP;
		constantLogPValid = storedConstantLogPValid;
		noUnknownTraversalNeeded = storedNoUnknownTraversalNeeded;
		totalBranchLength = storedTotalBranchLength;
		
		// a rejected move leaves these holding what was computed for the proposal that
		// was thrown away, and the model will not report itself dirty again, so the next
		// evaluation would go on using them. cheaper to drop them than to store them
		substModelCacheValid = false;
		categoryCacheValid = false;

		if (constantCore != null) {
			constantCore.restore();
		} else {
			gammaConstantCore.restore();
		}

		int[] tmpRawIndex = unfoldedCurrentIndex;
		unfoldedCurrentIndex = unfoldedStoredIndex;
		unfoldedStoredIndex = tmpRawIndex;

		super.restore();
	}
}
