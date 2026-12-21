package mixedemat.likelihood;

import static mixedemat.kernels.ConsensusDistance.CONSENSUS_SCALE;

import mixedemat.kernels.PatternScan;
import mixedemat.kernels.PatternScanVec;
import mixedemat.kernels.ConsensusDistance;
import mixedemat.kernels.ConsensusDistanceVec;
import mixedemat.kernels.ConsensusMerge;
import mixedemat.kernels.ConsensusMergeVec;

import java.util.*;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.core.Log;
import beast.base.evolution.branchratemodel.BranchRateModel;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.SubstitutionModel;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.Tree;
import beast.base.evolution.tree.TreeInterface;
import beast.base.inference.State;
import mixedemat.alignment.SubtreePatternAlignment;
import targetedbeast.edgeweights.EdgeWeights;

@Description("Calculates the probability of sequence data on a beast.tree given a site and substitution model using "
		+ "a variant of the 'peeling algorithm'. For details, see"
		+ "Felsenstein, Joseph (1981). Evolutionary trees from DNA sequences: a maximum likelihood approach. J Mol Evol 17 (6): 368-376.")
public class SubtreePatternTreeLikelihood extends SubtreePatternGenericTreeLikelihood implements EdgeWeights {

	final public Input<Boolean> useSIMDInput = new Input<>("useSIMD",
			"merge the consensus vectors a machine word at a time. Requires the JVM option "
			+ "--add-modules jdk.incubator.vector; without it this falls back to the scalar "
			+ "merge, which gives identical results", true);

	final public Input<Double> maxWeightInput = new Input<>("maxWeight",
			"maximum weight for an edge", 10.0);

	final public Input<Double> minWeightInput = new Input<>("minWeight",
			"offset added to every edge weight, so a perfectly placed subtree still has a "
			+ "non-zero reverse proposal probability; also the offset added to every target weight",
			0.1);

	final public Input<Boolean> m_useAmbiguities = new Input<>("useAmbiguities",
			"flag to indicate that sites containing ambiguous states should be handled instead of ignored (the default)",
			false);
	final public Input<Boolean> m_useTipLikelihoods = new Input<>("useTipLikelihoods",
			"flag to indicate that partial likelihoods are provided at the tips", false);
	final public Input<String> implementationInput = new Input<>("implementation",
			"name of class that implements this treelikelihood potentially more efficiently. "
					+ "This class will be tried first, with the TreeLikelihood as fallback implementation. "
					+ "When multi-threading, multiple objects can be created.",
			"beast.evolution.likelihood.BeagleTreeLikelihood");

	public static enum Scaling {
		none, always, _default
	};

	final public Input<Scaling> scaling = new Input<>("scaling", "type of scaling to use, one of "
			+ Arrays.toString(Scaling.values()) + ". If not specified, the -beagle_scaling flag is used.", Scaling.none,
			Scaling.values());

	final public Input<Frequencies> rootFrequenciesInput = new Input<>("rootFrequencies",
			"prior state frequencies at root, optional", Input.Validate.OPTIONAL);

	/**
	 * calculation engine *
	 */
	protected SubtreePatternLikelihoodCore likelihoodCore;

	public SubtreePatternLikelihoodCore getLikelihoodCore() {
		return likelihoodCore;
	}

	/**
	 * BEASTObject associated with inputs. Since none of the inputs are StateNodes,
	 * it is safe to link to them only once, during initAndValidate.
	 */
	protected SubstitutionModel substitutionModel;
	protected SiteModel.Base m_siteModel;
	protected BranchRateModel.Base branchRateModel;

	public SubstitutionModel getSubstitutionModel() {
		return substitutionModel;
	}

	/**
	 * flag to indicate the // when CLEAN=0, nothing needs to be recalculated for
	 * the node // when DIRTY=1 indicates a node partial needs to be recalculated //
	 * when FILTHY=2 indicates the indices for the node need to be recalculated //
	 * (often not necessary while node partial recalculation is required)
	 */
	protected int hasDirt;

	/**
	 * Lengths of the branches in the tree associated with each of the nodes in the
	 * tree through their node numbers. By comparing whether the current branch
	 * length differs from stored branch lengths, it is tested whether a node is
	 * dirty and needs to be recomputed (there may be other reasons as well...).
	 * These lengths take branch rate models in account.
	 */
	protected double[] m_branchLengths;
	protected double[] storedBranchLengths;

	/**
	 * memory allocation for likelihoods for each of the patterns *
	 */
	protected double[] patternLogLikelihoods;

	/** Log likelihood per root slot, before it is spread back over the patterns. */
	protected double[] slotLogLikelihoods;

	/** The root's pattern-to-slot map, as of the last evaluation. */
	protected int[] rootSlotMap;
	/**
	 * memory allocation for the root partials *
	 */
	protected double[] m_fRootPartials;
	/**
	 * memory allocation for probability tables obtained from the SiteModel *
	 */
	protected double[] probabilities;

	protected int matrixSize;

	private int[][][] calcForPatterns;

//	private List<Integer[]>[][] mutations;
	private int[][][] mutations;

	private int[][][] map;

	/**
	 * Where each global pattern's partials live at this node, as a <em>dense slot</em>:
	 * 0..stateCount-1 for the reserved constant states, stateCount+rank for a pattern still
	 * unresolved here, -2 for wholly unknown. Slots are assigned in calcForPatterns order,
	 * so a node's live patterns occupy one contiguous run and its arrays are sized to what
	 * it actually uses rather than to the whole pattern axis.
	 *
	 * <p>This is kept alongside {@link #map} rather than replacing it: map's -1/0..3
	 * encoding is what decides whether a pattern is still live, and dense slots from two
	 * different children are not comparable, so the decision cannot be made from them.
	 */
	private int[][][] slot;

	/** Number of live patterns at a node, so its arrays need stateCount + this slots. */
	private int[][] liveCount;

	// consensus only ever holds {0, 1/4, 1/2, 1}: 1/4 at an ambiguous leaf, 1 at an observed
	// one, and the merge below clamps every internal value to 0, 1/2 or 1. Stored in quarters
	// as a byte -- 0, 1, 2, 4 -- which is exact, and 8x smaller than the double array it
	// replaces (1.24 GB -> 0.16 GB on a 3200 taxon alignment). Decode with / CONSENSUS_SCALE.
	// package visible so the vector consensus distance can size its accumulation blocks
	private byte[][][] consensus;

	// scalar unless the incubating vector module is present, see initConsensusMerge()
	private ConsensusMerge consensusMerge = new ConsensusMerge();

	// scalar unless the incubating vector module is present, see initPatternScan()
	private PatternScan patternScan = new PatternScan();

	// scalar unless the incubating vector module is present, see initConsensusDistance()
	private ConsensusDistance consensusDistance = new ConsensusDistance();

	// Incremental target distances (getTargetWeightsInteger). Every write to a consensus buffer
	// stamps it with a fresh value of consClock. diffPat[c] lists the patterns where node c's
	// consensus differs from that of diffParent[c], and is valid only while both buffers still
	// carry the stamps it was built from (diffVerP, diffVerC); otherwise it is rebuilt from the bytes.
	private long consClock = 0;
	private long[][] consVersion;
	private int[][] diffPat;
	private int[] diffLen;
	private int[] diffParent;
	private long[] diffVerP;
	private long[] diffVerC;
	private long[] targetDist;
	private int[] needStamp;
	private int needGen = 0;
	private int[] targetStack;

	// the edge weight is clamped to maxWeight and offset by minWeight, and minWeight is also
	// the offset on every target weight, so no edge and no candidate ever has weight zero
	protected double maxWeight;
	protected double minWeight;

	private boolean[] changed;
	private boolean[] changedChildren;

	/** What getFilthyNodes would have returned for each node, so one walk can do both jobs. */
	private boolean[] subtreeDirty;

	/**
	 * The tree's shape as flat arrays, refreshed once per evaluation.
	 *
	 * <p>Walking Node objects is expensive out of proportion to the work done at each node:
	 * getLeft() is children.size() followed by children.get(0), three dependent loads through
	 * an ArrayList and its backing array, and the nodes themselves are scattered across the
	 * heap. A profile of a 10000 taxon tree put 84% of the pattern walk in the walk itself
	 * rather than in anything it computed.
	 *
	 * <p>getParent() by contrast is a plain field and getNodesAsArray() hands back the node
	 * array directly, so the whole shape can be read in one linear scan and everything after
	 * that is integer indexing. The topology changes every step here, so this is rebuilt
	 * every evaluation; it is still far cheaper than descending through Node twice.
	 */
	private int[] parentOf, leftOf, rightOf, postOrder, dirtyOf, walkStack, updateOf;
	private double[] heightOf;
	private int rootNr;

	/**
	 * The clock rate, read once per evaluation. traverseStrict is the strict clock path, so
	 * the rate is the same for every branch, but it was being fetched through the branch
	 * rate model at each of the tree's nodes - twenty thousand virtual calls on a large
	 * tree, for one value.
	 */
	private double strictClockRate;

	private int[] activeIndex;
	private int[] storedActiveIndex;

	private int[] activeMutationsIndex;
	private int[] storedActiveMutationsIndex;

	public double[][] edgeMutations;

	private boolean operatorUpdated = false;

	int stateCount;
	public int patterns;
	
	public boolean isStrictClock = false;

	/**
	 * flag to indicate ascertainment correction should be applied *
	 */
	protected boolean useAscertainedSitePatterns = false;

	/**
	 * dealing with proportion of site being invariant *
	 */
	protected double proportionInvariant = 0;

	public double getProportionInvariant() {
		return proportionInvariant;
	}

	public void setProportionInvariant(double proportionInvariant) {
		this.proportionInvariant = proportionInvariant;
	}

	List<Integer> constantPattern = null;

	public List<Integer> getConstantPattern() {
		return constantPattern;
	}

	public void setConstantPattern(List<Integer> constantPattern) {
		this.constantPattern = constantPattern;
	}
	
	/**
	 * Report the fraction of patterns actually computed per node. The count walks
	 * calcForPatterns to its terminator for every updated node on every evaluation, which is
	 * a second pass over the live patterns purely for a line printed once per 1000 calls, so
	 * it is off unless someone wants the number.
	 */
	private static final boolean REPORT_RATIO = false;

	long countwith=0;
	long countwithout=0;
	
	int count=0;

	@Override
	public void initAndValidate() {
		// sanity check: alignment should have same #taxa as tree

		if (dataInput.get().getTaxonCount() != treeInput.get().getLeafNodeCount()) {
			String leaves = "?";
			if (treeInput.get() instanceof Tree) {
				leaves = String.join(", ", ((Tree) treeInput.get()).getTaxaNames());
			}
			throw new IllegalArgumentException(String.format(
					"The number of leaves in the tree (%d) does not match the number of sequences (%d). "
							+ "The tree has leaves [%s], while the data refers to taxa [%s].",
					treeInput.get().getLeafNodeCount(), dataInput.get().getTaxonCount(), leaves,
					String.join(", ", dataInput.get().getTaxaNames())));
		}

		int nodeCount = treeInput.get().getNodeCount();
		if (!(siteModelInput.get() instanceof SiteModel.Base)) {
			throw new IllegalArgumentException("siteModel input should be of type SiteModel.Base");
		}
		m_siteModel = (SiteModel.Base) siteModelInput.get();
		m_siteModel.setDataType(dataInput.get().getDataType());
		substitutionModel = m_siteModel.substModelInput.get();

		if (branchRateModelInput.get() != null) {
			branchRateModel = branchRateModelInput.get();
		} else {
			branchRateModel = new StrictClockModel();
		}
		m_branchLengths = new double[nodeCount];
		storedBranchLengths = new double[nodeCount];

		stateCount = dataInput.get().getMaxStateCount();
		patterns = dataInput.get().getPatternCount();
		likelihoodCore = createLikelihoodCore(stateCount);

		mutations = new int[2][treeInput.get().getNodeCount()][patterns];
		edgeMutations = new double[2][treeInput.get().getNodeCount()];

		calcForPatterns = new int[2][treeInput.get().getNodeCount()][patterns];
//        storedCalcForPatterns = new int[treeInput.get().getNodeCount()][patterns];

		map = new int[2][treeInput.get().getNodeCount()][patterns];
		slot = new int[2][treeInput.get().getNodeCount()][patterns];
		liveCount = new int[2][treeInput.get().getNodeCount()];
		consensus = new byte[2][treeInput.get().getNodeCount()][patterns * stateCount];
		consVersion = new long[2][treeInput.get().getNodeCount()];
		maxWeight = maxWeightInput.get();
		minWeight = minWeightInput.get();
		initConsensusMerge();
		initPatternScan();
		initConsensusDistance();
//        storeMap = new int[treeInput.get().getNodeCount()][patterns];

		activeIndex = new int[treeInput.get().getNodeCount()];
		storedActiveIndex = new int[treeInput.get().getNodeCount()];

		activeMutationsIndex = new int[treeInput.get().getNodeCount()];
		storedActiveMutationsIndex = new int[treeInput.get().getNodeCount()];

		changed = new boolean[treeInput.get().getNodeCount()];
		changedChildren = new boolean[treeInput.get().getNodeCount()];
		subtreeDirty = new boolean[treeInput.get().getNodeCount()];
		parentOf = new int[treeInput.get().getNodeCount()];
		leftOf = new int[treeInput.get().getNodeCount()];
		rightOf = new int[treeInput.get().getNodeCount()];
		postOrder = new int[treeInput.get().getNodeCount()];
		dirtyOf = new int[treeInput.get().getNodeCount()];
		walkStack = new int[treeInput.get().getNodeCount()];
		updateOf = new int[treeInput.get().getNodeCount()];
		heightOf = new double[treeInput.get().getNodeCount()];

		getLeaveMutations(treeInput.get().getRoot());

		String className = getClass().getSimpleName();

		SubtreePatternAlignment alignment = dataInput.get();

		Log.info.println(className + "(" + getID() + ") uses " + likelihoodCore.getClass().getSimpleName());
		Log.info.println("  " + alignment.toString(true));
		// print startup messages via Log.print*
		
		updateMutations();

		proportionInvariant = m_siteModel.getProportionInvariant();
		m_siteModel.setPropInvariantIsCategory(false);
		if (proportionInvariant > 0) {
			calcConstantPatternIndices(patterns, stateCount);
		}

		initCore();

		patternLogLikelihoods = new double[patterns];
		slotLogLikelihoods = new double[patterns + stateCount];
		m_fRootPartials = new double[patterns * stateCount];
		matrixSize = (stateCount + 1) * (stateCount + 1);
		probabilities = new double[(stateCount + 1) * (stateCount + 1)];
		Arrays.fill(probabilities, 1.0);

		if (dataInput.get().isAscertained) {
			useAscertainedSitePatterns = true;
		}
		
		if (branchRateModel instanceof StrictClockModel) {
			isStrictClock = true;
		}
	}

	protected SubtreePatternLikelihoodCore createLikelihoodCore(int stateCount) {
		if (stateCount == 4) {
			SubtreePatternLikelihoodCore4 vec = vectorCore();
			return vec != null ? vec : new SubtreePatternLikelihoodCore4();
		} else {
			throw new IllegalArgumentException("Only stateCount=4 is supported at the moment");
//			return new SubtreePatternLikelihoodCore(stateCount);
		}
	}

	/**
	 * Determine indices of m_fRootProbabilities that need to be≠ updates≠ // due to
	 * sites being invariant. If none of the sites are invariant, // the 'site
	 * invariant' category does not contribute anything to the // root probability.
	 * If the site IS invariant for a certain character, // taking ambiguities in
	 * account, there is a contribution of 1 from // the 'site invariant' category.
	 */
	protected void calcConstantPatternIndices(final int patterns, final int stateCount) {
		constantPattern = new ArrayList<>();
		for (int i = 0; i < patterns; i++) {
			final int[] pattern = dataInput.get().getPattern(i);
			final boolean[] isInvariant = new boolean[stateCount];
			Arrays.fill(isInvariant, true);
			for (final int state : pattern) {
				final boolean[] isStateSet = dataInput.get().getStateSet(state);
				if (m_useAmbiguities.get() || !dataInput.get().getDataType().isAmbiguousCode(state)) {
					for (int k = 0; k < stateCount; k++) {
						isInvariant[k] &= isStateSet[k];
					}
				}
			}
			for (int k = 0; k < stateCount; k++) {
				if (isInvariant[k]) {
					constantPattern.add(i * stateCount + k);
				}
			}
		}
	}

	protected void initCore() {
		final int nodeCount = treeInput.get().getNodeCount();
		likelihoodCore.initialize(nodeCount, dataInput.get().getPatternCount(), m_siteModel.getCategoryCount(), true,
				m_useAmbiguities.get());

		final int extNodeCount = nodeCount / 2 + 1;
		final int intNodeCount = nodeCount / 2;

		if (m_useAmbiguities.get() || m_useTipLikelihoods.get()) {
			setPartials(treeInput.get().getRoot(), dataInput.get().getPatternCount());
			throw new UnsupportedOperationException("Ambiguities and tip likelihoods not supported");
		} else {
			setStates(treeInput.get().getRoot(), dataInput.get().getPatternCount());
		}
		hasDirt = Tree.IS_FILTHY;
		for (int i = 0; i < intNodeCount; i++) {
			likelihoodCore.createNodePartials(extNodeCount + i);
		}
		for (int i = 0; i < nodeCount; i++) {
			likelihoodCore.createEdgePartials(i);
		}
	}

	/**
	 * This method samples the sequences based on the tree and site model.
	 */
	@Override
	public void sample(State state, Random random) {
		throw new UnsupportedOperationException("Can't sample a fixed alignment!");
	}

	/**
	 * set leaf states in likelihood core *
	 */
	protected void setStates(Node node, int patternCount) {
		if (node.isLeaf()) {
			int[] states = new int[dataInput.get().getMaxStateCount()];
			for (int i = 0; i < dataInput.get().getMaxStateCount(); i++) {
				states[i] = i;
			}
			likelihoodCore.setNodeStates(node.getNr(), states);
		} else {
			setStates(node.getLeft(), patternCount);
			setStates(node.getRight(), patternCount);
		}
	}

	/**
	 *
	 * @param taxon the taxon name as a string
	 * @param data  the alignment
	 * @return the taxon index of the given taxon name for accessing its sequence
	 *         data in the given alignment, or -1 if the taxon is not in the
	 *         alignment.
	 */
	private int getTaxonIndex(String taxon, SubtreePatternAlignment data) {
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

	/**
	 * set leaf partials in likelihood core *
	 */
	protected void setPartials(Node node, int patternCount) {
		if (node.isLeaf()) {
			SubtreePatternAlignment data = dataInput.get();
			int states = data.getDataType().getStateCount();
			double[] partials = new double[patternCount * states];
			int k = 0;
			int taxonIndex = getTaxonIndex(node.getID(), data);
			for (int patternIndex_ = 0; patternIndex_ < patternCount; patternIndex_++) {
				double[] tipLikelihoods = data.getTipLikelihoods(taxonIndex, patternIndex_);
				if (tipLikelihoods != null) {
					for (int state = 0; state < states; state++) {
						partials[k++] = tipLikelihoods[state];
					}
				} else {
					int stateCount = data.getPattern(taxonIndex, patternIndex_);
					boolean[] stateSet = data.getStateSet(stateCount);
					for (int state = 0; state < states; state++) {
						partials[k++] = (stateSet[state] ? 1.0 : 0.0);
					}
				}
			}
			likelihoodCore.setNodePartials(node.getNr(), partials);

		} else {
			setPartials(node.getLeft(), patternCount);
			setPartials(node.getRight(), patternCount);
		}
	}

	// for testing
	public double[] getRootPartials() {
		return m_fRootPartials.clone();
	}

	/**
	 * Calculate the log likelihood of the current state.
	 *
	 * @return the log likelihood.
	 */
	double m_fScale = 1.01;
	int m_nScale = 0;
	int X = 100;

	double ratio = 0;
	int nrratio = 0;
	int nrratio2 = 0;
	double totrati=0;
	
	public void updateMutations() {
		Arrays.fill(changed, true);
		Arrays.fill(changedChildren, true);
		getMutations(treeInput.get().getRoot());
	}

	@Override
	public double calculateLogP() {
		final TreeInterface tree = treeInput.get();

		if (!operatorUpdated) {
			// when the operator took the updateByOperator path it already refreshed these,
			// so doing it again here was scanning every node twice per evaluation
			refreshTopology(tree);
			Arrays.fill(changed, false);
			Arrays.fill(changedChildren, false);
			markAndGetMutationsFlat();
		}

		operatorUpdated = false;
		ratio=0;
		nrratio=0;
		
		

		try {
			if (isStrictClock) {
				strictClockRate = branchRateModel.getRateForBranch(tree.getRoot());
				if (traverseStrictFlat(tree.getNodesAsArray()) != Tree.IS_CLEAN)
                    calcLogP();
			} else {
				if (traverse(tree.getRoot()) != Tree.IS_CLEAN)
					calcLogP();
            }
		} catch (ArithmeticException e) {
			return Double.NEGATIVE_INFINITY;
		}
		
		if (REPORT_RATIO && count % 1000 == 0) {
			System.out.println("Ratio: " + countwith / (0.0 + countwithout));
			countwith = 0;
			countwithout = 0;
		}
		
		count++;
		
		
//		totrati+=(ratio/nrratio)/calcForPatterns[0][0].length;
//		nrratio2++;
//		System.out.println("Ratio: " + totrati/nrratio2 + " " + (ratio/nrratio)/calcForPatterns[0][0].length);

		m_nScale++;
		if (logP > 0 || (likelihoodCore.getUseScaling() && m_nScale > X)) {
//            System.err.println("Switch off scaling");
//            m_likelihoodCore.setUseScaling(1.0);
//            m_likelihoodCore.unstore();
//            m_nHasDirt = Tree.IS_FILTHY;
//            X *= 2;
//            traverse(tree.getRoot());
//            calcLogP();
//            return logP;
			throw new RuntimeException("LogP is positive, scaling is needed but not implementes");
		} else if (logP == Double.NEGATIVE_INFINITY && m_fScale < 10 && !scaling.get().equals(Scaling.none)) { // &&
																												// !m_likelihoodCore.getUseScaling())
																												// {
			m_nScale = 0;
			m_fScale *= 1.01;
			Log.warning.println("Turning on scaling to prevent numeric instability " + m_fScale);
			likelihoodCore.setUseScaling(m_fScale);
			likelihoodCore.unstore();
			hasDirt = Tree.IS_FILTHY;
			traverse(tree.getRoot());
			calcLogP();
			return logP;
		}
		return logP;
	}

	protected void calcLogP() {
		logP = 0.0;
		final SubtreePatternAlignment data = dataInput.get();
		final int patternCount = data.getPatternCount();
		// each pattern reads the root slot it resolved to; many patterns share a slot
		for (int i = 0; i < patternCount; i++) {
			patternLogLikelihoods[i] = slotLogLikelihoods[rootSlotMap[i]];
		}
		if (useAscertainedSitePatterns) {
			final double ascertainmentCorrection = data.getAscertainmentCorrection(patternLogLikelihoods);
			for (int i = 0; i < patternCount; i++) {
				logP += (patternLogLikelihoods[i] - ascertainmentCorrection) * data.getPatternWeight(i);
			}
		} else {
			for (int i = 0; i < patternCount; i++) {
				logP += patternLogLikelihoods[i] * data.getPatternWeight(i);
			}
		}
	}

	/* Assumes there IS a branch rate model as opposed to traverse() */
	protected int traverse(final Node node) {

		int update = (node.isDirty() | hasDirt);

		int nodeIndex = node.getNr();

		double branchRate = branchRateModel.getRateForBranch(node);
		double branchTime = node.getLength() * branchRate;

		// First update the transition probability matrix(ices) for this branch
		// if (!node.isRoot() && (update != Tree.IS_CLEAN || branchTime !=
		// m_StoredBranchLengths[nodeIndex])) {
		if (!node.isRoot() && (update != Tree.IS_CLEAN || branchTime != m_branchLengths[nodeIndex])) {
			m_branchLengths[nodeIndex] = branchTime;
			final Node parent = node.getParent();
			likelihoodCore.setNodeMatrixForUpdate(nodeIndex);
			for (int i = 0; i < m_siteModel.getCategoryCount(); i++) {
				final double jointBranchRate = m_siteModel.getRateForCategory(i, node) * branchRate;
				substitutionModel.getTransitionProbabilities(node, parent.getHeight(), node.getHeight(),
						jointBranchRate, probabilities);
				// System.out.println(node.getNr() + " " + Arrays.toString(m_fProbabilities));
				likelihoodCore.setNodeMatrix(nodeIndex, i, probabilities);
			}
			update |= Tree.IS_DIRTY;
		}

		// If the node is internal, update the partial likelihoods.
		if (!node.isLeaf()) {

			// Traverse down the two child nodes
			Node child1 = node.getLeft(); // Two children
			int update1 = traverse(child1);

			Node child2 = node.getRight();
			int update2 = traverse(child2);

			// If either child node was updated then update this node too
			if (update1 != Tree.IS_CLEAN || update2 != Tree.IS_CLEAN) {

				final int childNum1 = child1.getNr();
				final int childNum2 = child2.getNr();

				likelihoodCore.setNodePartialsForUpdate(nodeIndex);
				update |= (update1 | update2);
				if (update >= Tree.IS_FILTHY) {
					likelihoodCore.setNodeStatesForUpdate(nodeIndex);
				}
				if (update1 != Tree.IS_CLEAN) {
					likelihoodCore.setEdgeForUpdate(childNum1);
				}
				if (update2 != Tree.IS_CLEAN) {
					likelihoodCore.setEdgeForUpdate(childNum2);
				}
				
				if (m_siteModel.integrateAcrossCategories()) {
					try {
						likelihoodCore.calculatePartials(childNum1, childNum2, nodeIndex,
								mutations[activeMutationsIndex[childNum1]][childNum1],
								mutations[activeMutationsIndex[childNum2]][childNum2],
								liveCount[activeIndex[childNum1]][childNum1],
								liveCount[activeIndex[childNum2]][childNum2],
								liveCount[activeIndex[nodeIndex]][nodeIndex],
								update1 != Tree.IS_CLEAN, update2 != Tree.IS_CLEAN);
						
						if (REPORT_RATIO) {
							countwithout += calcForPatterns[0][0].length;
							countwith += 4;
							int[] forPatterns = calcForPatterns[activeIndex[nodeIndex]][nodeIndex];
							for (int i = 0; i < forPatterns.length; i++) {
								if (forPatterns[i] == -1)
									break;
								countwith++;
							}
						}
						
					} catch (Exception e) {
						System.out.println(e.getMessage());
						System.out.println(childNum1 + " " + childNum2 + " " + nodeIndex);
						System.exit(0);
					}
				} else {
					throw new RuntimeException("Error TreeLikelihood 201: Site categories not supported");
					// m_pLikelihoodCore->calculatePartials(childNum1, childNum2, nodeNum,
					// siteCategories);
				}

				if (node.isRoot()) {
					// No parent this is the root of the beast.tree -
					// calculate the pattern likelihoods

					// Only the root's own slots carry distinct values: every other pattern
					// resolved to one of them on the way up. So the integration and the logs
					// run over stateCount + liveCount slots, not over all patterns.
					final int rootSlots = stateCount + liveCount[activeIndex[nodeIndex]][nodeIndex];
					final double[] proportions = m_siteModel.getCategoryProportions(node);
					likelihoodCore.integratePartials(node.getNr(), proportions, m_fRootPartials, rootSlots);

					if (constantPattern != null) { // && !SiteModel.g_bUseOriginal) {
						throw new UnsupportedOperationException(
								"proportionInvariant is not supported here: the "
								+ "correction is per pattern, but patterns share root slots here");
					}

					double[] rootFrequencies = substitutionModel.getFrequencies();
					if (rootFrequenciesInput.get() != null) {
						rootFrequencies = rootFrequenciesInput.get().getFreqs();
					}
					likelihoodCore.calculateLogLikelihoods(m_fRootPartials, rootFrequencies,
							slotLogLikelihoods, rootSlots);
					rootSlotMap = slot[activeIndex[nodeIndex]][nodeIndex];
				}

			}
		}
		return update;
	}
	
	/**
	 * The strict clock traversal, over the flat topology arrays.
	 *
	 * <p>Nothing here descends through Node: the shape, the heights and the per-node dirty
	 * flags all come from the linear scan in refreshTopology, and a Node is dereferenced
	 * only where a transition matrix actually has to be rebuilt, or at the root. Children
	 * precede parents in postOrder, so a node's two child results are already in updateOf
	 * by the time it is reached.
	 */
	protected int traverseStrictFlat(final Node[] nodes) {
		final double branchRate = strictClockRate;

		for (int k = 0; k < postOrder.length; k++) {
			final int nodeIndex = postOrder[k];
			final int parent = parentOf[nodeIndex];
			int update = (dirtyOf[nodeIndex] | hasDirt);

			if (parent >= 0) {
				final double branchTime = (heightOf[parent] - heightOf[nodeIndex]) * branchRate;
				if (update != Tree.IS_CLEAN || branchTime != m_branchLengths[nodeIndex]) {
					update = updateMatrix(nodes[nodeIndex], nodeIndex, branchRate, branchTime, update);
				}
			}

			final int childNum1 = leftOf[nodeIndex];
			if (childNum1 >= 0) {
				final int childNum2 = rightOf[nodeIndex];
				final int update1 = updateOf[childNum1];
				final int update2 = updateOf[childNum2];

				if (update1 != Tree.IS_CLEAN || update2 != Tree.IS_CLEAN) {
					likelihoodCore.setNodePartialsForUpdate(nodeIndex);
					update |= (update1 | update2);
					if (update >= Tree.IS_FILTHY) {
						likelihoodCore.setNodeStatesForUpdate(nodeIndex);
					}
					if (update1 != Tree.IS_CLEAN) {
						likelihoodCore.setEdgeForUpdate(childNum1);
					}
					if (update2 != Tree.IS_CLEAN) {
						likelihoodCore.setEdgeForUpdate(childNum2);
					}

					if (!m_siteModel.integrateAcrossCategories()) {
						throw new RuntimeException("Error TreeLikelihood 201: Site categories not supported");
					}
					likelihoodCore.calculatePartials(childNum1, childNum2, nodeIndex,
							mutations[activeMutationsIndex[childNum1]][childNum1],
							mutations[activeMutationsIndex[childNum2]][childNum2],
							liveCount[activeIndex[childNum1]][childNum1],
							liveCount[activeIndex[childNum2]][childNum2],
							liveCount[activeIndex[nodeIndex]][nodeIndex],
							update1 != Tree.IS_CLEAN, update2 != Tree.IS_CLEAN);

					if (parent < 0) { // the root: turn the partials into pattern log likelihoods
						final int rootSlots = stateCount + liveCount[activeIndex[nodeIndex]][nodeIndex];
						final double[] proportions = m_siteModel.getCategoryProportions(nodes[nodeIndex]);
						likelihoodCore.integratePartials(nodeIndex, proportions, m_fRootPartials, rootSlots);

						if (constantPattern != null) {
							throw new UnsupportedOperationException(
									"proportionInvariant is not supported here: the "
									+ "correction is per pattern, but patterns share root slots here");
						}

						double[] rootFrequencies = substitutionModel.getFrequencies();
						if (rootFrequenciesInput.get() != null) {
							rootFrequencies = rootFrequenciesInput.get().getFreqs();
						}
						likelihoodCore.calculateLogLikelihoods(m_fRootPartials, rootFrequencies,
								slotLogLikelihoods, rootSlots);
						rootSlotMap = slot[activeIndex[nodeIndex]][nodeIndex];
					}
				}
			}
			updateOf[nodeIndex] = update;
		}
		return updateOf[rootNr];
	}

	protected int traverseStrict(final Node node) {

		int update = (node.isDirty() | hasDirt);

		int nodeIndex = node.getNr();


		double branchRate = strictClockRate;
		double branchTime = node.getLength() * branchRate;

		// First update the transition probability matrix(ices) for this branch
		// if (!node.isRoot() && (update != Tree.IS_CLEAN || branchTime !=
		// m_StoredBranchLengths[nodeIndex])) {
		if (!node.isRoot() && (update != Tree.IS_CLEAN || branchTime != m_branchLengths[nodeIndex])) {
			update = updateMatrix(node, nodeIndex, branchRate, branchTime, update);
		}


		// If the node is internal, update the partial likelihoods.
		if (!node.isLeaf()) {

			// Traverse down the two child nodes
			Node child1 = node.getLeft(); // Two children
			int update1 = traverseStrict(child1);

			Node child2 = node.getRight();
			int update2 = traverseStrict(child2);

			// If either child node was updated then update this node too
			if (update1 != Tree.IS_CLEAN || update2 != Tree.IS_CLEAN) {

				final int childNum1 = child1.getNr();
				final int childNum2 = child2.getNr();

				likelihoodCore.setNodePartialsForUpdate(nodeIndex);
				update |= (update1 | update2);
				if (update >= Tree.IS_FILTHY) {
					likelihoodCore.setNodeStatesForUpdate(nodeIndex);
				}
				if (update1 != Tree.IS_CLEAN) {
					likelihoodCore.setEdgeForUpdate(childNum1);
				}
				if (update2 != Tree.IS_CLEAN) {
					likelihoodCore.setEdgeForUpdate(childNum2);
				}
				
				if (m_siteModel.integrateAcrossCategories()) {
					try {
						likelihoodCore.calculatePartials(childNum1, childNum2, nodeIndex,
								mutations[activeMutationsIndex[childNum1]][childNum1],
								mutations[activeMutationsIndex[childNum2]][childNum2],
								liveCount[activeIndex[childNum1]][childNum1],
								liveCount[activeIndex[childNum2]][childNum2],
								liveCount[activeIndex[nodeIndex]][nodeIndex],
								update1 != Tree.IS_CLEAN, update2 != Tree.IS_CLEAN);
						
						if (REPORT_RATIO) {
							countwithout += calcForPatterns[0][0].length;
							countwith += 4;
							int[] forPatterns = calcForPatterns[activeIndex[nodeIndex]][nodeIndex];
							for (int i = 0; i < forPatterns.length; i++) {
								if (forPatterns[i] == -1)
									break;
								countwith++;
							}
						}
						
					} catch (Exception e) {
						System.out.println(e.getMessage());
						System.out.println(childNum1 + " " + childNum2 + " " + nodeIndex);
						System.exit(0);
					}
				} else {
					throw new RuntimeException("Error TreeLikelihood 201: Site categories not supported");
					// m_pLikelihoodCore->calculatePartials(childNum1, childNum2, nodeNum,
					// siteCategories);
				}

				if (node.isRoot()) {
					// No parent this is the root of the beast.tree -
					// calculate the pattern likelihoods

					// Only the root's own slots carry distinct values: every other pattern
					// resolved to one of them on the way up. So the integration and the logs
					// run over stateCount + liveCount slots, not over all patterns.
					final int rootSlots = stateCount + liveCount[activeIndex[nodeIndex]][nodeIndex];
					final double[] proportions = m_siteModel.getCategoryProportions(node);
					likelihoodCore.integratePartials(node.getNr(), proportions, m_fRootPartials, rootSlots);

					if (constantPattern != null) { // && !SiteModel.g_bUseOriginal) {
						throw new UnsupportedOperationException(
								"proportionInvariant is not supported here: the "
								+ "correction is per pattern, but patterns share root slots here");
					}

					double[] rootFrequencies = substitutionModel.getFrequencies();
					if (rootFrequenciesInput.get() != null) {
						rootFrequencies = rootFrequenciesInput.get().getFreqs();
					}
					likelihoodCore.calculateLogLikelihoods(m_fRootPartials, rootFrequencies,
							slotLogLikelihoods, rootSlots);
					rootSlotMap = slot[activeIndex[nodeIndex]][nodeIndex];
				}

			}
		}
		return update;
	}

	private int updateMatrix(Node node, int nodeIndex, double branchRate, double branchTime, int update) {
		m_branchLengths[nodeIndex] = branchTime;
		final Node parent = node.getParent();
		likelihoodCore.setNodeMatrixForUpdate(nodeIndex);
		for (int i = 0; i < m_siteModel.getCategoryCount(); i++) {
			final double jointBranchRate = m_siteModel.getRateForCategory(i, node) * branchRate;
			substitutionModel.getTransitionProbabilities(node, parent.getHeight(), node.getHeight(),
					jointBranchRate, probabilities);
			likelihoodCore.setNodeMatrix(nodeIndex, i, probabilities);
		}
		update |= Tree.IS_DIRTY;
		return update;
	}

	public void updateByOperator() {
		operatorUpdated = true;
		Arrays.fill(changed, false);
		Arrays.fill(changedChildren, false);
		refreshTopology(treeInput.get());
		markAndGetMutationsFlat();
	}

	public void updateByOperatorWithoutNode(int ignore, List<Integer> nodes) {
		Arrays.fill(changed, false);
		Arrays.fill(changedChildren, false);
		for (Integer nodeNo : nodes) {
			changed[nodeNo] = true;
		}
		getConsensusWithoutNode(treeInput.get().getRoot(), ignore);
	}

	public void fakeUpdateByOperator() {
		operatorUpdated = true;
	}

	/*
	 * return copy of pattern log likelihoods for each of the patterns in the
	 * alignment
	 */
	public double[] getPatternLogLikelihoods() {
		return patternLogLikelihoods.clone();
	}

	private boolean getFilthyNodes(Node node) {
		// compute the number of patterns for each node.
		if (node.isLeaf()) {
			return false;
		} else {
			boolean left = getFilthyNodes(node.getLeft());
			boolean right = getFilthyNodes(node.getRight());
			if (left || right || node.isDirty() > 1) {
				changed[node.getNr()] = true;
				if (node.isDirty() == 3) {
					return false;
				} 
			}
		}
		return changed[node.getNr()];
	}

	/** CalculationNode methods **/

	private void getLeaveMutations(Node n) {
		if (n.isLeaf()) {
			int[] patterns = new int[dataInput.get().getPatternCount()];
			for (int i = 0; i < dataInput.get().getPatternCount(); i++) {
				patterns[i] = dataInput.get().getPattern(n.getNr(), i);
				if (patterns[i] > 3) {
					for (int j = 0; j < dataInput.get().getMaxStateCount(); j++) {
						consensus[0][n.getNr()][i * stateCount + j] = (byte) (CONSENSUS_SCALE / dataInput.get().getMaxStateCount());
					}
					patterns[i] = -2;
				}else {				
					consensus[0][n.getNr()][i * stateCount + patterns[i]] = CONSENSUS_SCALE;
				}
				
				
			}
			calcForPatterns[0][n.getNr()] = new int[dataInput.get().getPatternCount()];
			calcForPatterns[0][n.getNr()][0] = -1;

			System.arraycopy(patterns, 0, map[0][n.getNr()], 0, patterns.length);
			// at a leaf every pattern is already resolved: its slot is its state, or -2
			System.arraycopy(patterns, 0, slot[0][n.getNr()], 0, patterns.length);
			liveCount[0][n.getNr()] = 0;
		} else {
			getLeaveMutations(n.getLeft());
			getLeaveMutations(n.getRight());
		}
	}

	/**
	 * Read the tree's shape into {@link #parentOf} and friends with one linear scan, and
	 * lay out a visiting order in which children always precede their parent.
	 *
	 * <p>Children are recovered from the parent links rather than read through getLeft and
	 * getRight, so which child lands in leftOf may be the other way round from the Node API.
	 * Nothing downstream cares: the liveness test is symmetric in the two children, and each
	 * child's mutations and slot arrays are its own, keyed by node number rather than side.
	 */
	private void refreshTopology(TreeInterface tree) {
		final Node[] nodes = tree.getNodesAsArray();
		final int n = nodes.length;
		for (int i = 0; i < n; i++) {
			final Node node = nodes[i];
			final Node p = node.getParent();
			parentOf[i] = p == null ? -1 : p.getNr();
			dirtyOf[i] = node.isDirty();
			heightOf[i] = node.getHeight();
			leftOf[i] = -1;
			rightOf[i] = -1;
			if (p == null) {
				rootNr = i;
			}
		}
		for (int i = 0; i < n; i++) {
			final int p = parentOf[i];
			if (p >= 0) {
				if (leftOf[p] < 0) {
					leftOf[p] = i;
				} else {
					rightOf[p] = i;
				}
			}
		}
		// fill from the back, so popping a node before pushing its children leaves the
		// array with every child ahead of its parent
		int sp = 0;
		int k = n;
		walkStack[sp++] = rootNr;
		while (sp > 0) {
			final int nr = walkStack[--sp];
			postOrder[--k] = nr;
			final int l = leftOf[nr];
			final int r = rightOf[nr];
			if (l >= 0) {
				walkStack[sp++] = l;
			}
			if (r >= 0) {
				walkStack[sp++] = r;
			}
		}
	}

	/** The fused dirty-marking and pattern update, over the flat arrays. */
	private void markAndGetMutationsFlat() {
		for (int k = 0; k < postOrder.length; k++) {
			final int nr = postOrder[k];
			final int l = leftOf[nr];
			if (l < 0) { // a tip resolves everything, so nothing propagates from it
				subtreeDirty[nr] = false;
				continue;
			}
			final int r = rightOf[nr];

			boolean propagate = false;
			if (subtreeDirty[l] || subtreeDirty[r] || dirtyOf[nr] > 1) {
				changed[nr] = true;
				propagate = dirtyOf[nr] != 3;
			}
			subtreeDirty[nr] = propagate;

			if (changed[nr]) {
				updateNodePatterns(nr, l, r, map[activeIndex[l]][l], map[activeIndex[r]][r]);
			}
		}
	}


	public int[] getMutations(Node n) {
		if (n.isLeaf()) {
			// the active index for leaves is always 0, could be changed to make the arrays
			// shorter
			return map[0][n.getNr()];
		} else {
			if (changed[n.getNr()]) {
				updateNodePatterns(n.getNr(), n.getLeft().getNr(), n.getRight().getNr(),
						getMutations(n.getLeft()), getMutations(n.getRight()));
			} else {
				getMutations(n.getLeft());
				getMutations(n.getRight());
			}
			return map[activeIndex[n.getNr()]][n.getNr()];
		}
	}

	/** The work done at a node whose subtree changed, shared by both walks. */
	private void updateNodePatterns(int nr, int leftNr, int rightNr, int[] left, int[] right) {
			// set this node index to the active index
			activeIndex[nr] = 1 - activeIndex[nr];
			activeMutationsIndex[leftNr] = 1 - activeMutationsIndex[leftNr];
			activeMutationsIndex[rightNr] = 1 - activeMutationsIndex[rightNr];

			int activeInd = activeIndex[nr];
			int activeIndLeft = activeIndex[leftNr];
			int activeIndRight = activeIndex[rightNr];
			consensusMerge.merge(consensus[activeIndLeft][leftNr],
					consensus[activeIndRight][rightNr],
					consensus[activeInd][nr], consensus[0][0].length, CONSENSUS_SCALE);
			consVersion[activeInd][nr] = ++consClock;

			// a pattern resolved the same way in both children keeps the child's answer,
			// so both the decision array and the slot array start as copies of the left
			System.arraycopy(left, 0, map[activeInd][nr], 0, left.length);
			System.arraycopy(slot[activeIndLeft][leftNr], 0, slot[activeInd][nr], 0, left.length);

			// Reuse the slot's array rather than allocating one per node per evaluation.
			// updatePatterns fills it from the front and terminates with -1, and nothing
			// reads past the terminator, so whatever is left over does not matter. The
			// two slots are separate arrays, so the stored state is untouched.
			int[] forPatterns = calcForPatterns[activeInd][nr];
			if (forPatterns == null || forPatterns.length < dataInput.get().getPatternCount()) {
				forPatterns = new int[dataInput.get().getPatternCount()];
				calcForPatterns[activeInd][nr] = forPatterns;
			}

			liveCount[activeInd][nr] = updatePatterns(left, right,
					slot[activeIndLeft][leftNr], slot[activeIndRight][rightNr],
					mutations[activeMutationsIndex[leftNr]][leftNr],
					mutations[activeMutationsIndex[rightNr]][rightNr],
					forPatterns, map[activeInd][nr], slot[activeInd][nr],
					leftNr, rightNr, nr);
	}

	public void getConsensusWithoutNode(Node n, int ignore) {
		if (n.isLeaf()) {
			return;
		} else {
			if (changed[n.getNr()]) {

				// set this node index to the active index
				activeIndex[n.getNr()] = 1 - activeIndex[n.getNr()];

				int activeInd = activeIndex[n.getNr()];
				int activeIndLeft = activeIndex[n.getLeft().getNr()];
				int activeIndRight = activeIndex[n.getRight().getNr()];
				
				if (n.getLeft().getNr() != ignore && n.getRight().getNr() != ignore) {
					consensusMerge.merge(consensus[activeIndLeft][n.getLeft().getNr()],
							consensus[activeIndRight][n.getRight().getNr()],
							consensus[activeInd][n.getNr()], consensus[0][0].length, CONSENSUS_SCALE);
				} else if (n.getLeft().getNr() == ignore) {
					System.arraycopy(consensus[activeIndRight][n.getRight().getNr()], 0,
							consensus[activeInd][n.getNr()], 0, consensus[0][0].length); // cop
				} else if (n.getRight().getNr() == ignore) {
					System.arraycopy(consensus[activeIndLeft][n.getLeft().getNr()], 0, consensus[activeInd][n.getNr()],
							0, consensus[0][0].length);
				}
				consVersion[activeInd][n.getNr()] = ++consClock;
			}
			getConsensusWithoutNode(n.getLeft(), ignore);
			getConsensusWithoutNode(n.getRight(), ignore);
			return;
		}
	}

	/**
	 * Decide which patterns are still live at this node, hand each one a dense slot, and
	 * record for every live pattern which slot of each child it should be read from.
	 *
	 * @return the number of live patterns, so the node's arrays can be sized to it
	 */
	private int updatePatterns(int[] left, int[] right, int[] leftSlot, int[] rightSlot,
			int[] mutations_left, int[] mutations_right, int[] pattern,
			int[] map, int[] slot, int nodeLeft, int nodeRight, int node) {

		// get the number of leaves below left and right
		double sumleft = 0;
		double sumright = 0;
		// accumulated in quarters so the inner loop stays integer
		long diffLeft = 0;
		long diffRight = 0;

		// Resolve the three consensus arrays once. Written inline they are re-read on every
		// byte, and the JIT cannot hoist them: activeIndex is an int[], and this loop writes
		// to pattern, map and mutations_left/right, which are also int[], so it has to assume
		// those writes might alias activeIndex and reload the whole chain each time.
		final byte[] parentCons = consensus[activeIndex[node]][node];
		final byte[] leftCons = consensus[activeIndex[nodeLeft]][nodeLeft];
		final byte[] rightCons = consensus[activeIndex[nodeRight]][nodeRight];
		final int states = stateCount;
		final int patterns = left.length;

		// Which patterns survive is two integer comparisons each and runs over the whole
		// axis, so it is vectorised; everything after it touches only the survivors, so it
		// stays scalar. Writing the indices into pattern[] directly means the second pass
		// reads them back in order with no extra array.
		final int c = patternScan.select(left, right, pattern, patterns);

		for (int k = 0; k < c; k++) {
			final int i = pattern[k];
			mutations_left[k] = leftSlot[i];
			mutations_right[k] = rightSlot[i];
			slot[i] = states + k;
			// in the both-children-live case map[i] was already -1 from the copy, so this
			// is unconditional rather than split across the two branches it used to be
			map[i] = -1;

			final int base = i * states;
			for (int j = 0; j < states; j++) {
				final int parent = parentCons[base + j];
				if (parent > 0) {
					// differences stay in quarters and are scaled back once, below
					diffLeft += Math.abs(parent - leftCons[base + j]);
					diffRight += Math.abs(parent - rightCons[base + j]);
				}
			}
		}
		pattern[c] = -1;
		sumleft += diffLeft / (double) CONSENSUS_SCALE;
		sumright += diffRight / (double) CONSENSUS_SCALE;
		edgeMutations[activeMutationsIndex[nodeLeft]][nodeLeft] = sumleft / 2;
		edgeMutations[activeMutationsIndex[nodeRight]][nodeRight] = sumright / 2;
		return c;
	}

	
	/**
	 * check state for changed variables and update temp results if necessary *
	 */
	@Override
	protected boolean requiresRecalculation() {
		hasDirt = Tree.IS_CLEAN;

		if (dataInput.get().isDirtyCalculation()) {
			hasDirt = Tree.IS_FILTHY;
			return true;
		}
		if (m_siteModel.isDirtyCalculation()) {
			hasDirt = Tree.IS_DIRTY;
			return true;
		}
		if (branchRateModel != null && branchRateModel.isDirtyCalculation()) {
//			hasDirt = Tree.IS_DIRTY;
			return true;
		}
		if (rootFrequenciesInput.get() != null && rootFrequenciesInput.get().isDirtyCalculation()) {
			hasDirt = Tree.IS_DIRTY;
			return true;
		}
		return treeInput.get().somethingIsDirty();
	}

	@Override
	public void store() {
//    	System.err.println("store ");
		super.store();
		if (!operatorUpdated) { // avoid storing again if the operator has already done it
			if (likelihoodCore != null) {
				likelihoodCore.store();
			}
			System.arraycopy(m_branchLengths, 0, storedBranchLengths, 0, m_branchLengths.length);
			System.arraycopy(activeIndex, 0, storedActiveIndex, 0, activeIndex.length);
			System.arraycopy(activeMutationsIndex, 0, storedActiveMutationsIndex, 0, activeMutationsIndex.length);
		}
	}

	public void prestore() {
//		System.out.println("prestore ");
		if (likelihoodCore != null) {
			likelihoodCore.store();
		}
		System.arraycopy(m_branchLengths, 0, storedBranchLengths, 0, m_branchLengths.length);
		System.arraycopy(activeIndex, 0, storedActiveIndex, 0, activeIndex.length);
		System.arraycopy(activeMutationsIndex, 0, storedActiveMutationsIndex, 0, activeMutationsIndex.length);
	}

	public void reset() {
		// undoes any previous calculation
		System.arraycopy(storedActiveIndex, 0, activeIndex, 0, activeIndex.length);
		System.arraycopy(storedActiveMutationsIndex, 0, activeMutationsIndex, 0, activeMutationsIndex.length);
		// ...and the pending update with it. reset() is called when a proposal bails out with
		// -infinity, which MCMC answers with state.restore() but NOT restoreCalculationNodes()
		// (gated on !requiresStateInitialisation(), which defaults to true), so calculateLogP()
		// never runs and never clears this. Left true it makes the NEXT proposal skip both its
		// store() snapshot and its refreshTopology()/markAndGetMutationsFlat(), evaluating a new
		// tree against the layout built for the previous one.
		operatorUpdated = false;
	}

	/**
	 * Scratch copies for {@link #beginScratch()}/{@link #endScratch()}, kept separate from the
	 * store()/restore() snapshot so a pruned weight pass cannot clobber it. Without these the
	 * defaults in EdgeWeights fall back to prestore()/reset(), which share storedActiveIndex: an
	 * operator that runs two pruned passes (TargetedWilsonBalding does) then snapshots its own
	 * scratch state, and activeIndex is left pointing at a buffer whose liveCount, slot and map
	 * were never refreshed while mutations[] is current. The next likelihood evaluation reads a
	 * child slot past the end of that child's edge buffer.
	 */
	private int[] scratchActiveIndex;
	private int[] scratchActiveMutationsIndex;

	@Override
	public void beginScratch() {
		if (scratchActiveIndex == null || scratchActiveIndex.length != activeIndex.length) {
			scratchActiveIndex = new int[activeIndex.length];
			scratchActiveMutationsIndex = new int[activeMutationsIndex.length];
		}
		System.arraycopy(activeIndex, 0, scratchActiveIndex, 0, activeIndex.length);
		System.arraycopy(activeMutationsIndex, 0, scratchActiveMutationsIndex, 0, activeMutationsIndex.length);
	}

	@Override
	public void endScratch() {
		System.arraycopy(scratchActiveIndex, 0, activeIndex, 0, activeIndex.length);
		System.arraycopy(scratchActiveMutationsIndex, 0, activeMutationsIndex, 0, activeMutationsIndex.length);
	}

	public void unstore() {
	}

	@Override
	public void restore() {
		if (likelihoodCore != null) {
			likelihoodCore.restore();
		}

		super.restore();

		double[] tmp = m_branchLengths;
		m_branchLengths = storedBranchLengths;
		storedBranchLengths = tmp;
		System.arraycopy(storedActiveIndex, 0, activeIndex, 0, activeIndex.length);
		System.arraycopy(storedActiveMutationsIndex, 0, activeMutationsIndex, 0, activeMutationsIndex.length);
	}

	/**
	 * @return a list of unique ids for the state nodes that form the argument
	 */
	@Override
	public List<String> getArguments() {
		return Collections.singletonList(dataInput.get().getID());
	}

	/**
	 * @return a list of unique ids for the state nodes that make up the conditions
	 */
	@Override
	public List<String> getConditions() {
		return m_siteModel.getConditions();
	}

	public double getEdgeMutations(int i) {
//		System.err.println("getEdgeMutations " +i + " " + activeMutationsIndex[i] + " " + edgeMutations[activeMutationsIndex[i]][i]);
		return edgeMutations[activeMutationsIndex[i]][i];
	}
	
	public int[] getCalcPatterns(int i) {
		return calcForPatterns[activeIndex[i]][i];
	}

	public boolean getChanged(int i) {
		return changed[i];
	}

	/**
	 * Same reflective dance as Mascot's SIMD solver: the vector class is only resolved when
	 * the incubating module is actually present, so a plain JVM falls back instead of failing
	 * to load. Both implementations produce identical bytes.
	 */
	/**
	 * The vectorised nucleotide core, or null to stay scalar. Loaded by name so that a JVM
	 * without the incubating vector module never has to resolve the class.
	 */
	private SubtreePatternLikelihoodCore4 vectorCore() {
		if (!useSIMDInput.get()) {
			return null;
		}
		if (!ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent()) {
			Log.warning("useSIMD requires the JVM option --add-modules jdk.incubator.vector, "
					+ "computing the partials scalar instead");
			return null;
		}
		try {
			SubtreePatternLikelihoodCore4 core = (SubtreePatternLikelihoodCore4) Class
					.forName("mixedemat.likelihood.SubtreePatternLikelihoodCore4Vec", true,
							SubtreePatternTreeLikelihood.class.getClassLoader())
					.getDeclaredConstructor().newInstance();
			Log.warning("partials kernel: " + SubtreePatternLikelihoodCore4Vec.describe());
			return core;
		} catch (ReflectiveOperationException | LinkageError e) {
			Log.warning("could not load the vector partials kernel (" + e + "), using the scalar one");
			return null;
		}
	}

	/** The vectorised pattern scan, or the scalar one if the vector module is absent. */
	/** The vectorised consensus distance, or the scalar one if the vector module is absent. */
	private void initConsensusDistance() {
		if (!useSIMDInput.get() || !ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent()) {
			return;
		}
		try {
			consensusDistance = (ConsensusDistance) Class
					.forName("mixedemat.kernels.ConsensusDistanceVec", true,
							SubtreePatternTreeLikelihood.class.getClassLoader())
					.getDeclaredConstructor().newInstance();
		} catch (ReflectiveOperationException | LinkageError e) {
			Log.warning("could not load the vector consensus distance (" + e + "), using the scalar one");
		}
		Log.warning("consensus distance: " + consensusDistance.describe());
	}

	private void initPatternScan() {
		if (!useSIMDInput.get() || !ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent()) {
			return;
		}
		try {
			patternScan = (PatternScan) Class
					.forName("mixedemat.kernels.PatternScanVec", true,
							SubtreePatternTreeLikelihood.class.getClassLoader())
					.getDeclaredConstructor().newInstance();
		} catch (ReflectiveOperationException | LinkageError e) {
			Log.warning("could not load the vector pattern scan (" + e + "), using the scalar one");
		}
		Log.warning("pattern scan: " + patternScan.describe());
	}

	private void initConsensusMerge() {
		if (!useSIMDInput.get()) {
			return;
		}
		if (!ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent()) {
			Log.warning("useSIMD requires the JVM option --add-modules jdk.incubator.vector, "
					+ "merging the consensus vectors scalar instead");
			return;
		}
		try {
			consensusMerge = (ConsensusMerge) Class
					.forName("mixedemat.kernels.ConsensusMergeVec", true,
							SubtreePatternTreeLikelihood.class.getClassLoader())
					.getDeclaredConstructor().newInstance();
		} catch (ReflectiveOperationException | LinkageError e) {
			Log.warning("could not load the vector consensus merge (" + e + "), using the scalar one");
		}
		Log.warning("consensus merge: " + consensusMerge.describe());
	}

	/** Consensus in quarters; divide by CONSENSUS_SCALE for the value. */
	public byte[] getConsensus(int nr) {
		return consensus[activeIndex[nr]][nr];
	}

//	@Override
//	public void init(PrintStream out) {
////    	out.print("mutations\t");
////        Node node = treeInput.get().getRoot();
//		out.println("#NEXUS\n");
//		out.println("Begin trees;");
//	}
//
//	@Override
//	public void log(long sample, PrintStream out) {
//		double totalMut = 0;
//		for (int i = 0; i < edgeMutations[0].length; i++) {
//			totalMut += edgeMutations[activeMutationsIndex[i]][i] - 0.01;
//		}
//		avg_muts = totalMut;
////		out.print(totalMut + "\t");	
//
//		Tree tree = (Tree) treeInput.get();
//		out.print("tree STATE_" + sample + " = ");
//		// Don't sort, this can confuse CalculationNodes relying on the tree
//		// tree.getRoot().sort();
////        final int[] dummy = new int[1];
//		final String newick = getTree();
//		out.print(newick);
//		out.print(";");
//	}

	public String toNewick(Node n) {
		final StringBuilder buf = new StringBuilder();
		if (!n.isLeaf()) {
			buf.append("(");
			boolean isFirst = true;
			for (Node child : n.getChildren()) {
				if (isFirst)
					isFirst = false;
				else
					buf.append(",");
				buf.append(toNewick(child));
			}
			buf.append(")");

			if (n.getID() != null)
				buf.append(n.getID());
		} else {
			if (n.getID() != null)
				buf.append(n.getID());

		}

		double diff = 0.0;

		if (!n.isRoot() && !n.getParent().isRoot()) {

			// only compared for equality below, so the quarters encoding needs no decoding
			byte[] grandParentConsensus = getConsensus(n.getParent().getParent().getNr());
			byte[] parentConsensus = getConsensus(n.getParent().getNr());
			Node otherChild = n.getParent().getLeft() == n ? n.getParent().getRight() : n.getParent().getLeft();
			byte[] otherChildConsensus = getConsensus(otherChild.getNr());
			// get any mutations from otherChild to parentConsensus, then check if that site
			// mutated to grandParentConsensus
			int doublemuts = 0;
			for (int i = 0; i < grandParentConsensus.length; i++) {
				if (parentConsensus[i] != otherChildConsensus[i]
						&& (otherChildConsensus[i] == grandParentConsensus[i])) {
					doublemuts++;
					break;
				}
			}
			diff = doublemuts;
		}

		double sum = 0;

		// format diff to only use 4 decimals
		String diffStr = String.format("%.1f", diff);
		double total_muts = 0;
		if (n.isLeaf() || n.isRoot()) {

		} else {
			total_muts = edgeMutations[activeMutationsIndex[n.getNr()]][n.getNr()]
					+ edgeMutations[activeMutationsIndex[n.getLeft().getNr()]][n.getLeft().getNr()]
					+ edgeMutations[activeMutationsIndex[n.getRight().getNr()]][n.getRight().getNr()];
		}
		if (!n.isRoot() && !n.getParent().isRoot()) {
			buf.append(
					"[&diffs=" + diffStr + ", muts=" + edgeMutations[activeMutationsIndex[n.getNr()]][n.getNr()] + "]");
		} else {
			buf.append("[&muts=" + edgeMutations[activeMutationsIndex[n.getNr()]][n.getNr()] + "]");
		}
		buf.append(":").append(n.getLength());

		return buf.toString();
	}

//	/**
//	 * @see beast.base.core.Loggable *
//	 */
//	@Override
//	public void close(PrintStream out) {
//		out.print("End;");
//	}

	double avg_muts;
	List<Double> prev_heights;

	public String getTree() {
		double totalMut = 0;
		double totalLength = 0;

		for (int i = 0; i < edgeMutations[0].length; i++) {
			totalMut += edgeMutations[activeMutationsIndex[i]][i];
			totalLength += treeInput.get().getNode(i).getLength();
		}
		avg_muts = totalMut / totalLength;

		// compute the standard deviation of the avg muts
		double deviation = 0;
		for (int i = 0; i < edgeMutations[0].length; i++) {
			if (treeInput.get().getNode(i).isLeaf()) {
				continue;
			}
			int left = treeInput.get().getNode(i).getLeft().getNr();
			int right = treeInput.get().getNode(i).getRight().getNr();
			double thisRate = edgeMutations[activeMutationsIndex[left]][left]
					+ edgeMutations[activeMutationsIndex[right]][right];
			double thisLength = treeInput.get().getNode(left).getLength() + treeInput.get().getNode(right).getLength();
			deviation += Math.abs(thisRate / thisLength - avg_muts);
		}

		return toNewick(treeInput.get().getRoot());
	}

	@Override
	public double getEdgeWeights(int nodeNr) {
		return minWeight + Math.min(maxWeight, edgeMutations[activeMutationsIndex[nodeNr]][nodeNr]);
	}

	@Override
	public double[] getTargetWeights(int fromNodeNr, List<Node> toNodeNrs) {
		double[] distances = new double[toNodeNrs.size()];
		byte[] currConsensus = getConsensus(fromNodeNr);
		
		for (int k = 0; k < toNodeNrs.size(); k++) {
			int nodeNo = toNodeNrs.get(k).getNr();
			byte[] consensus = getConsensus(nodeNo);
			// calculate the distance between the two consensus, summed in quarters
			long diff = 0;
			for (int l = 0; l < consensus.length; l++) {
				diff += Math.abs(currConsensus[l] - consensus[l]);
			}
			distances[k] = 1 / (minWeight + diff / (double) CONSENSUS_SCALE);
		}		
		return distances;
	}
	
	@Override
	public double[] getTargetWeightsInteger(int fromNodeNr, List<Integer> toNodeNrs) {
		final int n = toNodeNrs.size();
		final double[] distances = new double[n];
		if (n == 0) {
			return distances;
		}
		final TreeInterface tree = treeInput.get();
		final Node[] nodes = tree.getNodesAsArray();
		final int nodeCount = nodes.length;
		if (targetDist == null || targetDist.length != nodeCount) {
			targetDist = new long[nodeCount];
			needStamp = new int[nodeCount];
			targetStack = new int[nodeCount];
			diffPat = new int[nodeCount][];
			diffLen = new int[nodeCount];
			diffParent = new int[nodeCount];
			Arrays.fill(diffParent, -1);
			diffVerP = new long[nodeCount];
			diffVerC = new long[nodeCount];
			needGen = 0;
		}
		final byte[] x = getConsensus(fromNodeNr);

		// mark the requested nodes and everything on their paths to the root
		if (++needGen == Integer.MAX_VALUE) {
			Arrays.fill(needStamp, 0);
			needGen = 1;
		}
		final int gen = needGen;
		for (int k = 0; k < n; k++) {
			Node v = nodes[toNodeNrs.get(k)];
			while (v != null && needStamp[v.getNr()] != gen) {
				needStamp[v.getNr()] = gen;
				v = v.getParent();
			}
		}

		// d(x, child) = d(x, parent) + change over the patterns where child and parent differ.
		// The sum telescopes along the path, so the result equals the full L1 distance exactly.
		final int rootNr = tree.getRoot().getNr();
		targetDist[rootNr] = consensusDistance.distance(x, getConsensus(rootNr), x.length);
		int sp = 0;
		targetStack[sp++] = rootNr;
		while (sp > 0) {
			final int v = targetStack[--sp];
			final Node node = nodes[v];
			if (node.isLeaf()) {
				continue;
			}
			final byte[] pc = getConsensus(v);
			final long pver = consVersion[activeIndex[v]][v];
			final int left = node.getLeft().getNr();
			final int right = node.getRight().getNr();
			if (needStamp[left] == gen) {
				targetDist[left] = targetDist[v] + edgeDelta(x, pc, pver, v, left);
				targetStack[sp++] = left;
			}
			if (needStamp[right] == gen) {
				targetDist[right] = targetDist[v] + edgeDelta(x, pc, pver, v, right);
				targetStack[sp++] = right;
			}
		}

		for (int k = 0; k < n; k++) {
			distances[k] = 1 / (minWeight + targetDist[toNodeNrs.get(k)] / (double) CONSENSUS_SCALE);
		}
		return distances;
	}

	/**
	 * Change in the L1 distance to x when moving from parent p (consensus pc, stamp pver) to its
	 * child c, in quarters. Uses the cached list of patterns where the two consensus vectors
	 * differ, rebuilding it from the bytes when either buffer has been rewritten since.
	 */
	private long edgeDelta(final byte[] x, final byte[] pc, final long pver, final int p, final int c) {
		final byte[] cc = getConsensus(c);
		final long cver = consVersion[activeIndex[c]][c];
		final int states = stateCount;
		int[] list = diffPat[c];
		if (diffParent[c] != p || diffVerP[c] != pver || diffVerC[c] != cver) {
			if (list == null) {
				list = new int[16];
			}
			final int len = pc.length;
			int m = 0;
			int from = 0;
			while (from < len) {
				final int mis = Arrays.mismatch(pc, from, len, cc, from, len);
				if (mis < 0) {
					break;
				}
				final int pattern = (from + mis) / states;
				if (m == list.length) {
					list = Arrays.copyOf(list, 2 * m);
				}
				list[m++] = pattern;
				from = (pattern + 1) * states;
			}
			diffPat[c] = list;
			diffLen[c] = m;
			diffParent[c] = p;
			diffVerP[c] = pver;
			diffVerC[c] = cver;
		}
		final int m = diffLen[c];
		long d = 0;
		for (int t = 0; t < m; t++) {
			final int b = list[t] * states;
			for (int j = b; j < b + states; j++) {
				d += Math.abs(x[j] - cc[j]) - Math.abs(x[j] - pc[j]);
			}
		}
		return d;
	}


//	@Override
//	public void updateWeights() {
//		// TODO Auto-generated method stub
//		
//	}

//	@Override
//	public byte[] getNodeConsensus(int NodeNo) {
//		// TODO Auto-generated method stub
//		return null;
//	}

	@Override
	public double minEdgeWeight() {		
		return minWeight;
	}


} // class TreeLikelihood
