package mixedemat.likelihood;

import mixedemat.kernels.ParsimonyDistance;
import mixedemat.kernels.ParsimonyDistanceVec;
import mixedemat.kernels.ConsensusMergeVec;

import java.util.Arrays;
import java.util.List;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.core.Log;
import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.datatype.DataType;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeInterface;
import mixedemat.alignment.SubtreePatternAlignment;

/**
 * {@link SubtreePatternTreeLikelihood} with the edge weights and target distances taken from Fitch
 * parsimony instead of the consensus vectors.
 *
 * <p><b>Why.</b> The parent scores an edge as {@code sum_j |parent_j - child_j| / 2} over a consensus
 * held in quarters, where a state present in one child but not the other sits at a half. That splits
 * every ambiguous mutation across both child edges and keeps splitting it further up, so the summed
 * edge weights overshoot the parsimony score badly: on the MPOX parsimony-informative partition at
 * state 2,420,000 the parent's edge weights sum to 4,565 against a true score of 805, and 518 edges
 * that carry no mutation at all still get a non-zero weight (median 1.35, 54 of them clamped at the
 * maximum). This class gives each edge the number of changes an actual most-parsimonious
 * reconstruction puts on it.
 *
 * <p><b>Representation.</b> A Fitch state set over four nucleotides is four bits, so one byte per
 * pattern per node against the parent's {@code stateCount} bytes -- a quarter of the memory and a
 * quarter of the traffic through the merge. The merge stays branchless and lane-local, which is what
 * let {@link ConsensusMergeVec} vectorise:
 * {@code inter = l & r; out = inter != 0 ? inter : (l | r)}.
 *
 * <p><b>Two different quantities, two different passes.</b>
 * <ul>
 * <li>{@link #getTargetWeights} and {@link #getTargetWeightsInteger} answer "how far apart are these
 *     two nodes", which the parent reads off the consensus vectors. The analogue here is the
 *     <em>downpass</em> set: two nodes differ at a pattern when their sets are disjoint, because then
 *     no single state can serve both. Downpass sets depend only on the subtree below a node, so they
 *     stay valid under exactly the same conditions the parent's consensus vectors do, and a pruned
 *     pass patches them the same way.</li>
 * <li>{@link #getEdgeWeights} needs changes attributed to one edge, which the downpass cannot do --
 *     its score increments at a node ("one change somewhere in this cherry"), not on a side. That
 *     needs the <em>uppass</em>: assign each node a single state from its parent's state and its own
 *     downpass set, then an edge carries a change when its endpoints disagree.</li>
 * </ul>
 *
 * <p><b>Cost of the uppass.</b> A final assignment depends on the parent, so in principle a change
 * anywhere can propagate into subtrees that are otherwise clean. Measured on the MPOX partition
 * (586 taxa, 1171 nodes, 748 informative patterns) it does not: a random NNI changes the Fitch state
 * of a median of 0 nodes (max 2) and the weight of a median of 0 edges (max 4); a random distant
 * SPR, a median of 0 nodes (max 4) and a median of 2 edges (max 6, out of 1170). The sets are nearly
 * all singletons, so re-merging a subtree whose membership changed usually lands on the same set, and
 * the uppass stops at the first node whose set already contains the parent's state.
 * {@link #refresh()} exploits that: it skips a whole subtree as soon as a node's assignment comes out
 * unchanged and nothing below it moved.
 *
 * <p><b>Units differ from the parent.</b> One clean substitution on an edge scores {@code 0.5} in the
 * parent's {@code edgeMutations} and {@code 1} here, and one mismatching pattern scores {@code 2.0} in
 * the parent's target distances and {@code 1} here. So at the same {@code maxWeight="10"} the parent
 * clamps at twenty substitutions and this clamps at ten, and the two scales are not even the same
 * multiple of each other.
 *
 * <p>{@code edgeScale} and {@code targetScale} multiply the raw counts before {@code minWeight} and
 * {@code maxWeight} are applied, so a {@code minWeight}/{@code maxWeight} pair tuned against the
 * consensus weights can be carried over without re-tuning: {@code edgeScale="0.5" targetScale="2.0"}
 * puts both quantities in the parent's units. Both default to {@code 1.0}, one unit per substitution
 * and one per mismatching pattern, which is the natural parsimony scale. Note that matching the units
 * is not the same as matching the weights -- the reconstruction here is exact, so its edge weights are
 * also lower overall than the consensus ones (934 against 3078 on the MPOX tree above), and no single
 * factor makes the two distributions agree. {@link #initAndValidate()} logs the scales in use.
 *
 * <p><b>Scaling.</b> {@code scaling="always"} swaps in a likelihood core that renormalises the
 * partials per slot, which is what the parent's {@code scaling} input cannot do -- its inherited
 * implementation sums a column across nodes, which the dense slot numbering makes meaningless, so
 * {@code calculateLogP} throws rather than use it. See {@link SlotScaling}. The default stays
 * {@code none}, which gives the parent's core and so the parent's numbers exactly.
 *
 * <p><b>Scope.</b> Apart from the core swap above, only the {@code EdgeWeights} queries change. The likelihood itself, the partials,
 * the live-pattern bookkeeping and everything the partials depend on are the parent's, untouched, so
 * this is a drop-in {@code spec} swap on the {@code treeLikelihood} element. Nothing outside this file
 * is modified; the downpass sets are kept here rather than shared with the parent's merge, so the two
 * run side by side.
 *
 * <p><b>Ambiguity.</b> Leaf sets come from {@link DataType#getStatesForCode}, so a partially ambiguous
 * code such as R contributes {@code {A,G}} rather than the parent's "all four states at a quarter".
 *
 * <p><b>Ties.</b> Several most-parsimonious reconstructions can share the same score while putting the
 * changes on different edges. The tie is broken by taking the lowest-numbered state in the set, which
 * is deterministic given the tree, so the weights are reproducible; the totals are identical whatever
 * the rule, only the attribution among tied assignments moves.
 */
@Description("SubtreePattern tree likelihood whose edge weights are exact Fitch parsimony counts "
		+ "and whose target distances come from parsimony state sets, instead of consensus vectors.")
public class ParsimonyTargetTreeLikelihood extends SubtreePatternTreeLikelihood {

	final public Input<Boolean> validateInput = new Input<>("validate",
			"periodically recompute the whole parsimony reconstruction from scratch and fail if it "
			+ "disagrees with the incrementally maintained one. For debugging only: it does the full "
			+ "work on top of the incremental work.", false);

	final public Input<Double> edgeScaleInput = new Input<>("edgeScale",
			"factor applied to an edge's parsimony mutation count before maxWeight clamps it and "
			+ "minWeight is added. The default 1.0 scores one per substitution; 0.5 puts the weights "
			+ "in the units of the consensus edgeMutations, so a minWeight/maxWeight pair tuned "
			+ "against those carries over unchanged.", 1.0);

	final public Input<Boolean> parentEdgeWeightsInput = new Input<>("parentEdgeWeights",
			"score an edge by the larger of its own parsimony mutation count and its parent's, rather "
			+ "than its own alone, in getEdgeWeights and getHomoplasyEdgeWeights. A move that breaks a "
			+ "clade has to pick one of the clade's children, but the mutation that holds the clade "
			+ "together sits on the stem above both of them: picking the stem relocates the clade "
			+ "intact and never breaks it. With the plain own-edge count the two members of a "
			+ "well-supported cherry are nearly identical, so each child edge carries no changes and "
			+ "falls to minWeight -- measured at 0.12 against a uniform 1.0 on the 586-taxon mpox set, "
			+ "while the same taxon sits at 1.29 once it has been moved away and no longer matches its "
			+ "neighbours. That asymmetry is a ratchet: the chain leaves such a pairing about six times "
			+ "less readily than it returns to it. Taking the maximum removes it (measured ratio 1.0) "
			+ "and leaves edges whose own count already dominates untouched. maxWeight clamps the "
			+ "maximum rather than each term, so the ceiling is the one edge weights already have. "
			+ "Reads as a function of the current tree alone, exactly as the own-edge count does, so "
			+ "operators holding it on both sides of a Hastings ratio are unaffected.", false);

	final public Input<Double> homScaleInput = new Input<>("homScale",
			"weight given per change on an edge that falls at a homoplastic pattern, in "
			+ "getHomoplasyEdgeWeights only. getEdgeWeights is not affected, so this changes nothing "
			+ "unless an operator asks for the homoplasy weights. The set of homoplastic patterns is "
			+ "frozen from the starting tree -- see freezeHomoplasy -- which keeps the weights a "
			+ "function of the current tree alone, exactly as the plain mutation count is.", 1.0);

	final public Input<Double> targetScaleInput = new Input<>("targetScale",
			"factor applied to the number of patterns at which two nodes' state sets are disjoint, "
			+ "before minWeight is added, in the target distances. The default 1.0 scores one per "
			+ "mismatching pattern; 2.0 puts the distances in the units of the consensus ones.", 1.0);

	/** Number of patterns in the data, including the four constant columns SubtreePattern appends. */
	protected int patterns;

	/**
	 * First pattern the parsimony machinery reads. Patterns below it are the constant columns, which
	 * never cost a change.
	 */
	public int parsimonyFrom;

	/**
	 * One past the last pattern the parsimony machinery reads. Patterns from here on are variable but
	 * parsimony-uninformative (singletons, with or without unknowns): they cost the same number of
	 * changes on every topology, so they stay in the likelihood but are left out of the Fitch sets,
	 * the edge counts, the target distances and the free-block tests. Read from
	 * {@link SubtreePatternAlignment#getInformativePatternEnd()}; any other alignment uses every pattern.
	 */
	public int parsimonyTo;

	/** Fitch downpass state sets, one four-bit set per pattern. Depends only on the subtree below. */
	protected byte[][] down;

	/** Fitch final assignment, one single-bit state per pattern. Depends on the parent as well. */
	private byte[][] up;

	/** Changes on the edge from this node to its parent; the root's entry is zero. */
	private int[] edgeMut;

	/**
	 * Changes on the edge from this node to its parent that fall at a homoplastic pattern; a subset
	 * of {@link #edgeMut}, counted in the same loop and zero at the root.
	 */
	private int[] edgeHom;

	/**
	 * Patterns whose parsimony cost on the starting tree exceeds the minimum their observed states
	 * allow. Set once by {@link #freezeHomoplasy(int)} and never updated.
	 */
	private boolean[] homPattern;

	/**
	 * Patterns at which this node's two children's downpass sets are disjoint, so the Fitch merge had
	 * to union and costs one. Zero means the merge is free at every pattern -- see
	 * {@link #isMergeable(int)}. Leaves and single-child scratch nodes hold zero.
	 */
	private int[] disjointPatterns;

	/** Leaf sets, built once from the alignment: they never change. */
	private byte[][] leafSet;

	// scalar unless the incubating vector module is present, see initParsimonyDistance()
	protected ParsimonyDistance parsimonyDistance = new ParsimonyDistance();

	// flat topology, rebuilt and diffed on every refresh the way DeltaTargetTreeLikelihood does it
	protected int[] parentOf;
	protected int[] leftOf;
	protected int[] rightOf;
	protected int[] postOrder;
	private int[] prevLeft;
	private int[] prevRight;
	protected boolean[] subtreeChanged;
	protected int root;

	/** Scratch buffers so a recomputed value can be compared with the stored one before it lands. */
	private byte[] tmpSet;
	protected int[] stack;

	/** Saved copies for the duration of a pruned pass, undone by {@link #unwindScratch()}. */
	private byte[][] savedDown;
	private int[] savedDisjoint;
	private int[] savedList;
	protected int savedCount;
	private boolean[] isSaved;

	/** Multiplies the raw mutation count in {@link #getEdgeWeights}; see {@code edgeScale}. */
	private double edgeScale;

	/** Multiplies the raw disjoint-pattern count in the target distances; see {@code targetScale}. */
	protected double targetScale;

	/** Weight per homoplastic change in {@link #getHomoplasyEdgeWeights(int)}; see {@code homScale}. */
	private double homScale;

	/**
	 * Score an edge by the larger of its own change count and its parent's; see
	 * {@code parentEdgeWeights}. Applies to {@link #getEdgeWeights(int)} and
	 * {@link #getHomoplasyEdgeWeights(int)}; the target distances are unaffected.
	 */
	private boolean parentEdgeWeights;

	protected boolean built;
	private boolean validate;
	private int checkCounter;

	/**
	 * The parent's core, or the rescaling one when {@code scaling} is not {@code none}.
	 *
	 * <p>Called from the parent's {@code initAndValidate}, so it reads the input rather than a
	 * field. The vector variant is loaded by name for the same reason the parent loads its own
	 * that way: naming the class in code would make a JVM without the incubating vector module
	 * fail to link it.
	 */
	@Override
	protected SubtreePatternLikelihoodCore createLikelihoodCore(final int stateCount) {
		if (scaling.get() == Scaling.none) {
			return super.createLikelihoodCore(stateCount);
		}
		if (stateCount != 4) {
			throw new IllegalArgumentException("Only stateCount=4 is supported at the moment");
		}
		if (useSIMDInput.get() && ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent()) {
			try {
				return (SubtreePatternLikelihoodCore) Class
						.forName("mixedemat.likelihood.ScaledSubtreePatternLikelihoodCore4Vec", true,
								ParsimonyTargetTreeLikelihood.class.getClassLoader())
						.getDeclaredConstructor().newInstance();
			} catch (ReflectiveOperationException | LinkageError e) {
				Log.warning("could not load the rescaling vector partials kernel (" + e
						+ "), using the scalar one");
			}
		}
		return new ScaledSubtreePatternLikelihoodCore4();
	}

	@Override
	public void initAndValidate() {
		super.initAndValidate();

		validate = validateInput.get();
		edgeScale = edgeScaleInput.get();
		targetScale = targetScaleInput.get();
		homScale = homScaleInput.get();
		parentEdgeWeights = parentEdgeWeightsInput.get();
		if (!(homScale > 0)) {
			throw new IllegalArgumentException("homScale has to be positive, got " + homScale
					+ "; zero or negative would make getHomoplasyEdgeWeights the same minWeight on "
					+ "every edge, so an operator asking for it would propose uniformly while "
					+ "looking as though it had been aimed at homoplasy.");
		}
		if (!(edgeScale > 0) || !(targetScale > 0)) {
			throw new IllegalArgumentException("edgeScale and targetScale have to be positive, got "
					+ edgeScale + " and " + targetScale + "; a zero or negative scale would make "
					+ "every edge or every candidate equally likely.");
		}

		final TreeInterface tree = treeInput.get();
		final Alignment data = dataInput.get();
		final int nodes = tree.getNodeCount();
		patterns = data.getPatternCount();
		if (data instanceof SubtreePatternAlignment) {
			parsimonyFrom = ((SubtreePatternAlignment) data).getConstantPatternCount();
			parsimonyTo = ((SubtreePatternAlignment) data).getInformativePatternEnd();
		} else {
			parsimonyFrom = 0;
			parsimonyTo = patterns;
		}

		down = newDown(nodes);
		up = new byte[nodes][patterns];
		edgeMut = new int[nodes];
		edgeHom = new int[nodes];
		homPattern = new boolean[patterns];
		disjointPatterns = new int[nodes];

		parentOf = new int[nodes];
		leftOf = new int[nodes];
		rightOf = new int[nodes];
		postOrder = new int[nodes];
		prevLeft = new int[nodes];
		prevRight = new int[nodes];
		subtreeChanged = new boolean[nodes];
		Arrays.fill(prevLeft, -2);
		Arrays.fill(prevRight, -2);

		tmpSet = new byte[patterns];
		stack = new int[nodes + 1];

		savedDown = new byte[nodes][];
		savedDisjoint = new int[nodes];
		savedList = new int[nodes];
		isSaved = new boolean[nodes];

		buildLeafSets(tree, data);
		built = false;

		Log.warning("edge weights: Fitch parsimony over patterns [" + parsimonyFrom + ", " + parsimonyTo
				+ ") of " + patterns + ", one byte per pattern "
				+ "per node (the consensus path uses " + stateCount + "). Units differ from the "
				+ "consensus weights: one substitution scores 1 here and 0.5 there, and one "
				+ "mismatching pattern scores 1 here and 2.0 there. edgeScale=" + edgeScale
				+ " targetScale=" + targetScale + " (0.5 and 2.0 put them in the consensus units, "
				+ "so a minWeight/maxWeight tuned against those carries over).");

		if (scaling.get() != Scaling.none) {
			Log.warning("partials: per-slot power-of-two rescaling is on, so a slot that drifts "
					+ "below 2^" + SlotScaling.LOW_EXP + " is renormalised and the exponent is "
					+ "carried to the root. Identical to the unscaled result wherever the "
					+ "unscaled one does not underflow.");
		}

		initParsimonyDistance();
	}

	/** The vectorised parsimony distance, or the scalar one if the vector module is absent. */
	private void initParsimonyDistance() {
		if (!useSIMDInput.get() || !ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent()) {
			return;
		}
		try {
			parsimonyDistance = (ParsimonyDistance) Class
					.forName("mixedemat.kernels.ParsimonyDistanceVec", true,
							ParsimonyTargetTreeLikelihood.class.getClassLoader())
					.getDeclaredConstructor().newInstance();
		} catch (ReflectiveOperationException | LinkageError e) {
			Log.warning("could not load the vector parsimony distance (" + e
					+ "), using the scalar one");
		}
		Log.warning("parsimony distance: " + parsimonyDistance.describe());
	}

	/**
	 * Leaf state sets from the alignment. A code the data type resolves to several states becomes the
	 * set of those states, so R is {A,G} and N is all four.
	 */
	private void buildLeafSets(final TreeInterface tree, final Alignment data) {
		final DataType type = data.getDataType();
		final int taxa = tree.getLeafNodeCount();
		leafSet = new byte[tree.getNodeCount()][];
		final int full = (1 << stateCount) - 1;
		for (int v = 0; v < taxa; v++) {
			final String id = tree.getNode(v).getID();
			final int taxon = data.getTaxonIndex(id);
			if (taxon < 0) {
				throw new IllegalArgumentException("leaf " + id + " is not a taxon of " + data.getID());
			}
			final byte[] s = new byte[patterns];
			for (int i = 0; i < patterns; i++) {
				final int code = data.getPattern(taxon, i);
				int bits = 0;
				final int[] states = type.getStatesForCode(code);
				if (states != null) {
					for (final int st : states) {
						if (st >= 0 && st < stateCount) {
							bits |= 1 << st;
						}
					}
				}
				// an unresolvable or out-of-range code constrains nothing
				s[i] = (byte) (bits == 0 ? full : bits);
			}
			leafSet[v] = s;
		}
	}

	// ------------------------------------------------------------------ structure maintenance

	/**
	 * Bring the reconstruction back in line with the tree, touching only what moved.
	 *
	 * <p>Like {@link DeltaTargetTreeLikelihood#refresh()} this does not trust a dirty flag: BEAST
	 * stores calculation nodes after the operator has proposed, and on an accepted move calls neither
	 * store() nor restore(), so no flag is reliably set between a topology change and the next query.
	 * Rebuilding the links and diffing them against the previous ones is O(nodes) and cannot go stale,
	 * while the parts that cost patterns-per-node still run only where something changed.
	 */
	private void refresh() {
		final TreeInterface tree = treeInput.get();
		final int nodes = tree.getNodeCount();

		Arrays.fill(leftOf, -1);
		Arrays.fill(rightOf, -1);
		root = -1;
		for (int i = 0; i < nodes; i++) {
			final Node n = tree.getNode(i);
			final Node p = n.getParent();
			if (p == null) {
				parentOf[i] = -1;
				root = i;
			} else {
				final int pn = p.getNr();
				parentOf[i] = pn;
				if (leftOf[pn] < 0) {
					leftOf[pn] = i;
				} else {
					rightOf[pn] = i;
				}
			}
		}

		// post order: parents after both children
		int k = nodes;
		int top = 0;
		stack[top++] = root;
		while (top > 0) {
			final int v = stack[--top];
			postOrder[--k] = v;
			if (leftOf[v] >= 0) {
				stack[top++] = leftOf[v];
			}
			if (rightOf[v] >= 0) {
				stack[top++] = rightOf[v];
			}
		}

		if (!built) {
			fullBuild(nodes);
			freezeHomoplasy(nodes);
			System.arraycopy(leftOf, 0, prevLeft, 0, nodes);
			System.arraycopy(rightOf, 0, prevRight, 0, nodes);
			built = true;
			return;
		}

		// a node's downpass set can only have moved if a link moved at or below it
		boolean any = false;
		for (int idx = 0; idx < nodes; idx++) {
			final int v = postOrder[idx];
			final int l = leftOf[v];
			if (l < 0) {
				subtreeChanged[v] = false;
				continue;
			}
			final boolean linksMoved = l != prevLeft[v] || rightOf[v] != prevRight[v];
			subtreeChanged[v] = linksMoved || subtreeChanged[l] || subtreeChanged[rightOf[v]];
			any |= subtreeChanged[v];
		}

		if (any) {
			for (int idx = 0; idx < nodes; idx++) {
				final int v = postOrder[idx];
				if (leftOf[v] >= 0 && subtreeChanged[v]) {
					disjointPatterns[v] = mergeInto(down[leftOf[v]], down[rightOf[v]], down[v]);
				}
			}
			uppass(root, true);
		}

		System.arraycopy(leftOf, 0, prevLeft, 0, nodes);
		System.arraycopy(rightOf, 0, prevRight, 0, nodes);

		if (validate && (checkCounter++ % 200) == 0) {
			checkAgainstFullRebuild(nodes);
		}
	}

	protected void refreshIfIdle() {
		if (savedCount == 0) {
			refresh();
		}
	}

	/** Everything from scratch: both passes over every node, and every edge count. */
	private void fullBuild(final int nodes) {
		for (int idx = 0; idx < nodes; idx++) {
			final int v = postOrder[idx];
			if (leftOf[v] < 0) {
				System.arraycopy(leafSet[v], parsimonyFrom, down[v], parsimonyFrom, parsimonyTo - parsimonyFrom);
				disjointPatterns[v] = 0;
			} else {
				disjointPatterns[v] = mergeInto(down[leftOf[v]], down[rightOf[v]], down[v]);
			}
		}
		uppass(root, false);
	}

	/**
	 * Mark the patterns that cost more on the starting tree than their observed states require, and
	 * recount the edges against that mask.
	 *
	 * <p>A pattern with {@code k} observed states needs at least {@code k - 1} changes on any tree.
	 * More than that means the state arose more than once, so the edges carrying those changes are
	 * where the topology is least determined by the data -- which is what an operator asking for
	 * {@link #getHomoplasyEdgeWeights(int)} wants to be aimed at.
	 *
	 * <p>The set is taken once and never updated. On the dataset this was built for it barely moves:
	 * 41 of about 52 homoplastic patterns are homoplastic in every sampled tree, and a mask frozen
	 * from one tree captures 94% of any other tree's. Freezing it is also what keeps the weights a
	 * deterministic function of the current tree, exactly as {@code edgeMut} is -- a mask that moved
	 * with the tree would still be admissible, but only because it would be recomputed on both sides
	 * of the Hastings ratio, and that is a cost and a trap for no measured gain.
	 *
	 * <p>Only an unambiguous leaf state counts towards {@code k}: an ambiguity constrains nothing on
	 * its own, so counting it would raise the bar and hide real homoplasy. A pattern no leaf resolves
	 * has {@code k == 0} and a minimum of zero, not {@code -1}; it is excluded outright rather than
	 * compared, since otherwise every such pattern qualifies whatever it cost. On the dataset this
	 * was built for that is 8972 of 197209 columns -- all-N or all-gap -- against 53 real ones. The
	 * four constant columns SubtreePattern appends have one state and zero cost, so they never
	 * qualify either.
	 *
	 * <p>Called straight after the first {@link #fullBuild(int)}, whose uppass ran against the
	 * all-false mask and so left {@link #edgeHom} zero everywhere; the uppass at the end fills it in.
	 */
	private void freezeHomoplasy(final int nodes) {
		final int[] cost = new int[patterns];
		for (int idx = 0; idx < nodes; idx++) {
			final int v = postOrder[idx];
			if (v == root) {
				continue;
			}
			final byte[] cu = up[v];
			final byte[] pu = up[parentOf[v]];
			for (int i = parsimonyFrom; i < parsimonyTo; i++) {
				if (cu[i] != pu[i]) {
					cost[i]++;
				}
			}
		}
		final int[] seen = new int[patterns];
		for (int v = 0; v < nodes; v++) {
			final byte[] leaf = leafSet[v];
			if (leaf == null) {
				continue;
			}
			for (int i = parsimonyFrom; i < parsimonyTo; i++) {
				final int bits = leaf[i] & 0xff;
				// one bit set: an unambiguous state, and the only kind that forces a change
				if (bits != 0 && (bits & (bits - 1)) == 0) {
					seen[i] |= bits;
				}
			}
		}
		for (int i = parsimonyFrom; i < parsimonyTo; i++) {
			// seen == 0 is a pattern no leaf resolves; its minimum is 0, not bitCount(0) - 1 == -1,
			// and without this guard every such pattern is flagged whatever it cost
			homPattern[i] = seen[i] != 0 && cost[i] > Integer.bitCount(seen[i]) - 1;
		}
		uppass(root, false);
	}

	/**
	 * Fresh downpass sets. Outside {@code [parsimonyFrom, parsimonyTo)} every set is all four states
	 * and is never written again, so anything that still scans the whole pattern axis -- a subclass,
	 * a full-length distance -- sees those patterns as never disjoint and never changed.
	 */
	private byte[][] newDown(final int nodes) {
		final byte[][] d = new byte[nodes][patterns];
		for (final byte[] row : d) {
			Arrays.fill(row, 0, parsimonyFrom, (byte) 0xF);
			Arrays.fill(row, parsimonyTo, patterns, (byte) 0xF);
		}
		return d;
	}

	/** The Fitch downpass rule, elementwise over the pattern axis and free of cross-lane work. */
	private int mergeInto(final byte[] left, final byte[] right, final byte[] out) {
		int disjoint = 0;
		for (int i = parsimonyFrom; i < parsimonyTo; i++) {
			final int inter = left[i] & right[i];
			if (inter == 0) {
				disjoint++;
			}
			out[i] = (byte) (inter != 0 ? inter : (left[i] | right[i]));
		}
		return disjoint;
	}

	/**
	 * Assign a single state to every node from the top down and recount the edges below the ones that
	 * moved.
	 *
	 * @param from  node to start at, always the root here
	 * @param prune when true, stop descending as soon as a node's assignment is unchanged and nothing
	 *              below it moved -- then nothing below can change either
	 */
	private void uppass(final int from, final boolean prune) {
		// the root is free to take any state in its own set
		boolean rootMoved = assignRoot(from);
		int top = 0;
		if (rootMoved || !prune || subtreeChanged[from]) {
			stack[top++] = from;
		}
		while (top > 0) {
			final int v = stack[--top];
			final int l = leftOf[v];
			if (l < 0) {
				continue;
			}
			final int r = rightOf[v];
			top = pushIfNeeded(v, l, prune, top);
			top = pushIfNeeded(v, r, prune, top);
		}
	}

	/**
	 * Pick the root's state: the lowest in its own set. Deliberately stateless -- carrying the
	 * previous choice forward when it is still allowed would flip less often, but it would also make
	 * the reconstruction depend on the history of the chain rather than on the tree, and then
	 * {@link #checkAgainstFullRebuild} could not compare against a rebuild.
	 */
	private boolean assignRoot(final int v) {
		final byte[] d = down[v];
		final byte[] u = up[v];
		boolean moved = false;
		for (int i = parsimonyFrom; i < parsimonyTo; i++) {
			final int s = d[i];
			final byte pick = (byte) (s & -s);
			if (pick != u[i]) {
				u[i] = pick;
				moved = true;
			}
		}
		return moved;
	}

	/**
	 * Give {@code c} its state from its parent's and its own set, recount the edge, and say whether
	 * the subtree below still has to be visited.
	 */
	private int pushIfNeeded(final int p, final int c, final boolean prune, int top) {
		if (c < 0) {
			return top;
		}
		final byte[] pu = up[p];
		final byte[] cu = up[c];
		final byte[] cd = down[c];
		boolean moved = false;
		int muts = 0;
		int homs = 0;
		for (int i = parsimonyFrom; i < parsimonyTo; i++) {
			final int ps = pu[i];
			final int s = cd[i];
			// take the parent's state when this node's set allows it, else the lowest state it does
			final byte pick = (byte) ((ps & s) != 0 ? ps : (s & -s));
			if (pick != cu[i]) {
				cu[i] = pick;
				moved = true;
			}
			if (pick != ps) {
				muts++;
				if (homPattern[i]) {
					homs++;
				}
			}
		}
		edgeMut[c] = muts;
		edgeHom[c] = homs;
		if (moved || !prune || subtreeChanged[c]) {
			stack[top++] = c;
		}
		return top;
	}

	// ------------------------------------------------------------------ pruned passes

	/**
	 * The operator's pruned pass: recompute the downpass sets along {@code nodes} as if {@code ignore}
	 * and its subtree were not there, so the target distances that follow are measured against the
	 * tree the subtree would be grafted into.
	 *
	 * <p>Only the downpass is patched. The distances read it directly, and the uppass is not involved
	 * in a distance, so the final assignments and the edge counts are left alone and stay valid for
	 * the unpruned tree the moment {@link #reset()} or {@link #endScratch()} puts the sets back.
	 */
	@Override
	public void updateByOperatorWithoutNode(final int ignore, final List<Integer> nodes) {
		super.updateByOperatorWithoutNode(ignore, nodes);
		refreshIfIdle();
		for (int i = nodes.size() - 1; i >= 0; i--) {
			final int v = nodes.get(i);
			final int l = leftOf[v];
			if (l < 0) {
				continue;
			}
			final int r = rightOf[v];
			saveDown(v);
			if (l == ignore) {
				System.arraycopy(down[r], parsimonyFrom, down[v], parsimonyFrom, parsimonyTo - parsimonyFrom);
				disjointPatterns[v] = 0;
			} else if (r == ignore) {
				System.arraycopy(down[l], parsimonyFrom, down[v], parsimonyFrom, parsimonyTo - parsimonyFrom);
				disjointPatterns[v] = 0;
			} else {
				disjointPatterns[v] = mergeInto(down[l], down[r], down[v]);
			}
		}
	}

	private void saveDown(final int v) {
		if (isSaved[v]) {
			return;
		}
		if (savedDown[v] == null) {
			savedDown[v] = new byte[patterns];
		}
		System.arraycopy(down[v], parsimonyFrom, savedDown[v], parsimonyFrom, parsimonyTo - parsimonyFrom);
		savedDisjoint[v] = disjointPatterns[v];
		isSaved[v] = true;
		savedList[savedCount++] = v;
	}

	private void unwindScratch() {
		for (int k = 0; k < savedCount; k++) {
			final int v = savedList[k];
			System.arraycopy(savedDown[v], parsimonyFrom, down[v], parsimonyFrom, parsimonyTo - parsimonyFrom);
			disjointPatterns[v] = savedDisjoint[v];
			isSaved[v] = false;
		}
		savedCount = 0;
	}

	@Override
	public void beginScratch() {
		super.beginScratch();
		refreshIfIdle();
	}

	@Override
	public void endScratch() {
		unwindScratch();
		super.endScratch();
	}

	@Override
	public void reset() {
		unwindScratch();
		super.reset();
	}

	@Override
	public void updateByOperator() {
		unwindScratch();
		super.updateByOperator();
		refresh();
	}

	/**
	 * Keep the reconstruction in step with the tree the likelihood was just evaluated on, so a weight
	 * read afterwards sees the same topology. The scan itself is O(nodes) against a likelihood
	 * evaluation that is O(nodes * patterns * categories), and the passes that cost patterns-per-node
	 * still only run where something moved.
	 */
	@Override
	public double calculateLogP() {
		final double logP = super.calculateLogP();
		refreshIfIdle();
		return logP;
	}

	// ------------------------------------------------------------------ the weight queries

	/**
	 * Changes a most-parsimonious reconstruction puts on the edge from {@code nodeNr} to its parent.
	 *
	 * <p>A plain read, with no refresh, because the operators sweep this over every node to build a
	 * weight distribution and {@link #refresh()} is O(nodes) -- refreshing here would make one sweep
	 * O(nodes^2). That matches the parent, whose {@code edgeMutations} are likewise only maintained by
	 * the traversal. The refresh points are {@link #calculateLogP()}, {@link #updateByOperator()} and
	 * the pruned-pass hooks, which is where the parent updates too.
	 */
	@Override
	public double getEdgeWeights(final int nodeNr) {
		return minWeight + Math.min(maxWeight, withParent(edgeMut, nodeNr) * edgeScale);
	}

	/**
	 * {@code counts[nodeNr]}, or the larger of it and the parent's entry when {@code parentEdgeWeights}
	 * is set.
	 *
	 * <p>{@code parentOf} is filled by the same {@link #refresh()} that maintains the counts, so the
	 * parent's entry is exactly as fresh as the node's own and this stays the plain, non-refreshing
	 * read its callers need. {@code parentOf} is {@code -1} only at the root, which is never a
	 * selection candidate; the root's own count is zero either way, so a child of the root falls back
	 * to its own count.
	 */
	private int withParent(final int[] counts, final int nodeNr) {
		if (!parentEdgeWeights) {
			return counts[nodeNr];
		}
		final int p = parentOf[nodeNr];
		return p < 0 ? counts[nodeNr] : Math.max(counts[nodeNr], counts[p]);
	}

	/**
	 * The same for the changes that fall at a homoplastic pattern, so an operator can be aimed at the
	 * placements the data leaves contested rather than at every edge carrying a substitution.
	 *
	 * <p>Deliberately unclamped, unlike {@link #getEdgeWeights(int)}: {@code maxWeight} is tuned
	 * against total mutation counts and no edge here carries anything like that many homoplastic
	 * changes, so the clamp would only flatten the top of the distribution -- the part worth keeping.
	 *
	 * <p>{@code minWeight} is load-bearing rather than cosmetic. Every edge keeps a positive weight in
	 * every state, so an operator reading this on both sides of its Hastings ratio can never divide by
	 * zero or find the reverse move unreachable, and so never has to veto a proposal it has already
	 * made. A plain read with no refresh, for the reason given on {@link #getEdgeWeights(int)}.
	 */
	@Override
	public double getHomoplasyEdgeWeights(final int nodeNr) {
		return minWeight + homScale * withParent(edgeHom, nodeNr);
	}

	/**
	 * Changes on the edge above {@code nodeNr} as an exact count, zero at the root.
	 *
	 * <p>{@link #getEdgeWeights(int)} is the same number put through {@code edgeScale},
	 * {@code maxWeight} and {@code minWeight}, which makes it a weight rather than a count: testing it
	 * against {@code minWeight} to find the changeless edges is a floating-point equality that
	 * {@code edgeScale} or a clamp can break. Anything that needs "did anything happen on this edge"
	 * should read this instead. Like {@link #getEdgeWeights(int)} it is a plain read and does not
	 * refresh; see {@link #syncParsimony()}.
	 *
	 * <p>Named apart from the parent's {@code getEdgeMutations(int)}, which returns the consensus
	 * edge weight and is a different quantity on a different scale -- one clean substitution is
	 * {@code 0.5} there and {@code 1} here.
	 */
	public int getParsimonyEdgeMutations(final int nodeNr) {
		return edgeMut[nodeNr];
	}

	/**
	 * True when the node's two children's downpass sets intersect at every pattern, so the Fitch merge
	 * here costs nothing <i>under every</i> most-parsimonious reconstruction.
	 *
	 * <p>This is the tie-break-free counterpart of {@code getParsimonyEdgeMutations(v) == 0}, which
	 * reads the uppass and so reports one arbitrarily chosen MPR -- {@link #pushIfNeeded} breaks ties
	 * with the lowest allowed state. A rearrangement that cannot change the parsimony score can still
	 * flip that count between 0 and 1, which is why block membership is defined from here instead.
	 *
	 * <p>If every internal node of a connected set is mergeable, the running intersection makes that
	 * set's root downpass set equal to the intersection of all its arms' sets, nonempty at every
	 * pattern. Every rearrangement of those arms is then free at every internal edge and leaves the
	 * root set -- hence everything above it -- untouched.
	 */
	public boolean isMergeable(final int nodeNr) {
		return disjointPatterns[nodeNr] == 0;
	}

	/**
	 * How many patterns this node's children's downpass sets fail to intersect at. Zero is exactly
	 * {@link #isMergeable}; a positive count marks a node the free-block decomposition stops at.
	 *
	 * <p>Exposed for the odd-arm extension, which admits such a node to the block above it so that
	 * its two children enter the rearrangement as separate arms rather than riding along as one
	 * fixed subtree. Like {@link #isMergeable} this is the tie-break-free downpass quantity, not the
	 * uppass per-edge count from {@link #getParsimonyEdgeMutations}.
	 */
	public int getDisjointPatterns(final int nodeNr) {
		return disjointPatterns[nodeNr];
	}

	/** Scratch for {@link #armsAreFree}: running intersections from the left and from the right. */
	private byte[] armPrefix = new byte[0];
	private byte[] armSuffix = new byte[0];

	/**
	 * Whether splitting one arm of an already-free block into its two children leaves every
	 * arrangement costing the same. {@code others} are the block's remaining arms; {@code c1} and
	 * {@code c2} are the children of the arm being split.
	 *
	 * <p>Write {@code T} for the intersection of the others. A free block has {@code T} meeting the
	 * split arm at every pattern, and that is the whole condition:
	 *
	 * <ul>
	 * <li>Where {@code c1} and {@code c2} intersect, Fitch makes the old arm {@code c1 &cap; c2},
	 *     so {@code T} still meets both and every arm shares a state -- cost zero, any order.</li>
	 * <li>Where they are disjoint, the old arm was {@code c1 &cup; c2}, so {@code T} meets one of
	 *     them, say {@code c1}. Then every other arm meets {@code c1} too, and the only disjoint
	 *     pairs are {@code (c1,c2)} and {@code (c2, other)}. Either way {@code c2} pays once and
	 *     everything afterwards intersects -- cost one, any order.</li>
	 * </ul>
	 *
	 * <p>What this does <i>not</i> license is splitting a second arm of the same block. Two split
	 * arms can supply two independently disjoint pairs, and then the order decides the score -- the
	 * symptom being a parsimony score that falls by one. One split per block is the load-bearing
	 * part, not any property of the odd arm itself.
	 */
	public boolean splitStaysFree(final int[] others, final int otherCount, final int c1, final int c2) {
		for (int p = parsimonyFrom; p < parsimonyTo; p++) {
			final byte a = down[c1][p];
			final byte b = down[c2][p];
			byte t = (byte) 0xF;
			byte any = 0;
			for (int i = 0; i < otherCount; i++) {
				final byte o = down[others[i]][p];
				t &= o;
				any |= o;
			}
			if (t == 0) {
				return false;                       // the others do not even agree: not a free block
			}
			if ((a & b) != 0) {
				// Fitch makes the old arm a & b, and every arm still shares a state. Each merge is an
				// intersection, so both the cost and the block root's set are order-independent.
				if ((t & a & b) == 0) {
					return false;
				}
				continue;
			}
			// A disjoint pattern. The old arm was a | b, which the block met, so t reaches one of the
			// two. The cost is one whichever way they are joined -- but the block ROOT's set is only
			// order-independent when it cannot reach both, and that needs the other arms to carry a
			// single state between them. If they are ambiguous here, a change already sits inside
			// them, so this pattern is a homoplasy, and then (c1,c2) joined together leaves
			// (c1|c2)&t while c2 joined elsewhere leaves c1&t -- a different set above the block,
			// and a different score for the rest of the tree.
			if ((t & (a | b)) == 0) {
				return false;                       // the block was not free with this arm either
			}
			if ((any & (any - 1)) != 0) {
				return false;                       // two or more states among the others: homoplasy
			}
		}
		return true;
	}

	/**
	 * Marks the arms that must carry a parsimony change on their own edge: {@code odd[i]} is set when
	 * at some pattern the other arms' downpass sets share a state and arm {@code i}'s set holds none
	 * of it. In a block where every arm shares a state at every pattern none is marked; with a
	 * split arm, the one holding the state the rest lack is. Depends only on the arms' own sets, which
	 * a rearrangement of the block does not touch, so the marks are the same before and after.
	 */
	public void markOddArms(final int[] armNodeNrs, final int armCount, final boolean[] odd) {
		java.util.Arrays.fill(odd, 0, armCount, false);
		if (armCount < 2) {
			return;
		}
		if (armPrefix.length < armCount) {
			armPrefix = new byte[armCount];
			armSuffix = new byte[armCount];
		}
		for (int p = parsimonyFrom; p < parsimonyTo; p++) {
			byte run = (byte) 0xF;
			for (int i = 0; i < armCount; i++) {
				armPrefix[i] = run;
				run &= down[armNodeNrs[i]][p];
			}
			if (run != 0) {
				continue;                       // every arm shares a state: nobody pays here
			}
			run = (byte) 0xF;
			for (int i = armCount - 1; i >= 0; i--) {
				armSuffix[i] = run;
				run &= down[armNodeNrs[i]][p];
			}
			for (int i = 0; i < armCount; i++) {
				// the others' intersection has to be non-empty: once the odd arm is among "the others"
				// it is empty for everyone else, and an empty set is disjoint from anything
				final byte others = (byte) (armPrefix[i] & armSuffix[i]);
				if (others != 0 && (down[armNodeNrs[i]][p] & others) == 0) {
					odd[i] = true;
				}
			}
		}
	}

	/**
	 * Whether a set of arms can be joined in any order for the same parsimony cost -- the test that
	 * decides whether a block is actually free.
	 *
	 * <p>At each pattern one of two things has to hold. Either every arm's downpass set shares a
	 * state, in which case every arrangement costs nothing here. Or exactly one arm is disjoint from
	 * the intersection of all the others <i>and</i> from each of them individually, in which case
	 * every arrangement costs exactly one: that arm pays wherever it joins, and the set it leaves
	 * behind is the others' intersection whatever order they came in.
	 *
	 * <p>The second clause is the one that is easy to drop and costly to lose. Two arms that miss
	 * the common intersection but share a state with each other are cheaper as siblings than apart,
	 * so the score would depend on the arrangement -- and since the cheaper arrangement is the one
	 * the move can wander into, the symptom is a parsimony score that quietly falls by one.
	 *
	 * <p>Linear in the arms per pattern, through a running intersection from each end, so the
	 * "all but me" intersection is a single AND rather than a rescan.
	 */
	public boolean armsAreFree(final int[] armNodeNrs, final int armCount) {
		if (armCount < 2) {
			return true;
		}
		if (armPrefix.length < armCount) {
			armPrefix = new byte[armCount];
			armSuffix = new byte[armCount];
		}
		for (int p = parsimonyFrom; p < parsimonyTo; p++) {
			byte all = down[armNodeNrs[0]][p];
			for (int i = 1; i < armCount; i++) {
				all &= down[armNodeNrs[i]][p];
			}
			if (all != 0) {
				continue;                       // every arm shares a state: free at this pattern
			}
			byte run = (byte) 0xF;
			for (int i = 0; i < armCount; i++) {
				armPrefix[i] = run;
				run &= down[armNodeNrs[i]][p];
			}
			run = (byte) 0xF;
			for (int i = armCount - 1; i >= 0; i--) {
				armSuffix[i] = run;
				run &= down[armNodeNrs[i]][p];
			}
			int odd = -1;
			for (int i = 0; i < armCount; i++) {
				final byte others = (byte) (armPrefix[i] & armSuffix[i]);
				if (others == 0) {
					return false;               // the rest do not agree either: nothing is invariant
				}
				if ((down[armNodeNrs[i]][p] & others) == 0) {
					if (odd >= 0) {
						return false;           // two disjoint arms: the pairing starts to matter
					}
					odd = i;
				}
			}
			if (odd < 0) {
				return false;                   // no arm is the odd one out, yet none intersect
			}
			final byte mine = down[armNodeNrs[odd]][p];
			for (int j = 0; j < armCount; j++) {
				if (j != odd && (mine & down[armNodeNrs[j]][p]) != 0) {
					return false;               // cheaper beside that arm than away from it
				}
			}
		}
		return true;
	}

	/**
	 * Bring the reconstruction in line with whatever the tree currently is.
	 *
	 * <p>Needed because this class does not override {@code store()}/{@code restore()}: after a
	 * rejected proposal BEAST puts the tree back but leaves {@code down}, {@code up} and
	 * {@code edgeMut} describing the tree that was rejected. A caller that reads the reconstruction at
	 * the start of a proposal -- rather than after {@link #calculateLogP()}, which is where the
	 * refresh normally happens -- would otherwise be reading the wrong topology's counts, and for an
	 * operator whose proposal density depends on them that is not a degradation but a bug.
	 *
	 * <p>Safe to call mid-proposal: {@link #refresh()} rebuilds the links and diffs them against the
	 * previous ones rather than trusting a flag, so it cannot go stale, and everything it touches is
	 * derived state that is never part of the store/restore snapshot.
	 */
	public void syncParsimony() {
		refreshIfIdle();
	}

	@Override
	public double[] getTargetWeights(final int fromNodeNr, final List<Node> toNodeNrs) {
		refreshIfIdle();
		final int n = toNodeNrs.size();
		final double[] out = new double[n];
		final byte[] a = down[fromNodeNr];
		for (int k = 0; k < n; k++) {
			out[k] = 1 / (minWeight + parsimonyDistance.disjoint(a, down[toNodeNrs.get(k).getNr()], parsimonyFrom, parsimonyTo) * targetScale);
		}
		return out;
	}

	@Override
	public double[] getTargetWeightsInteger(final int fromNodeNr, final List<Integer> toNodeNrs) {
		refreshIfIdle();
		final int n = toNodeNrs.size();
		final double[] out = new double[n];
		final byte[] a = down[fromNodeNr];
		for (int k = 0; k < n; k++) {
			out[k] = 1 / (minWeight + parsimonyDistance.disjoint(a, down[toNodeNrs.get(k)], parsimonyFrom, parsimonyTo) * targetScale);
		}
		return out;
	}


	// ------------------------------------------------------------------ diagnostics

	/** Total changes over all edges: the parsimony score of the tree on this partition. */
	public int parsimonyScore() {
		refreshIfIdle();
		int total = 0;
		for (int v = 0; v < edgeMut.length; v++) {
			if (v != root) {
				total += edgeMut[v];
			}
		}
		return total;
	}

	/**
	 * Recompute everything from scratch and compare, so a run with {@code validate="true"} fails on the
	 * spot if the incremental maintenance has drifted.
	 */
	private void checkAgainstFullRebuild(final int nodes) {
		final byte[][] keepDown = down;
		final byte[][] keepUp = up;
		final int[] keepEdge = edgeMut;
		final int[] keepHom = edgeHom;
		final int[] keepDisjoint = disjointPatterns;
		down = newDown(nodes);
		up = new byte[nodes][patterns];
		edgeMut = new int[nodes];
		edgeHom = new int[nodes];
		disjointPatterns = new int[nodes];
		fullBuild(nodes);
		for (int v = 0; v < nodes; v++) {
			if (v != root && edgeMut[v] != keepEdge[v]) {
				final int fresh = edgeMut[v];
				down = keepDown;
				up = keepUp;
				edgeMut = keepEdge;
				edgeHom = keepHom;
				disjointPatterns = keepDisjoint;
				throw new IllegalStateException("parsimony edge count drifted at node " + v
						+ ": incremental " + keepEdge[v] + ", rebuilt " + fresh);
			}
			if (v != root && edgeHom[v] != keepHom[v]) {
				final int fresh = edgeHom[v];
				down = keepDown;
				up = keepUp;
				edgeMut = keepEdge;
				edgeHom = keepHom;
				disjointPatterns = keepDisjoint;
				throw new IllegalStateException("parsimony homoplastic edge count drifted at node "
						+ v + ": incremental " + keepHom[v] + ", rebuilt " + fresh);
			}
			if (disjointPatterns[v] != keepDisjoint[v]) {
				final int fresh = disjointPatterns[v];
				down = keepDown;
				up = keepUp;
				edgeMut = keepEdge;
				edgeHom = keepHom;
				disjointPatterns = keepDisjoint;
				throw new IllegalStateException("parsimony disjoint-pattern count drifted at node " + v
						+ ": incremental " + keepDisjoint[v] + ", rebuilt " + fresh);
			}
			if (!Arrays.equals(down[v], keepDown[v])) {
				down = keepDown;
				up = keepUp;
				edgeMut = keepEdge;
				edgeHom = keepHom;
				disjointPatterns = keepDisjoint;
				throw new IllegalStateException("parsimony downpass set drifted at node " + v);
			}
		}
		down = keepDown;
		up = keepUp;
		edgeMut = keepEdge;
		edgeHom = keepHom;
		disjointPatterns = keepDisjoint;
	}
}
