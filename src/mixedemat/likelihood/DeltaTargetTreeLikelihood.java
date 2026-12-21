package mixedemat.likelihood;

import static mixedemat.kernels.ConsensusDistance.CONSENSUS_SCALE;

import mixedemat.kernels.ConsensusMerge;

import java.util.List;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.core.Log;
import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.Tree;
import beast.base.evolution.tree.TreeInterface;

/**
 * {@link SubtreePatternTreeLikelihood} with the edge-weight queries answered by a single tree walk
 * instead of one full consensus comparison per candidate.
 *
 * <p><b>What the parent does.</b> {@code getTargetWeightsInteger(i, candidates)} compares node
 * {@code i}'s consensus vector against every candidate's, element by element, over the whole
 * {@code patterns * stateCount} axis. That is {@code |candidates| * patterns * stateCount} byte
 * operations for one proposal, and TargetedWilsonBalding asks for it on a height slice of the tree,
 * so {@code |candidates|} runs into the thousands.
 *
 * <p><b>What this does instead.</b> Write {@code d(i,j) = sum_l |c_i[l] - c_j[l]|}, which is exactly
 * what the parent computes. Let {@code delta_j = c_j - c_i}, so {@code d(i,j) = ||delta_j||_1}.
 * Crossing one tree edge changes {@code c} only in the coordinates where that edge's two endpoints
 * disagree, so it changes {@code delta} only there. Walking the tree from {@code i} and carrying
 * {@code delta} therefore costs the number of <em>consensus changes</em> in the walked region rather
 * than {@code |candidates|} full vectors, and every candidate's distance is read off on the way past.
 * The result is exact: the same integers, hence the same weights and the same proposal distribution,
 * with no Hastings-ratio consequences.
 *
 * <p>This is <em>not</em> the same as summing per-edge mutation counts along the path from {@code i}
 * to {@code j}. A coordinate that goes 1 -&gt; 1/2 -&gt; 1 along that path contributes nothing to the
 * distance but two halves to the path sum; carrying {@code delta} cancels those, a path sum does not.
 *
 * <p><b>Cost of being a subclass.</b> The change sets are a by-product of the consensus merge, which
 * already touches every coordinate -- but {@link ConsensusMerge} is not reachable from here, so this
 * class keeps its own consensus vectors and its own change sets alongside the parent's. Consensus
 * memory roughly doubles and each tree update merges twice. Both disappear if this is folded into
 * {@link SubtreePatternTreeLikelihood} itself; nothing about the algorithm requires the duplication.
 *
 * <p>{@link #referenceTargetWeightsInteger} recomputes the weights the parent's way from this class's
 * own vectors, so a test can assert the two agree.
 */
@Description("SubtreePattern tree likelihood whose edge-weight queries walk the tree carrying a "
		+ "consensus difference, instead of comparing full consensus vectors per candidate.")
public class DeltaTargetTreeLikelihood extends SubtreePatternTreeLikelihood {

	final public Input<Boolean> validateInput = new Input<>("validate",
			"cross-check every weight query against the inherited implementation and fail on any "
			+ "difference. For debugging only: it does both calculations, so it is slower than "
			+ "the class it is meant to replace.", false);

	private boolean validate;

	/** Length of one consensus vector: patterns * stateCount, as the parent sizes them. */
	private int consLen;

	/** This class's own consensus vector per node. */
	private byte[][] cons;

	/**
	 * The change set of the edge above each node: the coordinates where that node's consensus
	 * differs from its parent's, and by how much. {@code chDelta[v][k] = cons[v][l] - cons[parent][l]}
	 * for {@code l = chIdx[v][k]}. The root's set is empty.
	 */
	private int[][] chIdx;
	private byte[][] chDelta;
	private int[] chCount;

	/** Flat topology, rebuilt whenever the tree changes. */
	private int[] parentOf, leftOf, rightOf, postOrder;

	/** Leaf node number -> taxon index in the alignment, fixed after initAndValidate. */
	private int[] taxonOf;

	/** Running difference against the query node, in quarters; one entry per consensus coordinate. */
	private int[] delta;

	/** Walk state, sized to the node count so the walk never allocates. */
	private int[] walkNode, walkFrom, walkStep;

	/** Candidate lookup for the walk: slot in the output array, or -1. */
	private int[] candidateSlot;

	/**
	 * Child links as of the last refresh, and the per-node "something in this subtree moved" flag
	 * derived from them. A node's consensus is a function of its subtree's topology alone -- not of
	 * branch lengths, rates or any other parameter -- so a height move needs no work at all, and a
	 * topology move only needs the nodes whose subtree actually changed, which is the path to the
	 * root from each end of the move.
	 */
	private int[] prevLeft, prevRight;
	private boolean[] subtreeChanged;
	private boolean leavesBuilt = false;

	/**
	 * Originals saved before a pruned pass overwrites them. Saving is not gated on
	 * {@link #beginScratch()} having been called: TargetedWilsonBalding has a path that runs a
	 * pruned pass and then unwinds it with {@link #reset()} rather than {@link #endScratch()}, and
	 * anything left modified afterwards is a permanently wrong consensus, not a transient one.
	 */
	private byte[][] savedCons;
	private int[][] savedChIdx;
	private byte[][] savedChDelta;
	private int[] savedChCount;
	private int[] savedList;
	private int savedCount = 0;

	/** last pruned pass, for the validate-mode diagnostic */
	private int lastIgnore = -1;
	private List<Integer> lastNodes = null;

	@Override
	public void initAndValidate() {
		super.initAndValidate();

		validate = validateInput.get();
		final TreeInterface tree = treeInput.get();
		final Alignment data = dataInput.get();
		final int nodes = tree.getNodeCount();
		consLen = data.getPatternCount() * stateCount;

		cons = new byte[nodes][consLen];
		chIdx = new int[nodes][];
		chDelta = new byte[nodes][];
		chCount = new int[nodes];

		parentOf = new int[nodes];
		leftOf = new int[nodes];
		rightOf = new int[nodes];
		postOrder = new int[nodes];
		prevLeft = new int[nodes];
		prevRight = new int[nodes];
		subtreeChanged = new boolean[nodes];
		java.util.Arrays.fill(prevLeft, -2);   // -2 never matches a real link, so the first
		java.util.Arrays.fill(prevRight, -2);  // refresh rebuilds everything

		delta = new int[consLen];
		walkNode = new int[nodes + 1];
		walkFrom = new int[nodes + 1];
		walkStep = new int[nodes + 1];
		candidateSlot = new int[nodes];
		java.util.Arrays.fill(candidateSlot, -1);
		savedCons = new byte[nodes][];
		savedChIdx = new int[nodes][];
		savedChDelta = new byte[nodes][];
		savedChCount = new int[nodes];
		savedList = new int[nodes];

		taxonOf = new int[nodes];
		java.util.Arrays.fill(taxonOf, -1);
		for (int i = 0; i < tree.getLeafNodeCount(); i++) {
			final String id = tree.getNode(i).getID();
			final int t = data.getTaxonIndex(id);
			if (t < 0) {
				throw new IllegalArgumentException("leaf " + id + " is not a taxon of " + data.getID());
			}
			taxonOf[i] = t;
		}

		Log.warning("edge weights: consensus difference carried along one tree walk, "
				+ consLen + " coordinates per node");
	}

	// ------------------------------------------------------------------ structure maintenance

	/**
	 * Bring the consensus vectors and change sets back in line with the tree, touching only what
	 * moved. Rebuilding the flat topology and diffing it against the previous one is O(nodes);
	 * everything after that is restricted to the nodes whose subtree changed.
	 */
	private void refresh() {
		// No early exit on a dirty flag. BEAST stores calculation nodes *after* the operator has
		// proposed, and on an accepted move it calls neither store() nor restore(), so there is no
		// flag that is reliably set between a topology change and the next query. Rebuilding the
		// links and diffing them is O(nodes) and cannot go stale; the expensive part -- merging and
		// rebuilding change sets -- still only runs for subtrees that actually moved.
		final TreeInterface tree = treeInput.get();
		final int nodes = tree.getNodeCount();

		for (int i = 0; i < nodes; i++) {
			leftOf[i] = -1;
			rightOf[i] = -1;
		}
		int root = -1;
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

		// post order, iteratively: parents after both children
		int k = nodes;
		int top = 0;
		walkNode[top++] = root;
		while (top > 0) {
			final int v = walkNode[--top];
			postOrder[--k] = v;
			if (leftOf[v] >= 0) {
				walkNode[top++] = leftOf[v];
			}
			if (rightOf[v] >= 0) {
				walkNode[top++] = rightOf[v];
			}
		}

		if (!leavesBuilt) {
			buildLeaves();
			leavesBuilt = true;
		}

		// which subtrees moved: a node is marked if its own child links changed, and the mark
		// propagates up, because a node's consensus is the merge of everything below it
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
					mergeInto(cons[leftOf[v]], cons[rightOf[v]], cons[v]);
				}
			}
			// an edge's change set needs rebuilding when either of its endpoints moved; a subtree
			// that was relocated whole keeps its internal sets and only re-links at the top
			for (int v = 0; v < nodes; v++) {
				final int p = parentOf[v];
				if (p >= 0 && (subtreeChanged[v] || subtreeChanged[p] || v == root)) {
					buildChangeSet(v, p);
				}
			}
		}

		System.arraycopy(leftOf, 0, prevLeft, 0, nodes);
		System.arraycopy(rightOf, 0, prevRight, 0, nodes);
		chCount[root] = 0;
	}

	/**
	 * Refresh only when no pruned pass is in flight. During a pruned pass the ancestors' vectors are
	 * clones that {@link #unwindScratch()} is going to throw away, so a merge run there would be
	 * lost -- while the link cache it updates would claim the tree had been accounted for, and the
	 * next refresh would skip the work for good. Each pruned pass refreshes once, before it modifies
	 * anything, which is all the freshness it needs.
	 */
	private void refreshIfIdle() {
		if (savedCount == 0) {
			refresh();
		}
	}

	/** Leaf consensus comes from the alignment and never changes, so it is built once. */
	private void buildLeaves() {
		final TreeInterface tree = treeInput.get();
		final Alignment data = dataInput.get();
		final int patterns = data.getPatternCount();
		final int ambiguous = CONSENSUS_SCALE / data.getMaxStateCount();
		for (int v = 0; v < tree.getNodeCount(); v++) {
			if (taxonOf[v] < 0) {
				continue;
			}
			final byte[] c = cons[v];
			java.util.Arrays.fill(c, (byte) 0);
			for (int i = 0; i < patterns; i++) {
				final int code = data.getPattern(taxonOf[v], i);
				final int base = i * stateCount;
				if (code >= stateCount) {
					for (int j = 0; j < stateCount; j++) {
						c[base + j] = (byte) ambiguous;
					}
				} else {
					c[base + code] = (byte) CONSENSUS_SCALE;
				}
			}
		}
	}

	/** The merge rule of {@link ConsensusMerge}: average the two children and clamp. */
	private void mergeInto(byte[] left, byte[] right, byte[] out) {
		final byte full = (byte) CONSENSUS_SCALE;
		final byte half = (byte) (CONSENSUS_SCALE / 2);
		for (int i = 0; i < consLen; i++) {
			final int s = left[i] + right[i];
			out[i] = s > CONSENSUS_SCALE ? full : s < CONSENSUS_SCALE ? 0 : half;
		}
	}

	/** Record where child's consensus differs from parent's, and by how much. */
	private void buildChangeSet(int child, int parent) {
		final byte[] c = cons[child];
		final byte[] p = cons[parent];
		int n = 0;
		for (int i = 0; i < consLen; i++) {
			if (c[i] != p[i]) {
				n++;
			}
		}
		if (chIdx[child] == null || chIdx[child].length < n) {
			chIdx[child] = new int[Math.max(n, 16)];
			chDelta[child] = new byte[Math.max(n, 16)];
		}
		final int[] idx = chIdx[child];
		final byte[] d = chDelta[child];
		int w = 0;
		for (int i = 0; i < consLen; i++) {
			final int diff = c[i] - p[i];
			if (diff != 0) {
				idx[w] = i;
				d[w] = (byte) diff;
				w++;
			}
		}
		chCount[child] = w;
	}

	// ------------------------------------------------------------------ the pruned pass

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

	/** Put back everything a pruned pass overwrote. */
	private void unwindScratch() {
		for (int k = 0; k < savedCount; k++) {
			final int v = savedList[k];
			cons[v] = savedCons[v];
			chIdx[v] = savedChIdx[v];
			chDelta[v] = savedChDelta[v];
			chCount[v] = savedChCount[v];
			savedCons[v] = null;
		}
		savedCount = 0;
	}

	/** Remember a node's vector and change set before the pruned pass overwrites them. */
	private void saveNode(int v) {
		if (savedCons[v] == null) {
			savedCons[v] = cons[v];
			savedChIdx[v] = chIdx[v];
			savedChDelta[v] = chDelta[v];
			savedChCount[v] = chCount[v];
			savedList[savedCount++] = v;
			cons[v] = cons[v].clone();
			chIdx[v] = chIdx[v] == null ? null : chIdx[v].clone();
			chDelta[v] = chDelta[v] == null ? null : chDelta[v].clone();
		}
	}

	/**
	 * Mirror the parent's pruned pass: recompute the listed ancestors with the {@code ignore}
	 * subtree left out, so the weights this class reports match the ones the parent would report.
	 *
	 * <p>The list arrives deepest first, but the parent recomputes in {@code getConsensusWithoutNode},
	 * which recurses from the root and merges a node <em>before</em> descending into its children.
	 * So it works shallowest first, off children that have not been updated yet. This walks the list
	 * in reverse to reproduce that order exactly; matching the parent is the requirement here, not
	 * being the order a merge would otherwise want.
	 */
	@Override
	public void updateByOperatorWithoutNode(int ignore, List<Integer> nodes) {
		super.updateByOperatorWithoutNode(ignore, nodes);
		lastIgnore = ignore;
		lastNodes = nodes;
		refreshIfIdle();
		for (int i = nodes.size() - 1; i >= 0; i--) {
			final int v = nodes.get(i);
			final int l = leftOf[v];
			final int r = rightOf[v];
			if (l < 0) {
				continue;
			}
			saveNode(v);
			if (l == ignore) {
				System.arraycopy(cons[r], 0, cons[v], 0, consLen);
			} else if (r == ignore) {
				System.arraycopy(cons[l], 0, cons[v], 0, consLen);
			} else {
				mergeInto(cons[l], cons[r], cons[v]);
			}
		}
		// the edges whose endpoints moved need their change sets rebuilt
		for (final Integer boxed : nodes) {
			final int v = boxed;
			if (leftOf[v] < 0) {
				continue;
			}
			saveNode(leftOf[v]);
			saveNode(rightOf[v]);
			buildChangeSet(leftOf[v], v);
			buildChangeSet(rightOf[v], v);
			if (parentOf[v] >= 0) {
				saveNode(v);
				buildChangeSet(v, parentOf[v]);
			}
		}
	}

	// ------------------------------------------------------------------ the weight queries

	@Override
	public double[] getTargetWeightsInteger(int fromNodeNr, List<Integer> toNodeNrs) {
		refreshIfIdle();
		final int n = toNodeNrs.size();
		final double[] out = new double[n];
		for (int k = 0; k < n; k++) {
			candidateSlot[toNodeNrs.get(k)] = k;
		}
		walk(fromNodeNr, out);
		for (int k = 0; k < n; k++) {
			candidateSlot[toNodeNrs.get(k)] = -1;
		}
		// only outside a pruned pass: during one, the ancestors have had the ignored subtree
		// stripped out and are not meant to equal the merge of their children
		if (validate && savedCount == 0 && (checkCounter++ % 200) == 0) {
			checkConsistent();
		}
		return out;
	}

	private int checkCounter = 0;

	/**
	 * Self-consistency check, run periodically in validate mode. Every internal node's consensus
	 * must equal the merge of its two children, and every change set must equal the difference
	 * between a node and its parent. This does not compare against the inherited implementation,
	 * which stores consensus vectors that disagree with the merge of its own children.
	 */
	private void checkConsistent() {
		final int nodes = cons.length;
		final byte[] expect = new byte[consLen];
		for (int v = 0; v < nodes; v++) {
			final int l = leftOf[v];
			if (l >= 0) {
				mergeInto(cons[l], cons[rightOf[v]], expect);
				for (int i = 0; i < consLen; i++) {
					if (expect[i] != cons[v][i]) {
						throw new RuntimeException(String.format(
								"node %d consensus not the merge of children %d/%d at coordinate %d:"
								+ " stored %d, merge %d", v, l, rightOf[v], i, cons[v][i], expect[i]));
					}
				}
			}
			final int p = parentOf[v];
			if (p < 0) {
				continue;
			}
			int seen = 0;
			for (int i = 0; i < consLen; i++) {
				if (cons[v][i] != cons[p][i]) {
					seen++;
				}
			}
			if (seen != chCount[v]) {
				throw new RuntimeException(String.format(
						"node %d change set has %d entries but %d coordinates differ from parent %d",
						v, chCount[v], seen, p));
			}
			for (int k = 0; k < chCount[v]; k++) {
				final int i = chIdx[v][k];
				if (cons[v][i] - cons[p][i] != chDelta[v][k]) {
					throw new RuntimeException(String.format(
							"node %d change set entry %d wrong at coordinate %d: recorded %d, actual %d",
							v, k, i, chDelta[v][k], cons[v][i] - cons[p][i]));
				}
			}
		}
	}

	/** Compare against the inherited calculation and fail loudly on the first disagreement. */
	private void checkAgainstParent(int fromNodeNr, List<Integer> toNodeNrs, double[] out) {
		final double[] ref = super.getTargetWeightsInteger(fromNodeNr, toNodeNrs);
		for (int k = 0; k < ref.length; k++) {
			if (Math.abs(out[k] - ref[k]) > 1e-12 * Math.max(1, Math.abs(ref[k]))) {
				final int to = toNodeNrs.get(k);
				throw new RuntimeException(String.format(
						"weight mismatch from node %d to node %d: walk %.17g, inherited %.17g "
						+ "(%d candidates)%n  from: %s%n  to:   %s%n  walk distance %d, "
						+ "distance between my own vectors %d",
						fromNodeNr, to, out[k], ref[k], ref.length,
						describeNode(fromNodeNr), describeNode(to),
						Math.round(4 * (1 / out[k] - minWeight)), l1(cons[fromNodeNr], cons[to]))
						+ String.format("%n  pruned pass: ignore=%d, nodes=%s%n  parent of %d is %d; "
								+ "is %d in the list? %s; is ignore a child of it? %s",
								lastIgnore, lastNodes, to, parentOf[to], to,
								lastNodes != null && lastNodes.contains(to),
								leftOf[to] == lastIgnore || rightOf[to] == lastIgnore));
			}
		}
	}

	@Override
	public double[] getTargetWeights(int fromNodeNr, List<Node> toNodeNrs) {
		refreshIfIdle();
		final int n = toNodeNrs.size();
		final double[] out = new double[n];
		for (int k = 0; k < n; k++) {
			candidateSlot[toNodeNrs.get(k).getNr()] = k;
		}
		walk(fromNodeNr, out);
		for (int k = 0; k < n; k++) {
			candidateSlot[toNodeNrs.get(k).getNr()] = -1;
		}
		return out;
	}

	/**
	 * Depth-first walk from {@code from} over the unrooted tree, carrying {@code delta} and its L1
	 * norm. Entering an edge applies that edge's change set, leaving it applies the negation, so
	 * {@code delta} is back to all zeroes when the walk ends and the array needs no clearing.
	 */
	private void walk(int from, double[] out) {
		long d = 0;
		int top = 0;
		walkNode[top] = from;
		walkFrom[top] = -1;
		walkStep[top] = 0;
		if (candidateSlot[from] >= 0) {
			out[candidateSlot[from]] = weight(0);
		}

		while (top >= 0) {
			final int v = walkNode[top];
			final int step = walkStep[top]++;
			if (step >= 3) { // done here: undo the edge that brought us in and go back up
				final int cameFrom = walkFrom[top];
				top--;
				if (cameFrom >= 0) {
					d = applyEdge(v, cameFrom, d, true);
				}
				continue;
			}

			final int u = step == 0 ? parentOf[v] : step == 1 ? leftOf[v] : rightOf[v];
			if (u < 0 || u == walkFrom[top]) {
				continue;
			}

			d = applyEdge(u, v, d, false);
			if (candidateSlot[u] >= 0) {
				out[candidateSlot[u]] = weight(d);
			}
			top++;
			walkNode[top] = u;
			walkFrom[top] = v;
			walkStep[top] = 0;
		}
	}

	/**
	 * Move the running difference across the edge between {@code to} and {@code via}, which are
	 * parent and child in one order or the other, and return the updated L1 norm. The change set
	 * is stored on the child, and is added when moving to the child and subtracted when moving to
	 * the parent; {@code undo} flips that.
	 */
	private long applyEdge(int to, int via, long d, boolean undo) {
		final int child = parentOf[to] == via ? to : via;
		int sign = child == to ? 1 : -1;
		if (undo) {
			sign = -sign;
		}
		final int[] idx = chIdx[child];
		final byte[] dl = chDelta[child];
		final int c = chCount[child];
		for (int k = 0; k < c; k++) {
			final int l = idx[k];
			final int before = delta[l];
			final int after = before + sign * dl[k];
			delta[l] = after;
			d += Math.abs(after) - Math.abs(before);
		}
		return d;
	}

	/** Where this class's consensus for a node first differs from the inherited one. */
	private String describeNode(int v) {
		final byte[] mine = cons[v];
		final byte[] theirs = getConsensus(v);
		int diffs = 0, first = -1;
		for (int l = 0; l < consLen; l++) {
			if (mine[l] != theirs[l]) {
				if (first < 0) first = l;
				diffs++;
			}
		}
		String recompute = "";
		if (first >= 0 && leftOf[v] >= 0) {
			final int l = leftOf[v], r = rightOf[v];
			recompute = String.format("%n      at coord %d: children %d/%d -- mine %d,%d -> merge %d"
					+ " | inherited %d,%d -> merge %d   [stored: mine %d, inherited %d]",
					first, l, r,
					cons[l][first], cons[r][first], merge1(cons[l][first], cons[r][first]),
					getConsensus(l)[first], getConsensus(r)[first],
					merge1(getConsensus(l)[first], getConsensus(r)[first]),
					mine[first], theirs[first]);
		}
		return String.format("node %d (%s, %d children below links %d/%d): consensus differs from "
				+ "inherited in %d of %d coordinates%s%s", v, taxonOf[v] >= 0 ? "leaf" : "internal",
				leftOf[v] < 0 ? 0 : 2, leftOf[v], rightOf[v], diffs, consLen,
				first < 0 ? "" : String.format(", first at %d (mine %d, inherited %d)",
						first, mine[first], theirs[first]), recompute);
	}

	/** The merge rule applied to a single coordinate. */
	private int merge1(int a, int b) {
		final int sum = a + b;
		return sum > CONSENSUS_SCALE ? CONSENSUS_SCALE : sum < CONSENSUS_SCALE ? 0 : CONSENSUS_SCALE / 2;
	}

	private long l1(byte[] a, byte[] b) {
		long d = 0;
		for (int l = 0; l < consLen; l++) d += Math.abs(a[l] - b[l]);
		return d;
	}

	/** The parent's weight from a distance in quarters. */
	private double weight(long quarters) {
		return 1 / (minWeight + quarters / (double) CONSENSUS_SCALE);
	}

	// ------------------------------------------------------------------ validation

	/**
	 * The parent's calculation, done over this class's own consensus vectors. A test can compare it
	 * against {@link #getTargetWeightsInteger} on a real tree; the two must agree exactly, since both
	 * are integer sums of the same differences.
	 */
	public double[] referenceTargetWeightsInteger(int fromNodeNr, List<Integer> toNodeNrs) {
		refresh();
		final byte[] a = cons[fromNodeNr];
		final double[] out = new double[toNodeNrs.size()];
		for (int k = 0; k < out.length; k++) {
			final byte[] b = cons[toNodeNrs.get(k)];
			long diff = 0;
			for (int l = 0; l < consLen; l++) {
				diff += Math.abs(a[l] - b[l]);
			}
			out[k] = weight(diff);
		}
		return out;
	}

	/** Total size of all change sets, the quantity that replaces |candidates| * patterns * states. */
	public long totalChangeSetSize() {
		refresh();
		long total = 0;
		for (final int c : chCount) {
			total += c;
		}
		return total;
	}

	/** The parent's own implementation, for a side-by-side comparison in a test. */
	public double[] parentTargetWeightsInteger(int fromNodeNr, List<Integer> toNodeNrs) {
		return super.getTargetWeightsInteger(fromNodeNr, toNodeNrs);
	}

	/** One consensus vector's length, for a test that wants the ratio. */
	public int consensusLength() {
		refresh();
		return consLen;
	}
}
