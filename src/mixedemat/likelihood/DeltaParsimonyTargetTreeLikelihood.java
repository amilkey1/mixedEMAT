package mixedemat.likelihood;

import mixedemat.kernels.ChangeScan;

import java.util.Arrays;
import java.util.List;

import beast.base.core.Description;
import beast.base.core.Log;
import beast.base.evolution.tree.Node;

/**
 * {@link ParsimonyTargetTreeLikelihood} with the target distances computed by one tree traversal
 * instead of one full-width comparison per candidate.
 *
 * <p><b>What the parent does.</b> {@code getTargetWeights(from, candidates)} answers, for every
 * candidate {@code j}, the number of patterns at which the Fitch downpass sets of {@code from} and
 * {@code j} share no state:
 *
 * <pre>    d(from, j) = #{ i : down[from][i] &amp; down[j][i] == 0 }</pre>
 *
 * It evaluates that from scratch for each candidate, so a sweep costs
 * {@code |candidates| * patterns} byte comparisons against the same fixed left operand.
 *
 * <p><b>What this does instead.</b> {@code down[from]} is fixed for the whole sweep, so the count
 * is a sum of independent per-pattern indicators and only the patterns whose set actually changes
 * can move it. Crossing one tree edge changes {@code down} only where the two endpoints disagree.
 * So the traversal carries a working copy {@code cur} of the right operand and a running count
 * {@code d}, and on each edge touches only that edge's disagreeing patterns, swapping the
 * indicator:
 *
 * <pre>    d += ((a[i] &amp; now) == 0 ? 1 : 0) - ((a[i] &amp; cur[i]) == 0 ? 1 : 0);  cur[i] = now;</pre>
 *
 * A depth-first walk from {@code from} that undoes each edge as it pops therefore visits every node
 * with {@code d} exactly equal to the parent's distance, at a cost of the total number of
 * disagreements in the walked region rather than {@code |candidates| * patterns}.
 *
 * <p><b>This is exact, not an approximation.</b> The same integers come out, so the weights, the
 * proposal distribution and the Hastings ratios are unchanged; set {@code -DdeltaParsimonyValidate}
 * to have every sweep cross-checked against the parent's direct computation.
 *
 * <p>Note what it is <i>not</i>: summing the per-edge mutation counts along the path from
 * {@code from} to {@code j}. That is a different quantity -- a coordinate that goes {A} to {A,C}
 * and back to {A} contributes two changes to a path sum and nothing to this distance.
 *
 * <p><b>Cost of the bookkeeping.</b> Each non-root node keeps the list of patterns at which its own
 * downpass set differs from its parent's, with both values. Those lists are rebuilt only where
 * {@code refresh()} found the topology or the sets moved -- the parent already computes
 * {@code subtreeChanged} for exactly that -- and, during a pruned pass, for the nodes whose sets
 * {@code updateByOperatorWithoutNode} patched and for their children. The lists are restored on
 * unwind by rebuilding them from the restored sets, which costs no more than the patch did.
 */
@Description("Parsimony target likelihood whose edge-weight queries walk the tree carrying a "
		+ "running disjoint-pattern count instead of comparing a full state-set vector per candidate")
public class DeltaParsimonyTargetTreeLikelihood extends ParsimonyTargetTreeLikelihood {

	/** Cross-check every sweep against the parent's direct computation. */
	private static final boolean VALIDATE = System.getProperty("deltaParsimonyValidate") != null;

	/** Report how much of a full vector an edge's change set actually is. */
	private static final boolean STATS = System.getProperty("deltaParsimonyStats") != null;
	private int statsLeft = 3;

	// --- per-edge change sets, stored on the child ---

	/** Patterns at which this node's downpass set differs from its parent's. */
	private int[][] chIdx;
	/** This node's set at those patterns. */
	private byte[][] chChild;
	/** Its parent's set at the same patterns. */
	private byte[][] chParent;
	/** How many of each list is in use. */
	private int[] chCount;
	/** The parent the list was built against, so a moved link is noticed even if no set moved. */
	private int[] csParent;
	private boolean csBuilt;

	/** Finds the differing positions. */
	private final ChangeScan changeScan = new ChangeScan();
	/** Shared landing buffer for one scan, so no list is sized by a second pass. */
	private int[] scanIdx;

	// --- the walk ---

	/** The right operand as the walk currently stands. */
	private byte[] cur;
	private int[] walkNode;
	private int[] walkFrom;
	private int[] walkStep;

	/** Distance to each node from the last walk, valid where {@code distStamp} matches. */
	private int[] distOf;
	private int[] distStamp;
	private int stamp;

	/** Nodes whose change sets were rebuilt inside the current pruned pass. */
	private int[] scratchList;
	private boolean[] inScratchList;
	private int scratchCount;

	/** Total change-set size, for reporting how much the traversal actually has to touch. */
	public long totalChangeSetSize() {
		long t = 0;
		for (int v = 0; v < chCount.length; v++) {
			t += chCount[v];
		}
		return t;
	}

	@Override
	public void initAndValidate() {
		super.initAndValidate();
		final int nodes = treeInput.get().getNodeCount();
		chIdx = new int[nodes][];
		chChild = new byte[nodes][];
		chParent = new byte[nodes][];
		chCount = new int[nodes];
		csParent = new int[nodes];
		Arrays.fill(csParent, -2);
		cur = new byte[patterns];
		walkNode = new int[nodes + 1];
		walkFrom = new int[nodes + 1];
		walkStep = new int[nodes + 1];
		distOf = new int[nodes];
		distStamp = new int[nodes];
		scratchList = new int[3 * nodes];
		inScratchList = new boolean[nodes];
		scanIdx = new int[patterns];
		csBuilt = false;
		Log.warning("delta parsimony change scan: " + changeScan.describe());
	}

	// ------------------------------------------------------------------ change-set maintenance

	/**
	 * Record where {@code c}'s downpass set differs from its parent's. Two passes, the first only to
	 * size the lists, so the arrays are grown once and then reused for the rest of the run.
	 */
	private void buildChangeSet(final int c) {
		if (c < 0) {
			return;
		}
		final int p = parentOf[c];
		csParent[c] = p;
		if (p < 0) {
			chCount[c] = 0;
			return;
		}
		final byte[] a = down[c];
		final byte[] b = down[p];
		// one pass into a shared buffer, then a copy of exactly what was found: sizing the lists by a
		// separate counting pass would double the only part of this that costs the full length
		final int w = changeScan.scan(a, b, patterns, scanIdx);
		if (chIdx[c] == null || chIdx[c].length < w) {
			final int cap = Math.max(w, chIdx[c] == null ? 16 : chIdx[c].length * 2);
			chIdx[c] = new int[cap];
			chChild[c] = new byte[cap];
			chParent[c] = new byte[cap];
		}
		final int[] idx = chIdx[c];
		final byte[] cc = chChild[c];
		final byte[] cp = chParent[c];
		System.arraycopy(scanIdx, 0, idx, 0, w);
		for (int k = 0; k < w; k++) {
			final int i = idx[k];
			cc[k] = a[i];
			cp[k] = b[i];
		}
		chCount[c] = w;
	}

	private void rebuildAll() {
		for (int c = 0; c < chCount.length; c++) {
			buildChangeSet(c);
		}
		csBuilt = true;
		if (STATS && statsLeft-- > 0) {
			final long t = totalChangeSetSize();
			System.err.printf("delta parsimony: %d nodes, %d patterns, total change set %d, "
					+ "mean %.1f per edge, %.4f of a full vector%n",
					chCount.length, patterns, t, t / (double) chCount.length,
					t / (double) chCount.length / patterns);
		}
	}

	/**
	 * Rebuild only where it can have moved: a node whose own set moved, a node whose parent's set
	 * moved, and a node that has a different parent than its list was built against. The parent's
	 * {@code refresh()} recomputes {@code subtreeChanged} for every node on every call, so the flags
	 * describe the refresh that just ran rather than some earlier one.
	 */
	private void rebuildChanged() {
		if (!csBuilt || !built) {
			rebuildAll();
			return;
		}
		for (int c = 0; c < chCount.length; c++) {
			final int p = parentOf[c];
			if (p != csParent[c] || subtreeChanged[c] || (p >= 0 && subtreeChanged[p])) {
				buildChangeSet(c);
			}
		}
	}

	@Override
	protected void refreshIfIdle() {
		super.refreshIfIdle();
		if (savedCount == 0) {
			rebuildChanged();
		}
	}

	@Override
	public void updateByOperator() {
		// the parent unwinds the pruned pass itself before refreshing, so the lists patched during it
		// have to be put back here too: refresh() only flags nodes whose links or sets moved, and a
		// node patched by a pruned pass need not be one of those
		super.updateByOperator();
		unwindChangeSets();
		rebuildChanged();
	}

	private void markScratch(final int v) {
		if (v < 0 || inScratchList[v]) {
			return;
		}
		inScratchList[v] = true;
		scratchList[scratchCount++] = v;
	}

	/**
	 * The parent patches {@code down} on the path for the duration of a pruned pass. A patched node's
	 * set is one endpoint of its own edge and of both its children's, so exactly those three lists go
	 * stale; nothing else does, because the links are untouched.
	 */
	@Override
	public void updateByOperatorWithoutNode(final int ignore, final List<Integer> nodes) {
		super.updateByOperatorWithoutNode(ignore, nodes);
		for (int i = 0; i < nodes.size(); i++) {
			final int v = nodes.get(i);
			markScratch(v);
			markScratch(leftOf[v]);
			markScratch(rightOf[v]);
			// rebuilt per call rather than over the whole accumulated list, so repeated calls inside
			// one pruned pass stay linear in what they patched
			buildChangeSet(v);
			buildChangeSet(leftOf[v]);
			buildChangeSet(rightOf[v]);
		}
	}

	/** Put the lists back by rebuilding them from the sets the parent has just restored. */
	private void unwindChangeSets() {
		for (int k = 0; k < scratchCount; k++) {
			final int v = scratchList[k];
			inScratchList[v] = false;
		}
		final int n = scratchCount;
		scratchCount = 0;
		for (int k = 0; k < n; k++) {
			buildChangeSet(scratchList[k]);
		}
	}

	@Override
	public void endScratch() {
		super.endScratch();
		unwindChangeSets();
	}

	@Override
	public void reset() {
		super.reset();
		unwindChangeSets();
	}

	// ------------------------------------------------------------------ the weight queries

	@Override
	public double[] getTargetWeights(final int fromNodeNr, final List<Node> toNodeNrs) {
		refreshIfIdle();
		final int n = toNodeNrs.size();
		walk(fromNodeNr);
		final double[] out = new double[n];
		for (int k = 0; k < n; k++) {
			out[k] = weight(fromNodeNr, toNodeNrs.get(k).getNr());
		}
		if (VALIDATE) {
			check(fromNodeNr, out, toNodeNrs, null);
		}
		return out;
	}

	@Override
	public double[] getTargetWeightsInteger(final int fromNodeNr, final List<Integer> toNodeNrs) {
		refreshIfIdle();
		final int n = toNodeNrs.size();
		walk(fromNodeNr);
		final double[] out = new double[n];
		for (int k = 0; k < n; k++) {
			out[k] = weight(fromNodeNr, toNodeNrs.get(k));
		}
		if (VALIDATE) {
			check(fromNodeNr, out, null, toNodeNrs);
		}
		return out;
	}

	/**
	 * Read one candidate off the last walk. Going through {@code distOf} rather than writing straight
	 * into the output means a node that appears twice in the list is answered twice, and a node the
	 * walk could not reach falls back to the direct computation instead of silently reading a stale
	 * distance.
	 */
	private double weight(final int fromNodeNr, final int to) {
		final int d = distStamp[to] == stamp ? distOf[to]
				: parsimonyDistance.disjoint(down[fromNodeNr], down[to], parsimonyFrom, parsimonyTo);
		return 1 / (minWeight + d * targetScale);
	}

	/**
	 * Depth-first from {@code fromNodeNr}, carrying the right operand and the count, writing the
	 * distance of every node it reaches.
	 */
	private void walk(final int fromNodeNr) {
		final byte[] a = down[fromNodeNr];
		System.arraycopy(a, 0, cur, 0, patterns);

		// a set is empty only if the data left it empty; counting them here rather than assuming zero
		// keeps the walk's answer identical to the direct one in that case too
		int d = 0;
		for (int i = 0; i < patterns; i++) {
			if (a[i] == 0) {
				d++;
			}
		}

		stamp++;
		int top = 0;
		walkNode[0] = fromNodeNr;
		walkFrom[0] = -1;
		walkStep[0] = 0;
		distOf[fromNodeNr] = d;
		distStamp[fromNodeNr] = stamp;

		while (top >= 0) {
			final int u = walkNode[top];
			final int s = walkStep[top]++;
			if (s >= 3) {
				final int back = walkFrom[top];
				top--;
				if (back >= 0) {
					d = applyEdge(a, back, u, d);
				}
				continue;
			}
			final int next = s == 0 ? parentOf[u] : s == 1 ? leftOf[u] : rightOf[u];
			if (next < 0 || next == walkFrom[top]) {
				continue;
			}
			d = applyEdge(a, next, u, d);
			top++;
			walkNode[top] = next;
			walkFrom[top] = u;
			walkStep[top] = 0;
			distOf[next] = d;
			distStamp[next] = stamp;
		}
	}

	/**
	 * Move the working copy from {@code via} to {@code to} across the edge between them and return
	 * the updated count. The change set lives on whichever of the two is the child; the direction
	 * only decides which of the two stored values is written. {@code cur[i]} is read back as the old
	 * value, so an undo is the same code with the roles swapped and needs no separate path.
	 */
	private int applyEdge(final byte[] a, final int to, final int via, int d) {
		final boolean toIsChild = parentOf[to] == via;
		final int child = toIsChild ? to : via;
		final int n = chCount[child];
		final int[] idx = chIdx[child];
		final byte[] vals = toIsChild ? chChild[child] : chParent[child];
		for (int k = 0; k < n; k++) {
			final int i = idx[k];
			final byte now = vals[k];
			final byte was = cur[i];
			// one branch-free indicator swap: (x - 1) >>> 31 is 1 exactly when x is zero
			d += (((a[i] & now) - 1) >>> 31) - (((a[i] & was) - 1) >>> 31);
			cur[i] = now;
		}
		return d;
	}

	// ------------------------------------------------------------------ diagnostics

	private void check(final int fromNodeNr, final double[] out, final List<Node> asNodes,
			final List<Integer> asInts) {
		final byte[] a = down[fromNodeNr];
		final int n = out.length;
		for (int k = 0; k < n; k++) {
			final int to = asNodes != null ? asNodes.get(k).getNr() : asInts.get(k);
			final double want = 1 / (minWeight + parsimonyDistance.disjoint(a, down[to], parsimonyFrom, parsimonyTo) * targetScale);
			if (out[k] != want) {
				throw new RuntimeException("delta parsimony target weight disagrees at candidate " + to
						+ " from " + fromNodeNr + ": walk " + out[k] + " direct " + want);
			}
		}
	}
}
