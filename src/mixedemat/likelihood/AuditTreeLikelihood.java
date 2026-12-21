package mixedemat.likelihood;

import beast.base.core.Description;
import beast.base.core.Log;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeInterface;

import java.lang.reflect.Field;
import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Deque;
import java.util.List;

/**
 * Diagnostic subclass of {@link SubtreePatternTreeLikelihood}: after every evaluation it rebuilds
 * the subtree-pattern layout from scratch and compares it, node by node, against what the
 * incremental machinery left behind. It stops at the first disagreement and prints the node, the
 * array and index that differ, the dirty marking along that node's path to the root, and the
 * sequence of {@code EdgeWeights} hooks the operator used to get there.
 *
 * <p><b>It puts everything back.</b> The rebuild flips {@code activeIndex} for every node and
 * writes into the alternate buffers -- which are exactly the buffers {@code store()}/{@code
 * restore()} rely on, so a rebuild left in place would corrupt the next rejected proposal and the
 * audit would then report its own damage. So every buffer the rebuild can touch is snapshotted
 * first, by reference and by content, and restored afterwards; the inner arrays can be
 * reallocated by the rebuild, which is why the references are put back too. For the same reason
 * this does not recompute the likelihood: that would flip every partials buffer in the core.
 * BEAST's own "Likelihood incorrectly calculated" check already reports the logP, and these lines
 * appear before it.
 *
 * <p>Nothing in the parent is changed. The bookkeeping read here is private there, so it is read
 * reflectively rather than by widening anyone's visibility: same package and the unnamed module,
 * so {@code setAccessible} is allowed.
 *
 * <p>Slow by construction -- a full rebuild and a full deep copy on every evaluation. For
 * debugging only; swap the {@code spec} back to {@link SubtreePatternTreeLikelihood} to run for
 * real.
 */
@Description("SubtreePattern tree likelihood that cross-checks its incremental pattern layout "
		+ "against a full rebuild after every evaluation, restoring the state it inspects. "
		+ "For debugging only, and far slower than the real one.")
public class AuditTreeLikelihood extends SubtreePatternTreeLikelihood {

	private int[] activeIndexF;
	private int[] activeMutationsIndexF;
	private int[][] liveCountF;
	private int[][][] slotF;
	private int[][][] mapF;
	private int[][][] calcForPatternsF;
	private int[][][] mutationsF;
	private byte[][][] consensusF;
	private boolean[] changedF;
	private boolean[] changedChildrenF;
	private boolean[] subtreeDirtyF;
	private int[] dirtyOfF;

	private java.lang.reflect.Field operatorUpdatedField;
	/**
	 * The full rebuild is quadratic-feeling on a 586-taxon tree, so it is opt-in: run with
	 * {@code -DauditRebuild=true} to cross-check the layout on every evaluation. With it off the
	 * cheap checks -- the stale-flag detector and the hook trace -- still run at nearly full speed,
	 * which is what you want to reach a failure thousands of samples in.
	 */
	private static final boolean REBUILD = Boolean.getBoolean("auditRebuild");

	private boolean sawOperatorUpdate = false;
	private int staleFlagCount = 0;

	private long evals = 0;
	private final Deque<String> hooks = new ArrayDeque<>();
	private String prevHooks = "(nothing before the first evaluation)";

	@SuppressWarnings("unchecked")
	private <T> T grab(final String name) {
		try {
			final Field f = SubtreePatternTreeLikelihood.class.getDeclaredField(name);
			f.setAccessible(true);
			return (T) f.get(this);
		} catch (ReflectiveOperationException e) {
			throw new RuntimeException("cannot read " + name + " of the parent: " + e, e);
		}
	}

	@Override
	public void initAndValidate() {
		super.initAndValidate();
		activeIndexF = grab("activeIndex");
		activeMutationsIndexF = grab("activeMutationsIndex");
		liveCountF = grab("liveCount");
		slotF = grab("slot");
		mapF = grab("map");
		calcForPatternsF = grab("calcForPatterns");
		mutationsF = grab("mutations");
		consensusF = grab("consensus");
		changedF = grab("changed");
		changedChildrenF = grab("changedChildren");
		subtreeDirtyF = grab("subtreeDirty");
		dirtyOfF = grab("dirtyOf");
		try {
			operatorUpdatedField = SubtreePatternTreeLikelihood.class.getDeclaredField("operatorUpdated");
			operatorUpdatedField.setAccessible(true);
		} catch (ReflectiveOperationException e) {
			throw new RuntimeException("cannot read operatorUpdated of the parent: " + e, e);
		}
		Log.warning("AUDIT: every evaluation is cross-checked against a full rebuild, and the "
				+ "state is put back afterwards. This is a debugging build and is far slower "
				+ "than the real one.");
	}

	private boolean operatorUpdatedNow() {
		try {
			return operatorUpdatedField.getBoolean(this);
		} catch (IllegalAccessException e) {
			throw new RuntimeException(e);
		}
	}

	@Override
	public double calculateLogP() {
		// The parent clears operatorUpdated only here, at line 554, and sets it only in
		// updateByOperator()/fakeUpdateByOperator(). If it is true on entry without one of those
		// having run for THIS proposal, it leaked from an earlier proposal that never reached
		// calculateLogP -- and the parent then skips refreshTopology()/markAndGetMutationsFlat()
		// on a tree whose layout nobody refreshed.
		final boolean flagOnEntry = operatorUpdatedNow();
		if (flagOnEntry && !sawOperatorUpdate) {
			staleFlagCount++;
			Log.warning("AUDIT: STALE operatorUpdated at evaluation " + (evals + 1)
					+ " (occurrence " + staleFlagCount + ") -- true on entry to calculateLogP, but "
					+ "no updateByOperator() ran for this proposal, so the layout refresh was "
					+ "skipped.\n    hooks since the previous evaluation: "
					+ (hooks.isEmpty() ? "(none)" : String.join(" -> ", hooks))
					+ "\n    hooks before the previous evaluation: " + prevHooks);
		}

		final double incremental = super.calculateLogP();
		evals++;

		final TreeInterface tree = treeInput.get();
		if (!REBUILD) {
			prevHooks = hooks.isEmpty() ? "(none)" : String.join(" -> ", hooks);
			hooks.clear();
			sawOperatorUpdate = false;
			return incremental;
		}
		final int nodes = tree.getNodeCount();

		// --- what the incremental machinery says, on the buffers each node is pointing at ---
		final int[] wasLive = new int[nodes];
		final int[][] wasSlot = new int[nodes][];
		final int[][] wasMap = new int[nodes][];
		final int[] wasActive = activeIndexF.clone();
		for (int n = 0; n < nodes; n++) {
			final int a = activeIndexF[n];
			wasLive[n] = liveCountF[a][n];
			wasSlot[n] = slotF[a][n] == null ? null : slotF[a][n].clone();
			wasMap[n] = mapF[a][n] == null ? null : mapF[a][n].clone();
		}
		// what the dirty marking decided, before the rebuild overwrites it
		final boolean[] wasChanged = changedF.clone();
		final int[] wasDirtyOf = dirtyOfF.clone();

		// --- everything the rebuild can touch, saved by reference and by content ---
		final Snapshot snap = new Snapshot(nodes);

		// --- the ground truth: mark every node changed and walk the tree ---
		updateMutations();

		String first = null;
		int firstNode = -1;
		for (int n = 0; n < nodes && first == null; n++) {
			final int a = activeIndexF[n];
			if (liveCountF[a][n] != wasLive[n]) {
				firstNode = n;
				first = "node " + n + (tree.getNode(n).isLeaf() ? " (leaf)" : "")
						+ " liveCount: had " + wasLive[n] + ", rebuild says " + liveCountF[a][n];
			} else if (!Arrays.equals(wasSlot[n], slotF[a][n])) {
				firstNode = n;
				first = "node " + n + " slot[]: " + firstDiff(wasSlot[n], slotF[a][n]);
			} else if (!Arrays.equals(wasMap[n], mapF[a][n])) {
				firstNode = n;
				first = "node " + n + " map[]: " + firstDiff(wasMap[n], mapF[a][n]);
			}
		}

		// --- put it all back, so the run continues exactly as it would have ---
		snap.restoreInto();
		System.arraycopy(wasActive, 0, activeIndexF, 0, nodes);
		System.arraycopy(wasChanged, 0, changedF, 0, wasChanged.length);

		if (first != null) {
			Log.warning(report(incremental, first, firstNode, wasChanged, wasDirtyOf, tree)
					+ "  operatorUpdated on entry: " + flagOnEntry
					+ "   updateByOperator() ran for this proposal: " + sawOperatorUpdate
					+ "   stale-flag occurrences so far: " + staleFlagCount + "\n");
			throw new IllegalStateException("subtree-pattern layout diverged from a full rebuild");
		}

		prevHooks = hooks.isEmpty() ? "(none)" : String.join(" -> ", hooks);
		hooks.clear();
		sawOperatorUpdate = false;
		logP = incremental;
		return incremental;
	}

	/**
	 * A copy of every buffer {@link #updateMutations()} can write to. Inner arrays are held both
	 * as the reference that was there and as a copy of what was in it, because the rebuild may
	 * either overwrite an array in place or replace it with a longer one.
	 */
	private final class Snapshot {
		private final int[] activeMutations;
		private final int[][] live;
		private final int[][][] slotRef;
		private final int[][][] slotVal;
		private final int[][][] mapRef;
		private final int[][][] mapVal;
		private final int[][][] calcRef;
		private final int[][][] calcVal;
		private final int[][][] mutRef;
		private final int[][][] mutVal;
		private final byte[][][] consRef;
		private final byte[][][] consVal;
		private final double[][] edge;
		private final boolean[] changedChildren;
		private final boolean[] subtreeDirty;

		Snapshot(final int nodes) {
			activeMutations = activeMutationsIndexF.clone();
			live = new int[2][];
			slotRef = new int[2][nodes][];
			slotVal = new int[2][nodes][];
			mapRef = new int[2][nodes][];
			mapVal = new int[2][nodes][];
			calcRef = new int[2][nodes][];
			calcVal = new int[2][nodes][];
			mutRef = new int[2][nodes][];
			mutVal = new int[2][nodes][];
			consRef = new byte[2][nodes][];
			consVal = new byte[2][nodes][];
			edge = new double[2][];
			for (int b = 0; b < 2; b++) {
				live[b] = liveCountF[b].clone();
				edge[b] = edgeMutations[b].clone();
				for (int n = 0; n < nodes; n++) {
					slotRef[b][n] = slotF[b][n];
					slotVal[b][n] = slotF[b][n] == null ? null : slotF[b][n].clone();
					mapRef[b][n] = mapF[b][n];
					mapVal[b][n] = mapF[b][n] == null ? null : mapF[b][n].clone();
					calcRef[b][n] = calcForPatternsF[b][n];
					calcVal[b][n] = calcForPatternsF[b][n] == null ? null : calcForPatternsF[b][n].clone();
					mutRef[b][n] = mutationsF[b][n];
					mutVal[b][n] = mutationsF[b][n] == null ? null : mutationsF[b][n].clone();
					consRef[b][n] = consensusF[b][n];
					consVal[b][n] = consensusF[b][n] == null ? null : consensusF[b][n].clone();
				}
			}
			changedChildren = changedChildrenF.clone();
			subtreeDirty = subtreeDirtyF.clone();
		}

		void restoreInto() {
			System.arraycopy(activeMutations, 0, activeMutationsIndexF, 0, activeMutations.length);
			for (int b = 0; b < 2; b++) {
				System.arraycopy(live[b], 0, liveCountF[b], 0, live[b].length);
				System.arraycopy(edge[b], 0, edgeMutations[b], 0, edge[b].length);
				for (int n = 0; n < slotRef[b].length; n++) {
					slotF[b][n] = put(slotRef[b][n], slotVal[b][n]);
					mapF[b][n] = put(mapRef[b][n], mapVal[b][n]);
					calcForPatternsF[b][n] = put(calcRef[b][n], calcVal[b][n]);
					mutationsF[b][n] = put(mutRef[b][n], mutVal[b][n]);
					consensusF[b][n] = put(consRef[b][n], consVal[b][n]);
				}
			}
			System.arraycopy(changedChildren, 0, changedChildrenF, 0, changedChildren.length);
			System.arraycopy(subtreeDirty, 0, subtreeDirtyF, 0, subtreeDirty.length);
		}

		private int[] put(final int[] ref, final int[] val) {
			if (ref != null && val != null) {
				System.arraycopy(val, 0, ref, 0, val.length);
			}
			return ref;
		}

		private byte[] put(final byte[] ref, final byte[] val) {
			if (ref != null && val != null) {
				System.arraycopy(val, 0, ref, 0, val.length);
			}
			return ref;
		}
	}

	private String report(final double incremental, final String first, final int firstNode,
			final boolean[] wasChanged, final int[] wasDirtyOf, final TreeInterface tree) {
		final StringBuilder sb = new StringBuilder();
		sb.append("AUDIT FAILED at evaluation ").append(evals).append('\n');
		sb.append("  incremental logP ").append(incremental).append('\n');
		sb.append("  first disagreeing node: ").append(first).append('\n');
		if (firstNode >= 0) {
			sb.append("  dirty marking the incremental pass used, along node ").append(firstNode)
					.append("'s path to the root:\n");
			for (Node v = tree.getNode(firstNode); v != null; v = v.getParent()) {
				final int nr = v.getNr();
				sb.append("    node ").append(nr).append(v.isLeaf() ? " leaf " : "      ")
						.append(" changed=").append(wasChanged[nr])
						.append("  dirtyOf=").append(wasDirtyOf[nr])
						.append("  node.isDirty=").append(v.isDirty())
						.append('\n');
				if (v.isRoot()) {
					break;
				}
			}
		}
		sb.append("  hooks before the PREVIOUS evaluation: ").append(prevHooks).append('\n');
		sb.append("  hooks since the previous evaluation, oldest first:\n");
		for (String h : hooks) {
			sb.append("    ").append(h).append('\n');
		}
		return sb.toString();
	}

	private static String firstDiff(final int[] had, final int[] now) {
		if (had == null || now == null) {
			return "one side is null (had " + (had == null ? "null" : String.valueOf(had.length))
					+ ", now " + (now == null ? "null" : String.valueOf(now.length)) + ")";
		}
		if (had.length != now.length) {
			return "length " + had.length + " -> " + now.length;
		}
		for (int i = 0; i < had.length; i++) {
			if (had[i] != now[i]) {
				return "index " + i + ": had " + had[i] + ", rebuild says " + now[i];
			}
		}
		return "equal";
	}

	// --- record what the operator did, so a failure names the sequence that produced it ---

	private void note(final String s) {
		hooks.addLast(s);
		while (hooks.size() > 24) {
			hooks.removeFirst();
		}
	}

	@Override
	public void updateByOperator() {
		note("updateByOperator()");
		sawOperatorUpdate = true;
		super.updateByOperator();
	}

	@Override
	public void updateByOperatorWithoutNode(final int ignore, final List<Integer> nodes) {
		note("updateByOperatorWithoutNode(ignore=" + ignore + ", nodes=" + nodes.size() + ")");
		super.updateByOperatorWithoutNode(ignore, nodes);
	}

	@Override
	public void fakeUpdateByOperator() {
		note("fakeUpdateByOperator()");
		sawOperatorUpdate = true;
		super.fakeUpdateByOperator();
	}

	@Override
	public void beginScratch() {
		note("beginScratch()");
		super.beginScratch();
	}

	@Override
	public void endScratch() {
		note("endScratch()");
		super.endScratch();
	}

	@Override
	public void prestore() {
		note("prestore()");
		super.prestore();
	}

	@Override
	public void reset() {
		note(operatorUpdatedNow() ? "reset() [operatorUpdated still true]" : "reset()");
		super.reset();
	}

	@Override
	public void store() {
		// when operatorUpdated is true the parent's store() snapshots nothing at all -- not
		// likelihoodCore.store(), not storedActiveIndex, not the branch lengths
		note(operatorUpdatedNow() ? "store() [SNAPSHOT SKIPPED: operatorUpdated]" : "store()");
		super.store();
	}

	@Override
	public void restore() {
		note("restore()");
		super.restore();
	}
}
