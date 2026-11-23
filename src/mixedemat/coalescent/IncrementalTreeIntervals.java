package mixedemat.coalescent;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.Tree;
import beast.base.evolution.tree.TreeIntervals;
import beast.base.util.HeapSort;

/**
 * The same intervals as {@code targetedbeast.coalescent.RapidTreeIntervals}, computed
 * incrementally.
 *
 * <p>A proposal moves one or two node heights, so almost everything the rapid version
 * recomputes was already correct. Three things change here:
 *
 * <ol>
 * <li><b>The sort.</b> HeapSort is O(n log n) whatever the input and gains nothing from the
 * array being nearly ordered. The permutation from the last walk is kept and repaired with
 * an insertion pass, which is one comparison per entry when the order did not change at all -
 * the usual case for a scale move, which changes every height but no ranks.</li>
 *
 * <li><b>The allocations.</b> The rapid version allocates times, node numbers and indices on
 * every evaluation, and fills a {@code List<Node>} per interval. Nothing reads those lists,
 * so they are not built; everything else is a field.</li>
 *
 * <li><b>The walk.</b> Events below the lowest changed time are identical, so the walk starts
 * there rather than at zero. Once the event stream rejoins the previous one - every changed
 * rank consumed, same event at the same time with the same history behind it - the whole tail
 * is identical too and the loop stops.</li>
 * </ol>
 *
 * <p>With {@code sampledTipDates} false the sampling times are collected once, as in the rapid
 * version. With it true the tip stream is carried through the same repair-and-compare as the
 * coalescent one, which costs one more linear pass over the tips per evaluation.
 */
@Description("Coalescent intervals updated incrementally from the previous state.")
public class IncrementalTreeIntervals extends TreeIntervals {

	final public Input<Boolean> sampledTipDatesInput = new Input<>("sampledTipDates",
			"re-derive the sampling times on every evaluation, for analyses that estimate tip "
			+ "dates. Leave false when tip dates are fixed, which is the usual case, and the "
			+ "tip stream is collected once at initialisation.", false);

	/** Sampling times in ascending order, as used by the walk currently in intervals[]. */
	protected double[] samplingTimes;

	/** Tip heights in the tree's node order, and the permutation sorting them. Only
	 *  maintained when tip dates are estimated. */
	private double[] tipTimes;
	private int[] tipIndices;

	/** Coalescent slot -> node number. Slot order follows the tree's node array, so it is
	 *  stable across proposals and last call's permutation stays a valid permutation. */
	private int[] nodeNo;

	/** times[indices[r]] of the walk currently held in intervals[], by rank. */
	private double[] prevCoalTime;
	/** Time of each event of that walk, ascending. */
	private double[] prevEventTime;
	/** Coalescents consumed on entry to each event of that walk. */
	private int[] prevCoalNo;

	/** Whether prevCoalTime/prevEventTime/prevCoalNo describe what is in intervals[]. */
	private boolean validWalk = false;

	private double[] storedPrevCoalTime;
	private double[] storedPrevEventTime;
	private int[] storedPrevCoalNo;
	private int[] storedIndices;
	private double[] storedSamplingTimes;
	private int[] storedTipIndices;
	private boolean storedValidWalk = false;

	public IncrementalTreeIntervals() {
		super();
	}

	public IncrementalTreeIntervals(Tree tree) {
		init(tree);
	}

	@Override
	public void initAndValidate() {
		calculateSamplingTimes();
		calculateIntervals();
		intervalsKnown = false;
	}

	/** Builds the tip stream from scratch. Run once at initialisation, and on every
	 *  evaluation that has to start over when tip dates are estimated. */
	private void calculateSamplingTimes() {
		Tree tree = treeInput.get();
		final int leafCount = tree.getLeafNodeCount();

		if (tipTimes == null || tipTimes.length != leafCount) {
			tipTimes = new double[leafCount];
			tipIndices = new int[leafCount];
			samplingTimes = new double[leafCount];
			storedSamplingTimes = new double[leafCount];
			storedTipIndices = new int[leafCount];
		}

		collectSamplingTimes(tree, tipTimes);
		HeapSort.sort(tipTimes, tipIndices);
		for (int r = 0; r < leafCount; r++) {
			samplingTimes[r] = tipTimes[tipIndices[r]];
		}
	}

	@Override
	protected boolean requiresRecalculation() {
		intervalsKnown = false;
		return true;
	}

	@Override
	protected void store() {
		if (validWalk) {
			System.arraycopy(prevCoalTime, 0, storedPrevCoalTime, 0, prevCoalTime.length);
			System.arraycopy(prevEventTime, 0, storedPrevEventTime, 0, prevEventTime.length);
			System.arraycopy(prevCoalNo, 0, storedPrevCoalNo, 0, prevCoalNo.length);
			System.arraycopy(indices, 0, storedIndices, 0, indices.length);
			if (sampledTipDatesInput.get()) {
				System.arraycopy(samplingTimes, 0, storedSamplingTimes, 0, samplingTimes.length);
				System.arraycopy(tipIndices, 0, storedTipIndices, 0, tipIndices.length);
			}
		}
		storedValidWalk = validWalk;
		super.store();
	}

	@Override
	protected void restore() {
		// the parent swaps intervals[] and lineageCounts[] back to the pre-proposal walk,
		// so the arrays describing that walk have to go back with them
		double[] t = storedPrevCoalTime;
		storedPrevCoalTime = prevCoalTime;
		prevCoalTime = t;

		double[] e = storedPrevEventTime;
		storedPrevEventTime = prevEventTime;
		prevEventTime = e;

		int[] c = storedPrevCoalNo;
		storedPrevCoalNo = prevCoalNo;
		prevCoalNo = c;

		int[] i = storedIndices;
		storedIndices = indices;
		indices = i;

		if (sampledTipDatesInput.get()) {
			double[] s = storedSamplingTimes;
			storedSamplingTimes = samplingTimes;
			samplingTimes = s;

			int[] ti = storedTipIndices;
			storedTipIndices = tipIndices;
			tipIndices = ti;
		}

		boolean v = storedValidWalk;
		storedValidWalk = validWalk;
		validWalk = v;

		super.restore();
	}

	@Override
	protected void calculateIntervals() {
		try {
			calculateIntervalsIncremental();
		} catch (IndexOutOfBoundsException e) {
			// the parent reallocates times/indices to nodeCount and uses its own layout,
			// so everything cached here is void afterwards
			validWalk = false;
			super.calculateIntervals();
		}
	}

	private void calculateIntervalsIncremental() {
		final Tree tree = treeInput.get();
		final int nodeCount = tree.getNodeCount();
		final int internalNodeCount = tree.getInternalNodeCount();
		final int leafCount = tree.getLeafNodeCount();
		final boolean sampledTips = sampledTipDatesInput.get();

		final boolean resized = fitArrays(nodeCount, internalNodeCount);

		collectCoalescentTimes(tree, times, nodeNo);

		if (resized || !validWalk) {
			if (sampledTips) {
				calculateSamplingTimes();
			}
			HeapSort.sort(times, indices);
			fullWalk(nodeCount, internalNodeCount);
			return;
		}

		// (1) repair last call's permutation rather than sorting from scratch
		repairOrder(times, indices);

		// (3) the span of coalescent ranks whose time moved
		int firstCoal = 0;
		while (firstCoal < internalNodeCount && times[indices[firstCoal]] == prevCoalTime[firstCoal]) {
			firstCoal++;
		}
		int lastCoal = -1;
		double tLo = Double.POSITIVE_INFINITY;
		if (firstCoal < internalNodeCount) {
			lastCoal = internalNodeCount - 1;
			while (lastCoal > firstCoal && times[indices[lastCoal]] == prevCoalTime[lastCoal]) {
				lastCoal--;
			}
			tLo = Math.min(times[indices[firstCoal]], prevCoalTime[firstCoal]);
		} else {
			firstCoal = -1;
		}

		// the same, for the tip stream, when it can move at all
		int lastSamp = -1;
		if (sampledTips) {
			collectSamplingTimes(tree, tipTimes);
			repairOrder(tipTimes, tipIndices);

			int firstSamp = 0;
			while (firstSamp < leafCount && tipTimes[tipIndices[firstSamp]] == samplingTimes[firstSamp]) {
				firstSamp++;
			}
			if (firstSamp < leafCount) {
				lastSamp = leafCount - 1;
				while (lastSamp > firstSamp && tipTimes[tipIndices[lastSamp]] == samplingTimes[lastSamp]) {
					lastSamp--;
				}
				tLo = Math.min(tLo, Math.min(tipTimes[tipIndices[firstSamp]], samplingTimes[firstSamp]));
				// the walk reads samplingTimes, so bring it up to date before walking
				for (int r = firstSamp; r <= lastSamp; r++) {
					samplingTimes[r] = tipTimes[tipIndices[r]];
				}
			}
		}

		if (firstCoal < 0 && lastSamp < 0) {
			intervalsKnown = true;
			return;
		}

		// first event that can differ: everything strictly below tLo is untouched
		final int eLo = lowerBound(prevEventTime, nodeCount, tLo);
		if (eLo >= nodeCount) {
			intervalsKnown = true;
			return;
		}

		// the walk state on entry to event eLo, read off the previous walk
		int coalNo = prevCoalNo[eLo];
		int sampNo = eLo - coalNo;
		int numLines = lineageCounts[eLo];
		double currTime = eLo > 0 ? prevEventTime[eLo - 1] : 0.0;
		double oldTPrev = currTime;

		double nextCoal = coalNo < internalNodeCount ? times[indices[coalNo]] : Double.POSITIVE_INFINITY;
		double nextSampling = sampNo < leafCount ? samplingTimes[sampNo] : Double.POSITIVE_INFINITY;

		for (int i = eLo; i < nodeCount; i++) {
			final boolean isCoal = nextCoal < nextSampling;
			final double t = isCoal ? nextCoal : nextSampling;

			final double oldT = prevEventTime[i];
			final int oldCoal = prevCoalNo[i];

			// rejoined the previous stream: every changed rank in both streams is already
			// consumed, and this event matches the old one with the same history behind it,
			// so every interval and lineage count above is unchanged
			if (i > eLo && coalNo > lastCoal && sampNo > lastSamp
					&& t == oldT && coalNo == oldCoal && currTime == oldTPrev) {
				break;
			}

			intervals[i] = t - currTime;
			lineageCounts[i] = numLines;
			prevEventTime[i] = t;
			prevCoalNo[i] = coalNo;

			if (isCoal) {
				numLines -= 1;
				coalNo++;
				nextCoal = coalNo < internalNodeCount ? times[indices[coalNo]] : Double.POSITIVE_INFINITY;
			} else {
				numLines += 1;
				sampNo++;
				nextSampling = sampNo < leafCount ? samplingTimes[sampNo] : Double.POSITIVE_INFINITY;
			}

			oldTPrev = oldT;
			currTime = t;
		}

		for (int r = firstCoal; r >= 0 && r <= lastCoal; r++) {
			prevCoalTime[r] = times[indices[r]];
		}

		intervalCount = nodeCount;
		intervalsKnown = true;
	}

	/** The rapid version's walk, kept for the first call and whenever the cache is void. */
	private void fullWalk(int nodeCount, int internalNodeCount) {
		final int leafCount = samplingTimes.length;

		double nextCoal = times[indices[0]];
		double nextSampling = samplingTimes[0];
		int numLines = 0;
		int coalNo = 0;
		int sampNo = 0;
		double currTime = 0.0;

		intervalCount = 0;
		while (intervalCount < nodeCount) {
			final boolean isCoal = nextCoal < nextSampling;
			final double t = isCoal ? nextCoal : nextSampling;

			intervals[intervalCount] = t - currTime;
			lineageCounts[intervalCount] = numLines;
			prevEventTime[intervalCount] = t;
			prevCoalNo[intervalCount] = coalNo;

			if (isCoal) {
				numLines -= 1;
				coalNo++;
				nextCoal = coalNo < internalNodeCount ? times[indices[coalNo]] : Double.POSITIVE_INFINITY;
			} else {
				numLines += 1;
				sampNo++;
				nextSampling = sampNo < leafCount ? samplingTimes[sampNo] : Double.POSITIVE_INFINITY;
			}

			currTime = t;
			intervalCount++;
		}

		for (int r = 0; r < internalNodeCount; r++) {
			prevCoalTime[r] = times[indices[r]];
		}

		validWalk = true;
		intervalsKnown = true;
	}

	/**
	 * Insertion sort over the permutation already held in indices. The array it keys on
	 * changed by a couple of entries, so this is one pass of comparisons and a handful of
	 * shifts; on an unchanged order it is n comparisons and no writes.
	 */
	private static void repairOrder(double[] key, int[] indices) {
		for (int i = 1; i < indices.length; i++) {
			final int v = indices[i];
			final double k = key[v];
			int j = i - 1;
			while (j >= 0 && key[indices[j]] > k) {
				indices[j + 1] = indices[j];
				j--;
			}
			indices[j + 1] = v;
		}
	}

	/** First index of the ascending array whose value is >= t. */
	private static int lowerBound(double[] ascending, int length, double t) {
		int lo = 0;
		int hi = length;
		while (lo < hi) {
			final int mid = (lo + hi) >>> 1;
			if (ascending[mid] < t) {
				lo = mid + 1;
			} else {
				hi = mid;
			}
		}
		return lo;
	}

	/** (2) everything sized once; returns true when anything had to be reallocated. */
	private boolean fitArrays(int nodeCount, int internalNodeCount) {
		boolean resized = false;

		if (times == null || times.length != internalNodeCount) {
			times = new double[internalNodeCount];
			nodeNo = new int[internalNodeCount];
			indices = new int[internalNodeCount];
			storedIndices = new int[internalNodeCount];
			prevCoalTime = new double[internalNodeCount];
			storedPrevCoalTime = new double[internalNodeCount];
			resized = true;
		}

		if (intervals == null || intervals.length != nodeCount) {
			intervals = new double[nodeCount];
			lineageCounts = new int[nodeCount];
			storedIntervals = new double[nodeCount];
			storedLineageCounts = new int[nodeCount];
			prevEventTime = new double[nodeCount];
			storedPrevEventTime = new double[nodeCount];
			prevCoalNo = new int[nodeCount];
			storedPrevCoalNo = new int[nodeCount];
			// nothing reads lineagesAdded/lineagesRemoved, so they are never built
			lineagesAdded = null;
			lineagesRemoved = null;
			resized = true;
		}

		return resized;
	}

	@Override
	public double getIntervalTime(int i) {
		if (!intervalsKnown) {
			calculateIntervals();
		}
		return times[indices[i]];
	}

	protected static void collectCoalescentTimes(Tree tree, double[] times, int[] nodeNo) {
		Node[] nodes = tree.getNodesAsArray();
		int c = 0;
		for (int i = 0; i < nodes.length; i++) {
			Node node = nodes[i];
			if (!node.isLeaf()) {
				times[c] = node.getHeight();
				nodeNo[c] = node.getNr();
				c++;
			}
		}
	}

	protected static void collectSamplingTimes(Tree tree, double[] times) {
		Node[] nodes = tree.getNodesAsArray();
		int c = 0;
		for (int i = 0; i < nodes.length; i++) {
			Node node = nodes[i];
			if (node.isLeaf()) {
				times[c] = node.getHeight();
				c++;
			}
		}
	}
}
