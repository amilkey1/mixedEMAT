package mixedemat.likelihood;

import java.util.Arrays;

/**
 * Constant site core for the case with more than one rate category.
 *
 * With a single rate the exponent is additive across edges, so ConstantLikelihoodCore can
 * keep a per edge count of sites per state and collapse the whole baseline into one
 * number. With several categories the log of the mixture sits outside the sum over the
 * categories, so sites only collapse when they share both the state and the effective
 * length, and that pair is what a pattern is.
 *
 * This core therefore keeps no per edge counts. It tracks the same unknown subtrees and
 * works out one number per pattern instead: how much of the tree that pattern spends
 * unknown.
 *
 * The unknown subtrees are sparse, since a pattern is usually unknown in only a handful of
 * taxa, so each node keeps the sorted list of patterns its whole subtree is unknown for
 * rather than a flag per pattern. The unknown length of a pattern is the sum of the
 * lengths of the branches whose node lists it, and it is kept up to date incrementally:
 * a branch whose length or list changed moves only the patterns on its list. A journal of
 * the branches touched since the last store() lets restore() undo exactly those.
 *
 * The effective length of a pattern is the tree length minus its unknown length, so
 * exp(-a * (T - U)) = exp(-a * T) * exp(a * U). The first factor is shared by every
 * pattern in a state, and the second only changes when the pattern's unknown length or
 * the rates do, so it is cached per pattern and only redone for the patterns touched.
 *
 * Internally the patterns are renumbered: the single site patterns first, grouped by
 * state, then the ones standing for several sites. Patterns with no sites are dropped.
 * That lets the final combination run one tight loop per state, which is where almost all
 * of the time goes. The renumbering never leaves this class.
 */
public class GammaConstantLikelihoodCore {

	private static final int[] EMPTY = new int[0];

	// exp(a * U) is cached, which grows with U. past this exponent the cached factor and
	// exp(-a * T) could overflow and underflow, so such a pattern is worked out directly
	private static final double MAX_CACHED_EXPONENT = 500.0;

	// incremental updates of the unknown lengths pick up rounding error, so they are
	// rebuilt from scratch every so often
	private static final int RESYNC_INTERVAL = 10000;

	// the running product in calculateConstantLogP() is kept within [2^-500, 1], so one
	// more factor of at least 2^-500 always stays a normal double
	private static final int RESCALE_EXPONENT = 500;
	private static final double RESCALE_BELOW = 0x1p-500;
	private static final double RESCALE_BY = 0x1p500;
	private static final double LN2 = Math.log(2.0);

	// a pattern standing for up to this many sites is raised to its count by repeated
	// multiplication rather than logged on its own
	private static final int MAX_POWERED_COUNT = 32;

	protected int nrOfNodes;
	protected int nrOfPatterns;

	// both indexed by the internal pattern number
	protected byte[] stateOfPattern;
	protected int[] countOfPattern;

	// internal pattern number of each pattern handed to initialize(), -1 when it has no
	// sites and was dropped
	private int[] internalIndex;

	// the single site patterns of state s are [stateStart[s], stateStart[s + 1]), and the
	// patterns standing for several sites are [stateStart[4], nrOfPatterns)
	private int[] stateStart;

	// patterns the whole subtree at a node is unknown for, sorted, matching the current
	// topology
	private int[][] unknownPatterns;

	// the list and branch length each node has added into unknownLength
	private int[][] appliedPatterns;
	private double[] appliedLength;

	// unknownLength[m] is the length * branch rate of the tree that pattern m is unknown on
	private double[] unknownLength;

	// what each node's applied state was at the last store(), for the nodes changed since
	private int[] journalNode;
	private int[][] journalPatterns;
	private double[] journalLength;
	private int journalSize;
	private int[] journalEpoch;
	private int epoch = 1;

	private int updatesSinceResync;

	// cached exp(a * r_c * U_m) over the categories with any weight, laid out
	// [pattern * activeCount + active category]. all zero for a pattern that is worked
	// out directly, which sends it off the fast path
	private double[] cachedExp;
	private boolean[] direct;
	private boolean[] stale;
	private int[] staleList;
	private int staleCount;
	private boolean allStale = true;

	// the categories with any weight, and a * r_c per state and such category, which the
	// cached factors were worked out with
	private int[] activeCategory = new int[0];
	private double[] cachedCoefficient;
	private int activeCount;

	private int[] scratch;

	public void initialize(int nodeCount, int[] siteCountPerPattern, byte[] stateOfPattern) {
		this.nrOfNodes = nodeCount;

		// single site patterns by state, then the rest, dropping the ones with no sites
		internalIndex = new int[stateOfPattern.length];
		Arrays.fill(internalIndex, -1);
		stateStart = new int[5];
		int next = 0;
		for (int s = 0; s < 4; s++) {
			stateStart[s] = next;
			for (int m = 0; m < stateOfPattern.length; m++) {
				if (siteCountPerPattern[m] == 1 && stateOfPattern[m] == s) {
					internalIndex[m] = next++;
				}
			}
		}
		stateStart[4] = next;
		for (int m = 0; m < stateOfPattern.length; m++) {
			if (siteCountPerPattern[m] > 1) {
				internalIndex[m] = next++;
			}
		}
		this.nrOfPatterns = next;

		this.stateOfPattern = new byte[nrOfPatterns];
		this.countOfPattern = new int[nrOfPatterns];
		for (int m = 0; m < stateOfPattern.length; m++) {
			int i = internalIndex[m];
			if (i >= 0) {
				this.stateOfPattern[i] = stateOfPattern[m];
				this.countOfPattern[i] = siteCountPerPattern[m];
			}
		}

		unknownPatterns = new int[nodeCount][];
		appliedPatterns = new int[nodeCount][];
		appliedLength = new double[nodeCount];
		unknownLength = new double[nrOfPatterns];

		journalNode = new int[nodeCount];
		journalPatterns = new int[nodeCount][];
		journalLength = new double[nodeCount];
		journalEpoch = new int[nodeCount];

		direct = new boolean[nrOfPatterns];
		stale = new boolean[nrOfPatterns];
		staleList = new int[nrOfPatterns];

		scratch = new int[nrOfPatterns];
	}

	/**
	 * length * branch rate of the tree that a pattern is unknown on. the pattern is numbered as in
	 * initialize(), not as the core numbers its patterns internally
	 */
	public double getUnknownLength(int pattern) {
		int internal = internalIndex[pattern];
		return internal < 0 ? 0.0 : unknownLength[internal];
	}

	public void initNodeUnknowns(int nodeIndex) {
		unknownPatterns[nodeIndex] = EMPTY;
		appliedPatterns[nodeIndex] = EMPTY;
	}

	public void setLeafNodeUnknown(int nodeIndex, boolean[] unknown) {
		int n = 0;
		for (int m = 0; m < unknown.length; m++) {
			if (unknown[m] && internalIndex[m] >= 0) {
				scratch[n++] = internalIndex[m];
			}
		}
		// the lists are merged in calculateUnknownPartials(), which needs them sorted in
		// the internal numbering
		Arrays.sort(scratch, 0, n);
		unknownPatterns[nodeIndex] = n == 0 ? EMPTY : Arrays.copyOf(scratch, n);
	}

	// a subtree is unknown only when both children are. only the topology decides this,
	// so it only has to rerun below a topology change
	public void calculateUnknownPartials(int nodeIndex1, int nodeIndex2, int nodeIndex3) {
		int[] child1 = unknownPatterns[nodeIndex2];
		int[] child2 = unknownPatterns[nodeIndex3];

		int i = 0, j = 0, n = 0;
		while (i < child1.length && j < child2.length) {
			if (child1[i] < child2[j]) {
				i++;
			} else if (child1[i] > child2[j]) {
				j++;
			} else {
				scratch[n++] = child1[i];
				i++;
				j++;
			}
		}

		// keeping the old array when nothing changed lets updateBranchLengths() tell the
		// changed lists apart by reference
		int[] current = unknownPatterns[nodeIndex1];
		if (current.length == n && Arrays.equals(current, 0, n, scratch, 0, n)) {
			return;
		}
		unknownPatterns[nodeIndex1] = n == 0 ? EMPTY : Arrays.copyOf(scratch, n);
	}

	/**
	 * branchLength[node] is the length * branch rate of the branch above that node, 0 for
	 * the root. Brings the unknown lengths in line with those and the current lists.
	 */
	public void updateBranchLengths(double[] branchLength) {
		for (int v = 0; v < nrOfNodes; v++) {
			if (unknownPatterns[v] != appliedPatterns[v] || branchLength[v] != appliedLength[v]) {
				apply(v, unknownPatterns[v], branchLength[v]);
			}
		}

		if (++updatesSinceResync >= RESYNC_INTERVAL) {
			resync();
		}
	}

	private void apply(int v, int[] patterns, double length) {
		if (journalEpoch[v] != epoch) {
			journalEpoch[v] = epoch;
			journalNode[journalSize] = v;
			journalPatterns[journalSize] = appliedPatterns[v];
			journalLength[journalSize] = appliedLength[v];
			journalSize++;
		}

		int[] old = appliedPatterns[v];
		if (old == patterns) {
			double delta = length - appliedLength[v];
			for (int m : patterns) {
				unknownLength[m] += delta;
				markStale(m);
			}
		} else {
			double oldLength = appliedLength[v];
			for (int m : old) {
				unknownLength[m] -= oldLength;
				markStale(m);
			}
			for (int m : patterns) {
				unknownLength[m] += length;
				markStale(m);
			}
		}
		appliedPatterns[v] = patterns;
		appliedLength[v] = length;
	}

	private void markStale(int m) {
		if (!stale[m]) {
			stale[m] = true;
			staleList[staleCount++] = m;
		}
	}

	private void resync() {
		updatesSinceResync = 0;
		Arrays.fill(unknownLength, 0.0);
		for (int v = 0; v < nrOfNodes; v++) {
			double length = appliedLength[v];
			for (int m : appliedPatterns[v]) {
				unknownLength[m] += length;
			}
		}
		allStale = true;
	}

	/**
	 * totalLength is the length * branch rate summed over the tree, so a pattern's
	 * effective length is that minus the part it spends unknown.
	 */
	public double calculateConstantLogP(double totalLength, double[] exitRate,
			double[] categRates, double[] categProportions) {
		// categories with no weight, such as +I at a proportion of 0, drop out entirely
		int[] active = new int[categRates.length];
		int nActive = 0;
		for (int c = 0; c < categRates.length; c++) {
			if (categProportions[c] != 0.0) {
				active[nActive++] = c;
			}
		}
		active = Arrays.copyOf(active, nActive);

		double[] coefficient = new double[4 * nActive];
		for (int s = 0; s < 4; s++) {
			for (int k = 0; k < nActive; k++) {
				coefficient[s * nActive + k] = exitRate[s] * categRates[active[k]];
			}
		}
		if (!Arrays.equals(active, activeCategory) || !Arrays.equals(coefficient, cachedCoefficient)) {
			if (nActive != activeCount || cachedExp == null) {
				activeCount = nActive;
				cachedExp = new double[nrOfPatterns * nActive];
			}
			activeCategory = active;
			cachedCoefficient = coefficient;
			allStale = true;
		}

		if (allStale) {
			for (int m = 0; m < nrOfPatterns; m++) {
				refreshExp(m);
				stale[m] = false;
			}
			staleCount = 0;
			allStale = false;
		} else {
			for (int k = 0; k < staleCount; k++) {
				int m = staleList[k];
				refreshExp(m);
				stale[m] = false;
			}
			staleCount = 0;
		}

		// exp(-a * r_c * T) weighted by the category proportion, shared by every pattern
		// in a state
		double[] proportion = new double[nActive];
		for (int k = 0; k < nActive; k++) {
			proportion[k] = categProportions[active[k]];
		}
		double[] shared = new double[4 * nActive];
		boolean allDirect = false;
		for (int i = 0; i < shared.length; i++) {
			shared[i] = proportion[i % nActive] * Math.exp(-coefficient[i] * totalLength);
			// on a tree this long the shared factor itself would underflow
			allDirect |= coefficient[i] * totalLength > MAX_CACHED_EXPONENT;
		}

		if (allDirect) {
			double logP = 0.0;
			for (int m = 0; m < nrOfPatterns; m++) {
				logP += Math.log(directSum(m, totalLength, proportion)) * countOfPattern[m];
			}
			return logP;
		}

		return combineRange(0, nrOfPatterns, nActive, shared, proportion, totalLength);
	}

	/**
	 * The log likelihood of the internal patterns [from, to).
	 *
	 * The sum of the logs is the log of the product, so the patterns go into a running
	 * product and only that is logged at the end. Every factor is at most 1, so whenever the
	 * product drops below 2^-500 it is scaled back up by 2^500, which is exact, and the
	 * scaling is counted instead. Two products are kept and alternated so each
	 * multiplication does not have to wait on the one before.
	 */
	private double combineRange(int from, int to, int nActive, double[] shared, double[] proportion,
			double totalLength) {
		double logP = 0.0;
		double product0 = 1.0;
		double product1 = 1.0;
		int exponent = 0;
		final double[] exp = cachedExp;

		for (int s = 0; s < 4; s++) {
			final int start = Math.max(from, stateStart[s]);
			final int end = Math.min(to, stateStart[s + 1]);
			final int offset = s * nActive;

			if (nActive == 4) {
				// gamma with four categories and no +I, written out
				final double k0 = shared[offset], k1 = shared[offset + 1];
				final double k2 = shared[offset + 2], k3 = shared[offset + 3];
				for (int m = start, base = m * 4; m < end; m++, base += 4) {
					double sum = k0 * exp[base] + k1 * exp[base + 1] + k2 * exp[base + 2] + k3 * exp[base + 3];

					// too small to keep the product clear of underflow, or a pattern that
					// is worked out directly, whose cached factors are all 0
					if (!(sum >= RESCALE_BELOW)) {
						logP += Math.log(direct[m] ? directSum(m, totalLength, proportion) : sum);
						continue;
					}
					double product = product0 * sum;
					if (product < RESCALE_BELOW) {
						product *= RESCALE_BY;
						exponent -= RESCALE_EXPONENT;
					}
					product0 = product1;
					product1 = product;
				}
			} else {
				for (int m = start; m < end; m++) {
					int base = m * nActive;
					double sum = 0.0;
					for (int k = 0; k < nActive; k++) {
						sum += shared[offset + k] * exp[base + k];
					}

					if (!(sum >= RESCALE_BELOW)) {
						logP += Math.log(direct[m] ? directSum(m, totalLength, proportion) : sum);
						continue;
					}
					double product = product0 * sum;
					if (product < RESCALE_BELOW) {
						product *= RESCALE_BY;
						exponent -= RESCALE_EXPONENT;
					}
					product0 = product1;
					product1 = product;
				}
			}
		}

		// patterns standing for a few sites join the product as sum^count, by repeated
		// multiplication. the ones standing for many sites, such as the fully known
		// constant patterns, are logged one by one
		for (int m = Math.max(from, stateStart[4]); m < to; m++) {
			double sum;
			if (direct[m]) {
				sum = directSum(m, totalLength, proportion);
			} else {
				int offset = stateOfPattern[m] * nActive;
				int base = m * nActive;
				sum = 0.0;
				for (int k = 0; k < nActive; k++) {
					sum += shared[offset + k] * exp[base + k];
				}
			}

			int count = countOfPattern[m];
			if (count <= MAX_POWERED_COUNT && sum >= RESCALE_BELOW) {
				double power = sum;
				for (int i = 1; i < count; i++) {
					power *= sum;
				}
				if (power >= RESCALE_BELOW) {
					double product = product0 * power;
					if (product < RESCALE_BELOW) {
						product *= RESCALE_BY;
						exponent -= RESCALE_EXPONENT;
					}
					product0 = product1;
					product1 = product;
					continue;
				}
			}
			logP += Math.log(sum) * count;
		}

		return logP + Math.log(product0) + Math.log(product1) + exponent * LN2;
	}

	// the mixture for one pattern straight from its effective length
	private double directSum(int m, double totalLength, double[] proportion) {
		int offset = stateOfPattern[m] * activeCount;
		double length = totalLength - unknownLength[m];
		double sum = 0.0;
		for (int k = 0; k < activeCount; k++) {
			sum += proportion[k] * Math.exp(-cachedCoefficient[offset + k] * length);
		}
		return sum;
	}

	private void refreshExp(int m) {
		int nActive = activeCount;
		int offset = stateOfPattern[m] * nActive;
		int base = m * nActive;
		double u = unknownLength[m];

		double largest = 0.0;
		for (int k = 0; k < nActive; k++) {
			largest = Math.max(largest, cachedCoefficient[offset + k] * u);
		}
		direct[m] = largest > MAX_CACHED_EXPONENT;

		for (int k = 0; k < nActive; k++) {
			cachedExp[base + k] = direct[m] ? 0.0 : Math.exp(cachedCoefficient[offset + k] * u);
		}
	}

	public void store() {
		journalSize = 0;
		epoch++;
	}

	// puts every node changed since store() back as it was, taking its contribution to
	// the unknown lengths with it
	public void restore() {
		for (int k = journalSize - 1; k >= 0; k--) {
			int v = journalNode[k];
			int[] patterns = journalPatterns[k];
			double length = journalLength[k];

			double currentLength = appliedLength[v];
			for (int m : appliedPatterns[v]) {
				unknownLength[m] -= currentLength;
				markStale(m);
			}
			for (int m : patterns) {
				unknownLength[m] += length;
				markStale(m);
			}
			appliedPatterns[v] = patterns;
			appliedLength[v] = length;
			unknownPatterns[v] = patterns;
			journalPatterns[k] = null;
		}
		journalSize = 0;
		epoch++;
	}
}
