package mixedemat.likelihood;

import java.util.Arrays;

/**
 * Per-slot rescaling for the subtree-pattern cores, to keep the partials away from underflow.
 *
 * <p><b>Why the inherited scaling does not work here.</b> {@link SubtreePatternLikelihoodCore}
 * carries BEAST's Yang-style scaling: {@code scalePartials} divides a node's partials by their
 * largest entry and stores {@code log} of it, and {@code getLogScalingFactor(k)} adds up
 * {@code scalingFactors[i][k]} over every node {@code i}. That addition assumes index {@code k}
 * means the same pattern at every node. Under the dense slot numbering it does not: a node's
 * arrays hold its own live patterns in {@code calcForPatterns} order, so slot 7 at one node and
 * slot 7 at another are unrelated. On top of that, a pattern that is wholly unknown below one
 * child is copied straight across ({@code mutations[rank] == -2} in {@code updatePartials}), so
 * that child's whole subtree never multiplied it and must not contribute. Summing the column is
 * wrong on both counts, which is why {@code calculateLogP} throws
 * "scaling is needed but not implementes" rather than using it.
 *
 * <p><b>What this does instead.</b> The accumulated exponent travels with the slot rather than
 * being summed over nodes at the end. Each node keeps one {@code int} per slot, laid out and
 * indexed exactly like its partials, holding the power of two that has been multiplied into that
 * slot so far. A parent's entry is built from the two child entries along the same links the
 * kernel used -- {@code acc1[m1] + acc2[m2]}, or just the live side when the other is {@code -2}
 * -- so a skipped subtree contributes nothing without any special case. Both are written only in
 * the recalculate path and both follow {@code currentPartialsIndex}, so a clean node keeps a
 * valid pair and store/restore needs nothing of its own.
 *
 * <p>The shift is a power of two, applied with {@link Math#scalb}, so it moves the exponent and
 * leaves the mantissa alone: the scaled run is bit-for-bit the unscaled one until the unscaled one
 * loses bits to subnormals. The accumulator is an {@code int} rather than a running
 * {@code double} log, which is a quarter of the memory of the partials-shaped double array and
 * exact, and the root correction is one multiply by {@code ln 2}.
 */
final class SlotScaling {

	static final double LN2 = 0.6931471805599453094;

	/** Print the first few wholly-zero slots, for working out where a collapse comes from. */
	static final boolean DEBUG = System.getProperty("slotScaleDebug") != null;

	/** A slot is renormalised when its largest entry leaves 2^LOW_EXP .. 2^HIGH_EXP. */
	static final int LOW_EXP = -200;
	static final int HIGH_EXP = 200;

	private final int lowExp;
	private final int highExp;

	/** Power of two applied to each slot so far; [buffer][node][slot], like the partials. */
	private final int[][][] acc;

	private int rootBuffer = -1;
	private int rootNode = -1;

	/** How many slot renormalisations have happened, for reporting. */
	long rescales = 0;

	/** How many slots were already wholly zero when the rescaler looked at them. */
	long collapsed = 0;

	SlotScaling(final int nodeCount, final int lowExp, final int highExp) {
		this.acc = new int[2][nodeCount][];
		this.lowExp = lowExp;
		this.highExp = highExp;
	}

	/**
	 * This node's accumulator in the given buffer, grown to hold {@code slots} entries. Growing
	 * keeps what is already there, so a node whose live set grew does not lose the exponents of
	 * the slots it already had; a node that has never been written -- a leaf, whose edge partials
	 * come from {@code calculateStatesPruning} and carry no scaling -- reads as zeros.
	 */
	int[] fit(final int buffer, final int node, final int slots) {
		final int[] a = acc[buffer][node];
		if (a != null && a.length >= slots) {
			return a;
		}
		final int[] grown = a == null ? new int[slots] : Arrays.copyOf(a, slots);
		acc[buffer][node] = grown;
		return grown;
	}

	/**
	 * Carry the children's exponents into the parent along the same links the kernel used, then
	 * renormalise any of the parent's slots that have drifted out of the window.
	 */
	void rescale(final double[] parent, final int[] accP, final int[] acc1, final int[] acc2,
			final int[] mutations1, final int[] mutations2,
			final int nrOfStates, final int liveCount, final int patternStride) {

		// the reserved constant slots always take both children, as in updatePartials' first loop
		for (int k = 0; k < nrOfStates; k++) {
			accP[k] = acc1[k] + acc2[k];
		}
		for (int rank = 0; rank < liveCount; rank++) {
			final int m1 = mutations1[rank];
			final int m2 = mutations2[rank];
			// m1 and m2 are never both -2: that would not be a live pattern
			accP[nrOfStates + rank] = m1 == -2 ? acc2[m2]
					: m2 == -2 ? acc1[m1]
					: acc1[m1] + acc2[m2];
		}

		final int slots = nrOfStates + liveCount;
		for (int k = 0; k < slots; k++) {
			final int u = k * patternStride;
			// Left as the plainest possible reduction on purpose. Splitting it into four independent
			// accumulators, to break what looks like a patternStride-long chain of dependent
			// compares, made things worse: on RSV-B it moved this method from 0.39 to 0.66 of the
			// likelihood kernel, while in isolation the two shapes run within 3% of each other. The
			// chain is not what costs -- the outer slot loop gives the machine enough to overlap --
			// and the larger body does not inline into the kernel's caller as well.
			double max = 0;
			for (int j = 0; j < patternStride; j++) {
				final double v = parent[u + j];
				if (v > max) {
					max = v;
				}
			}
			if (max == 0) {
				// a slot that is genuinely zero stays zero; dividing would make it NaN
				collapsed++;
				if (DEBUG && collapsed <= 12) {
					final int m1 = k < nrOfStates ? k : mutations1[k - nrOfStates];
					final int m2 = k < nrOfStates ? k : mutations2[k - nrOfStates];
					System.err.printf("collapse slot %d (live=%b) m1=%d m2=%d acc1=%s acc2=%s accP=%d%n",
							k, k >= nrOfStates, m1, m2,
							m1 == -2 ? "-" : Integer.toString(acc1[m1]),
							m2 == -2 ? "-" : Integer.toString(acc2[m2]), accP[k]);
				}
				continue;
			}
			final int e = Math.getExponent(max);
			if (e >= lowExp && e <= highExp) {
				continue;
			}
			final int shift = -e;
			for (int j = 0; j < patternStride; j++) {
				parent[u + j] = Math.scalb(parent[u + j], shift);
			}
			accP[k] += shift;
			rescales++;
		}
	}

	/** Remember which node's slots the root partials were integrated from. */
	void setRoot(final int buffer, final int node) {
		rootBuffer = buffer;
		rootNode = node;
	}

	/** The power of two to take back out of a root slot's likelihood. */
	int rootExponent(final int slot) {
		return acc[rootBuffer][rootNode][slot];
	}

	// --- the two hooks, shared by the scalar and the vector core so they stay identical ---

	/** Run after the kernel has written the parent's partials. */
	static void afterPartials(final SubtreePatternLikelihoodCore core, final SlotScaling s,
			final int nodeIndex1, final int nodeIndex2, final int nodeIndex3,
			final int[] mutations1, final int[] mutations2,
			final int liveCount1, final int liveCount2, final int liveCountParent) {
		final int ns = core.nrOfStates;
		final int[] accP = s.fit(core.currentPartialsIndex[nodeIndex3], nodeIndex3, ns + liveCountParent);
		final int[] acc1 = s.fit(core.currentPartialsIndex[nodeIndex1], nodeIndex1, ns + liveCount1);
		final int[] acc2 = s.fit(core.currentPartialsIndex[nodeIndex2], nodeIndex2, ns + liveCount2);
		s.rescale(core.partials[core.currentPartialsIndex[nodeIndex3]][nodeIndex3],
				accP, acc1, acc2, mutations1, mutations2, ns, liveCountParent, core.patternStride);
	}

	/** The root sum, with the accumulated power of two taken back out per slot. */
	static void logLikelihoods(final SubtreePatternLikelihoodCore core, final SlotScaling s,
			final double[] partials, final double[] frequencies, final double[] out, final int slots) {
		final int ns = core.nrOfStates;
		int v = 0;
		for (int k = 0; k < slots; k++) {
			double sum = 0.0;
			for (int i = 0; i < ns; i++) {
				sum += frequencies[i] * partials[v];
				v++;
			}
			out[k] = Math.log(sum) - s.rootExponent(k) * LN2;
		}
	}
}
