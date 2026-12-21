package mixedemat.likelihood;

/**
 * The scalar nucleotide core with per-slot rescaling, so deep trees and fast clocks do not drive
 * the partials into subnormals and on to zero. All the bookkeeping is in {@link SlotScaling};
 * this class is only the three places it has to be hooked in.
 *
 * <p>{@link #getUseScaling()} deliberately answers {@code false}. The inherited flag means "the
 * broken column-sum scaling is on", and {@link SubtreePatternTreeLikelihood#calculateLogP()}
 * reads it as a trigger to throw after a hundred evaluations. Nothing outside this class should
 * act on the fact that scaling is happening, so the flag stays down and
 * {@link #setUseScaling(double)} is a no-op: the scaling here is always on and is not something
 * the caller turns on after seeing an infinity.
 *
 * @see ScaledSubtreePatternLikelihoodCore4Vec for the same thing on the vector kernel
 */
public class ScaledSubtreePatternLikelihoodCore4 extends SubtreePatternLikelihoodCore4 {

	private SlotScaling scale;

	@Override
	public void initialize(final int nodeCount, final int patternCount, final int matrixCount,
			final boolean integrateCategories, final boolean useAmbiguities) {
		super.initialize(nodeCount, patternCount, matrixCount, integrateCategories, useAmbiguities);
		scale = new SlotScaling(nodeCount, SlotScaling.LOW_EXP, SlotScaling.HIGH_EXP);
	}

	@Override
	public void calculatePartials(final int nodeIndex1, final int nodeIndex2, final int nodeIndex3,
			final int[] mutations1, final int[] mutations2,
			final int liveCount1, final int liveCount2, final int liveCountParent,
			final boolean recalculate1, final boolean recalculate2) {
		super.calculatePartials(nodeIndex1, nodeIndex2, nodeIndex3, mutations1, mutations2,
				liveCount1, liveCount2, liveCountParent, recalculate1, recalculate2);
		SlotScaling.afterPartials(this, scale, nodeIndex1, nodeIndex2, nodeIndex3,
				mutations1, mutations2, liveCount1, liveCount2, liveCountParent);
	}

	@Override
	public void integratePartials(final int nodeIndex, final double[] proportions,
			final double[] outPartials, final int slots) {
		super.integratePartials(nodeIndex, proportions, outPartials, slots);
		scale.setRoot(currentPartialsIndex[nodeIndex], nodeIndex);
	}

	@Override
	public void calculateLogLikelihoods(final double[] partials, final double[] frequencies,
			final double[] outLogLikelihoods, final int slots) {
		SlotScaling.logLikelihoods(this, scale, partials, frequencies, outLogLikelihoods, slots);
	}

	@Override
	public void setUseScaling(final double scale) {
		// always on; see the class comment
	}

	@Override
	public boolean getUseScaling() {
		return false;
	}

	/** How many slot renormalisations have happened so far. */
	public long rescaleCount() {
		return scale.rescales;
	}

	/** How many slots were already wholly zero when the rescaler reached them. */
	public long collapsedCount() {
		return scale.collapsed;
	}
}
