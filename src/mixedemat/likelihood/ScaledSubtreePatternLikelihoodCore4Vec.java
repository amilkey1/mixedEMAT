package mixedemat.likelihood;

/**
 * {@link ScaledSubtreePatternLikelihoodCore4} on the vector kernel. The hooks are identical and
 * the rescaling is the same code in {@link SlotScaling}; only the superclass differs, because
 * Java has no way to apply one override to two kernels. Loaded by name from
 * {@link ParsimonyTargetTreeLikelihood}, like {@link SubtreePatternLikelihoodCore4Vec} itself, so
 * a JVM started without {@code --add-modules jdk.incubator.vector} never resolves it.
 */
public class ScaledSubtreePatternLikelihoodCore4Vec extends SubtreePatternLikelihoodCore4Vec {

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
		// always on; see ScaledSubtreePatternLikelihoodCore4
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
