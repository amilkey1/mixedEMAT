package mixedemat.likelihood;

import java.util.Arrays;
import java.util.List;

/**
 * nucleotide implementation of standard likelihood core *
 */
public class SubtreePatternLikelihoodCore4 extends SubtreePatternLikelihoodCore {

	public SubtreePatternLikelihoodCore4() {
		super(4);
	}

	int[] matrixOffset;
	/** Offset of a rate category within one pattern's block; see {@link #patternStride}. */
	int[] catOffset;

	public SubtreePatternLikelihoodCore4(int nrOfStates) {
		super(nrOfStates);
	}

	@Override
	public void initialize(int nodeCount, int patternCount, int matrixCount, boolean integrateCategories,
			boolean useAmbiguities) {
		super.initialize(nodeCount, patternCount, matrixCount, integrateCategories, useAmbiguities);
		matrixOffset = new int[nrOfMatrices];
		catOffset = new int[nrOfMatrices];
		for (int l = 0; l < nrOfMatrices; l++) {
			matrixOffset[l] = l * matrixSize;
			catOffset[l] = l * nrOfStates;
		}
	}

	/** A leaf edge: the four constant slots each take a column of the transition matrix. */
	@Override
	protected void calculateStatesPruning(int[] stateIndex, double[] matrices, double[] intermediatePartials) {
		for (int k = 0; k < nrOfStates; k++) {
			final int state1 = stateIndex[k];
			final int base = k * patternStride;
			for (int l = 0; l < nrOfMatrices; l++) {
				final int mo = matrixOffset[l];
				final int out = base + catOffset[l];
				intermediatePartials[out] = matrices[mo + state1];
				intermediatePartials[out + 1] = matrices[mo + 4 + state1];
				intermediatePartials[out + 2] = matrices[mo + 8 + state1];
				intermediatePartials[out + 3] = matrices[mo + 12 + state1];
			}
		}
	}

	/** An internal edge: multiply this node's partials by its transition matrix. */
	@Override
	protected void calculatePartialPruning(double[] partials, double[] matrices, double[] intermediatePartials,
			int slots) {
		// slots 0..3 are the constant states, the rest this node's live patterns: one walk
		for (int k = 0; k < slots; k++) {
			prunePattern(partials, matrices, intermediatePartials, k * patternStride);
		}
	}

	/**
	 * One pattern, all rate categories. Because the categories are interleaved this reads
	 * and writes a single contiguous block of patternStride doubles.
	 */
	private void prunePattern(double[] partials, double[] matrices, double[] intermediatePartials, int base) {
		for (int l = 0; l < nrOfMatrices; l++) {
			final int off = base + catOffset[l];
			int w = matrixOffset[l];
			final double p0 = partials[off];
			final double p1 = partials[off + 1];
			final double p2 = partials[off + 2];
			final double p3 = partials[off + 3];
			for (int i = 0; i < 4; i++) {
				intermediatePartials[off + i] = matrices[w] * p0 + matrices[w + 1] * p1
						+ matrices[w + 2] * p2 + matrices[w + 3] * p3;
				w += 4;
			}
		}
	}

	/** Combine the two children's edge partials into this node's partials. */
	@Override
	protected void updatePartials(double[] partials, double[] intermediatePartials1, double[] intermediatePartials2,
			int[] mutations1, int[] mutations2, int liveCount) {

		for (int u = 0; u < nrOfStates * patternStride; u++) {
			partials[u] = intermediatePartials1[u] * intermediatePartials2[u];
		}

		for (int rank = 0; rank < liveCount; rank++) {
			final int m1 = mutations1[rank];
			final int m2 = mutations2[rank];
			final int u = (nrOfStates + rank) * patternStride;

			if (m1 == -2) { // m1 and m2 are never both -2, that would not be a live pattern
				final int v2 = m2 * patternStride;
				for (int i = 0; i < patternStride; i++) {
					partials[u + i] = intermediatePartials2[v2 + i];
				}
			} else if (m2 == -2) {
				final int v1 = m1 * patternStride;
				for (int i = 0; i < patternStride; i++) {
					partials[u + i] = intermediatePartials1[v1 + i];
				}
			} else {
				final int v1 = m1 * patternStride;
				final int v2 = m2 * patternStride;
				for (int i = 0; i < patternStride; i++) {
					partials[u + i] = intermediatePartials1[v1 + i] * intermediatePartials2[v2 + i];
				}
			}
		}
	}
}
