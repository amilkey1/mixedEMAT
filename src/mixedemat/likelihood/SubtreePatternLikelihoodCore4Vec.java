package mixedemat.likelihood;

import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.VectorSpecies;

/**
 * The nucleotide core with the edge multiply vectorised, on the existing layout.
 *
 * <p>Partials stay array-of-structs - the four states of one pattern are four adjacent
 * doubles - because that is what the sparse live-pattern lists want: a pattern costs one
 * cache line in and one out, whatever its index. Holding the partials pattern major
 * instead was measured 12% slower end to end on measles, since the runs of consecutive
 * live patterns average about five, so four separate state planes mean four cache lines
 * per pattern rather than one.
 *
 * <p>The multiply is written as a sum of transposed matrix <em>columns</em>, each scaled
 * by one input state:
 *
 * <pre>
 *   out[0..3] = p0 * M[.][0] + p1 * M[.][1] + p2 * M[.][2] + p3 * M[.][3]
 * </pre>
 *
 * which is four fused multiply-adds with no horizontal reduction at the end. Written the
 * obvious way, as four dot products, every pattern would finish with a cross-lane add,
 * and on 128-bit NEON that costs about as much as the multiply it follows.
 *
 * <p>Loaded reflectively by {@link SubtreePatternTreeLikelihood}, so a JVM started without
 * {@code --add-modules jdk.incubator.vector} simply keeps the scalar core.
 */
public class SubtreePatternLikelihoodCore4Vec extends SubtreePatternLikelihoodCore4 {

	/** Two doubles, which is a whole NEON register and half of one state vector. */
	private static final VectorSpecies<Double> S = DoubleVector.SPECIES_128;

	/** The node's transition matrices transposed, so a column is contiguous. */
	private double[] columns;

	static String describe() {
		return "double x" + S.length() + " (" + S.vectorBitSize() + " bit), categories interleaved";
	}

	/**
	 * Everything is written inline rather than split into helpers. The Vector API only
	 * turns into machine instructions when the JIT can inline the call site; left in a
	 * method of its own, a DoubleVector becomes a real allocated object and the kernel is
	 * slower than the scalar code it replaced - a profile showed exactly that, with the
	 * helpers appearing as their own frames and costing more than they saved.
	 */
	@Override
	protected void calculatePartialPruning(double[] partials, double[] matrices, double[] intermediatePartials,
			int slots) {

		final int size = nrOfMatrices * matrixSize;
		if (columns == null || columns.length < size) {
			columns = new double[size];
		}
		final double[] mt = columns;
		for (int l = 0; l < nrOfMatrices; l++) {
			final int mo = matrixOffset[l];
			for (int i = 0; i < nrOfStates; i++) {
				for (int j = 0; j < nrOfStates; j++) {
					mt[mo + j * nrOfStates + i] = matrices[mo + i * nrOfStates + j];
				}
			}
		}

		for (int k = 0; k < slots; k++) {
			final int base = k * patternStride;
			for (int l = 0; l < nrOfMatrices; l++) {
				final int off = base + catOffset[l];
				final int mo = matrixOffset[l];
				final double p0 = partials[off];
				final DoubleVector b1 = DoubleVector.broadcast(S, partials[off + 1]);
				final DoubleVector b2 = DoubleVector.broadcast(S, partials[off + 2]);
				final DoubleVector b3 = DoubleVector.broadcast(S, partials[off + 3]);
				DoubleVector lo = DoubleVector.fromArray(S, mt, mo).mul(p0);
				lo = DoubleVector.fromArray(S, mt, mo + 4).fma(b1, lo);
				lo = DoubleVector.fromArray(S, mt, mo + 8).fma(b2, lo);
				lo = DoubleVector.fromArray(S, mt, mo + 12).fma(b3, lo);
				DoubleVector hi = DoubleVector.fromArray(S, mt, mo + 2).mul(p0);
				hi = DoubleVector.fromArray(S, mt, mo + 6).fma(b1, hi);
				hi = DoubleVector.fromArray(S, mt, mo + 10).fma(b2, hi);
				hi = DoubleVector.fromArray(S, mt, mo + 14).fma(b3, hi);
				lo.intoArray(intermediatePartials, off);
				hi.intoArray(intermediatePartials, off + 2);
			}
		}
	}

	/**
	 * Combine the two children's edge partials. One slot is a contiguous run of
	 * patternStride doubles in all three arrays, so the product is a straight walk.
	 */
	@Override
	protected void updatePartials(double[] partials, double[] intermediatePartials1, double[] intermediatePartials2,
			int[] mutations1, int[] mutations2, int liveCount) {

		final int constants = nrOfStates * patternStride;
		for (int u = 0; u < constants; u += S.length()) {
			DoubleVector.fromArray(S, intermediatePartials1, u)
					.mul(DoubleVector.fromArray(S, intermediatePartials2, u))
					.intoArray(partials, u);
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
				for (int i = 0; i < patternStride; i += S.length()) {
					DoubleVector.fromArray(S, intermediatePartials1, v1 + i)
							.mul(DoubleVector.fromArray(S, intermediatePartials2, v2 + i))
							.intoArray(partials, u + i);
				}
			}
		}
	}
}
