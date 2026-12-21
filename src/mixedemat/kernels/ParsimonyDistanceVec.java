package mixedemat.kernels;

import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * The parsimony distance, vectorised.
 *
 * <p>The test is {@code (a & b) == 0} per lane, which {@link ByteVector} does in one AND and one
 * compare over a whole register. Counting the hits is the part worth care: reducing the mask every
 * iteration is most of what is left once the arithmetic is vectorised -- the same trap
 * {@link ConsensusDistanceVec} avoids. So the mask adds one into a byte accumulator and the
 * accumulator is widened into int lanes only when it could overflow. A byte lane takes at most one
 * per vector, so a block is {@link Byte#MAX_VALUE} vectors.
 */
public class ParsimonyDistanceVec extends ParsimonyDistance {

	private static final VectorSpecies<Byte> S = ByteVector.SPECIES_PREFERRED;
	private static final VectorSpecies<Integer> I = IntVector.SPECIES_PREFERRED;

	/** Most vectors that can be summed in a byte lane before Byte.MAX_VALUE is in reach. */
	private static final int BLOCK = Byte.MAX_VALUE;

	/** How many int vectors one byte vector widens into. */
	private static final int PARTS = S.length() / I.length();

	@Override
	public int disjoint(final byte[] a, final byte[] b, final int from, final int to) {
		final int step = S.length();
		final int bound = from + S.loopBound(to - from);
		final ByteVector one = ByteVector.broadcast(S, (byte) 1);
		IntVector total = IntVector.zero(I);
		int i = from;

		while (i < bound) {
			final int blockEnd = Math.min(bound, i + BLOCK * step);
			ByteVector acc = ByteVector.zero(S);
			for (; i < blockEnd; i += step) {
				// one byte per pattern, four bits of state: disjoint exactly when the AND is zero
				acc = acc.add(one, ByteVector.fromArray(S, a, i)
						.and(ByteVector.fromArray(S, b, i))
						.compare(VectorOperators.EQ, (byte) 0));
			}
			// every lane is in 0..BLOCK, so the widening is exact and the sign bit is never set
			for (int part = 0; part < PARTS; part++) {
				total = total.add((IntVector) acc.convertShape(VectorOperators.B2I, I, part));
			}
		}

		int d = total.reduceLanes(VectorOperators.ADD);
		for (; i < to; i++) {
			d += ((a[i] & b[i]) - 1) >>> 31;
		}
		return d;
	}

	@Override
	public String describe() {
		return "SIMD, " + S.length() + " patterns per vector";
	}
}
