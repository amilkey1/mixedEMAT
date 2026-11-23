package mixedemat.likelihood;

import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * The consensus distance, vectorised.
 *
 * <p>Entries are quarters, so a difference is at most CONSENSUS_SCALE and a byte lane holds
 * 31 of them before it can overflow. The sum is therefore built in byte lanes in blocks of
 * 31 vectors, which keeps the subtract and the absolute value at the widest lane count the
 * register offers, and each block is then widened into int lanes and added to a running
 * vector total. Draining a block by reading its lanes one at a time instead costs sixteen
 * scalar extracts per block, which on a consensus of a few thousand bytes is most of the
 * work left after vectorising the arithmetic.
 */
public class ConsensusDistanceVec extends ConsensusDistance {

	private static final VectorSpecies<Byte> S = ByteVector.SPECIES_PREFERRED;
	private static final VectorSpecies<Integer> I = IntVector.SPECIES_PREFERRED;

	/** Most vectors that can be summed in a byte lane before Byte.MAX_VALUE is in reach. */
	private static final int BLOCK = Byte.MAX_VALUE / SubtreePatternTreeLikelihood.CONSENSUS_SCALE;

	/** How many int vectors one byte vector widens into. */
	private static final int PARTS = S.length() / I.length();

	@Override
	public long distance(byte[] a, byte[] b, int length) {
		final int step = S.length();
		final int bound = S.loopBound(length);
		IntVector total = IntVector.zero(I);
		int i = 0;

		while (i < bound) {
			final int blockEnd = Math.min(bound, i + BLOCK * step);
			ByteVector acc = ByteVector.zero(S);
			for (; i < blockEnd; i += step) {
				acc = acc.add(ByteVector.fromArray(S, a, i)
						.sub(ByteVector.fromArray(S, b, i))
						.lanewise(VectorOperators.ABS));
			}
			for (int part = 0; part < PARTS; part++) {
				total = total.add((IntVector) acc.convertShape(VectorOperators.B2I, I, part));
			}
		}

		long diff = total.reduceLanes(VectorOperators.ADD);
		for (; i < length; i++) {
			diff += Math.abs(a[i] - b[i]);
		}
		return diff;
	}

	@Override
	public String describe() {
		return "SIMD, " + S.length() + " bytes per vector";
	}
}
