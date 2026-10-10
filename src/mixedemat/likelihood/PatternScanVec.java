package mixedemat.likelihood;

import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * The pattern scan, vectorised. The test is two integer comparisons per pattern and no
 * memory beyond the two maps, so it vectorises cleanly; the result is taken out as a mask
 * and walked one set bit at a time, which skips the resolved patterns entirely rather than
 * branching on each.
 */
public class PatternScanVec extends PatternScan {

	private static final VectorSpecies<Integer> S = IntVector.SPECIES_PREFERRED;

	@Override
	public int select(int[] left, int[] right, int[] selected, int patterns) {
		final int step = S.length();
		final int bound = S.loopBound(patterns);
		int c = 0;
		int i = 0;
		for (; i < bound; i += step) {
			final IntVector l = IntVector.fromArray(S, left, i);
			final VectorMask<Integer> same = l.compare(VectorOperators.EQ,
					IntVector.fromArray(S, right, i));
			final VectorMask<Integer> live = l.compare(VectorOperators.EQ, -1);
			long bits = same.not().or(live).toLong();
			while (bits != 0) {
				selected[c++] = i + Long.numberOfTrailingZeros(bits);
				bits &= bits - 1;
			}
		}
		for (; i < patterns; i++) {
			if (left[i] != right[i] || left[i] == -1) {
				selected[c++] = i;
			}
		}
		return c;
	}

	@Override
	public String describe() {
		return "SIMD, " + S.length() + " patterns per compare";
	}
}
