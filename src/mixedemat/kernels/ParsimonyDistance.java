package mixedemat.kernels;

/**
 * Patterns at which two Fitch state sets share no state.
 *
 * <p>Each byte is a four-bit set over the nucleotides. Where {@code a[i] & b[i]} is zero the two
 * subtrees cannot agree at that pattern, so any reconstruction has to put at least one change
 * somewhere on the path between them -- the count is a lower bound on the parsimony distance, and
 * it is what {@link ParsimonyTargetTreeLikelihood#getTargetWeights} turns into a regraft weight.
 * Every targeted operator calls it once per candidate attachment point, so it runs tens of millions
 * of times a chain over the whole pattern axis.
 *
 * <p>The accumulation is branch-free. Both operands are four-bit sets, so {@code a[i] & b[i]} is
 * always in {@code 0..15}, and {@code (x - 1) >>> 31} is one exactly when {@code x} is zero.
 * Whether two state sets happen to be disjoint is close to unpredictable per pattern, so an
 * {@code if} here mispredicts on a large fraction of iterations; the shift has no such cost.
 *
 * <p>Split out so the vector implementation can be loaded by name, leaving a JVM without
 * {@code --add-modules jdk.incubator.vector} on this one. Both return the same count.
 */
public class ParsimonyDistance {

	public int disjoint(byte[] a, byte[] b, int length) {
		return disjoint(a, b, 0, length);
	}

	/** Patterns in {@code [from, to)} at which the two sets share no state. */
	public int disjoint(byte[] a, byte[] b, int from, int to) {
		int d = 0;
		for (int i = from; i < to; i++) {
			d += ((a[i] & b[i]) - 1) >>> 31;
		}
		return d;
	}

	public String describe() {
		return "scalar";
	}
}
