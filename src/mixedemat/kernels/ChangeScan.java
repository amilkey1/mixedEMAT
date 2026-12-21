package mixedemat.kernels;

import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.nio.ByteOrder;

/**
 * Where two state-set vectors differ, as a list of positions.
 *
 * <p>This is what builds the per-edge change sets in
 * {@link DeltaParsimonyTargetTreeLikelihood}. The two vectors are a node's Fitch downpass sets and
 * its parent's, which on real data agree almost everywhere -- a quarter of a percent of positions
 * differ on the RSV-B alignment -- so the scan is overwhelmingly a search for the rare disagreement
 * rather than a gather of many. What it has to be fast at is skipping.
 *
 * <p><b>Why words and not vectors.</b> Eight state sets are one {@code long}, and they are all equal
 * exactly when the XOR of the two words is zero, so a word at a time skips eight positions in two
 * loads, an XOR and a branch. The obvious alternative, a {@link jdk.incubator.vector.ByteVector}
 * compare with {@code anyTrue}, skips sixteen at a time on this machine but is slower in practice,
 * measured over densities from 0.1% to 3.5%: the mask operations are the cost, not the compare, the
 * same way {@code DoubleVector.fma} is dominated by its fallback rather than its arithmetic. The
 * word scan ran at 13 bytes/ns against 8 for the vector one at the density that matters, and the gap
 * widens as disagreements get more common. It also has no incubating-module dependency, so there is
 * one implementation rather than a pair.
 *
 * <p>{@link MethodHandles#byteArrayViewVarHandle} is the intrinsified way to read a {@code long} out
 * of a {@code byte[]}; in native order, byte {@code k} of the word is the one at array index
 * {@code i + k}, which is what makes {@link Long#numberOfTrailingZeros} divided by eight the
 * position of the first disagreement.
 */
public class ChangeScan {

	private static final VarHandle LONG =
			MethodHandles.byteArrayViewVarHandle(long[].class, ByteOrder.nativeOrder());

	/**
	 * Positions below {@code length} at which {@code a} and {@code b} differ, written in increasing
	 * order into {@code idx}, which must have room for {@code length} of them.
	 *
	 * @return how many there were
	 */
	public int scan(final byte[] a, final byte[] b, final int length, final int[] idx) {
		int w = 0;
		int i = 0;
		final int bound = length - 7;
		for (; i < bound; i += 8) {
			long x = (long) LONG.get(a, i) ^ (long) LONG.get(b, i);
			while (x != 0) {
				final int t = Long.numberOfTrailingZeros(x) >>> 3;
				idx[w++] = i + t;
				x &= ~(0xFFL << (t << 3));
			}
		}
		for (; i < length; i++) {
			if (a[i] != b[i]) {
				idx[w++] = i;
			}
		}
		return w;
	}

	public String describe() {
		return "word at a time";
	}
}
