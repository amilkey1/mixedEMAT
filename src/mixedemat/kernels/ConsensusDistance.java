package mixedemat.kernels;

/**
 * Summed absolute difference between two consensus vectors, in quarters.
 *
 * <p>This is how the targeted operators score an edge: the further apart two nodes'
 * consensus sequences are, the more signal there is to gain by proposing a move between
 * them. It runs over the whole consensus - one byte per state per pattern - for every
 * candidate node of every proposal, so it is pure streaming work over two byte arrays.
 *
 * <p>Split out so the vector implementation can be loaded by name, leaving a JVM without
 * {@code --add-modules jdk.incubator.vector} on the scalar one. Both return the same sum.
 */
public class ConsensusDistance {

	/** Consensus entries are stored in quarters; divide by this for the value. */
	public static final int CONSENSUS_SCALE = 4;

	public long distance(byte[] a, byte[] b, int length) {
		long diff = 0;
		for (int i = 0; i < length; i++) {
			diff += Math.abs(a[i] - b[i]);
		}
		return diff;
	}

	public String describe() {
		return "scalar";
	}
}
