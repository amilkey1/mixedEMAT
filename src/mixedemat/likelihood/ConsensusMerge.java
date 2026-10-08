package mixedemat.likelihood;

/**
 * The consensus merge from {@link SubtreePatternTreeLikelihood}: for every element of two children's
 * consensus vectors, average them and clamp to 0, a half or one.
 *
 * <p>Consensus is held in quarters as a byte, so the average-and-clamp is integer: with
 * {@code s = left + right} the result is {@code scale} when {@code s > scale}, zero when
 * {@code s < scale}, and half the scale when they are equal.
 *
 * <p>This is the scalar implementation. {@link ConsensusMergeVec} does the same work a
 * vector at a time and is loaded reflectively, so that nothing here resolves the incubating
 * vector module unless it is actually present.
 */
public class ConsensusMerge {

    /** merge left and right into out over [0, n), all three in quarters */
    public void merge(byte[] left, byte[] right, byte[] out, int n, int scale) {
        final byte full = (byte) scale;
        final byte half = (byte) (scale / 2);
        for (int i = 0; i < n; i++) {
            int s = left[i] + right[i];
            out[i] = s > scale ? full : s < scale ? 0 : half;
        }
    }

    public String describe() {
        return "scalar";
    }
}
