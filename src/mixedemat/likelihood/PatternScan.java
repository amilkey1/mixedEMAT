package mixedemat.likelihood;

/**
 * Decides which patterns are still unresolved at a node.
 *
 * <p>A pattern stays live unless both children resolved it the same way: the two maps agree
 * and that agreement is not the "still live" marker. This runs over every pattern at every
 * changed node, whatever the live fraction, so at a low live fraction it is the part of
 * updatePatterns that dominates - everything downstream touches only the few that survive.
 *
 * <p>Split out so the vector implementation can be loaded by name, leaving a JVM without
 * {@code --add-modules jdk.incubator.vector} on the scalar one. Both produce the same
 * indices in the same ascending order.
 */
public class PatternScan {

	/**
	 * @param left     the left child's map, -1 where the pattern is still live there
	 * @param right    the right child's map
	 * @param selected filled with the ascending indices of the patterns live at this node
	 * @param patterns how many patterns to consider
	 * @return how many were selected
	 */
	public int select(int[] left, int[] right, int[] selected, int patterns) {
		int c = 0;
		for (int i = 0; i < patterns; i++) {
			if (left[i] != right[i] || left[i] == -1) {
				selected[c++] = i;
			}
		}
		return c;
	}

	public String describe() {
		return "scalar";
	}
}
