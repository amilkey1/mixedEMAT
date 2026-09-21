package mixedemat.likelihood;

/**
 * Constant site core for the case with more than one rate category.
 *
 * With a single rate the exponent is additive across edges, so ConstantLikelihoodCore can
 * keep a per edge count of sites per state and collapse the whole baseline into one
 * number. With several categories the log of the mixture sits outside the sum over the
 * categories, so sites only collapse when they share both the state and the effective
 * length, and that pair is what a pattern is.
 *
 * This core therefore keeps no per edge counts. It tracks the same unknown subtrees and
 * works out one number per pattern instead: how much of the tree that pattern spends
 * unknown.
 */
public class GammaConstantLikelihoodCore {

	protected int nrOfNodes;
	protected int nrOfPatterns;

	// isUnknown[buffer][node][pattern], true when the whole subtree at that node is
	// unknown for that pattern
	protected boolean[][][] isUnknown;
	protected double[][][] unknownLenght;


	protected byte[] stateOfPattern;
	protected int[] countOfPattern;

	protected int[] currentPartialsIndex;
	protected int[] storedPartialsIndex;
	

	public void initialize(int nodeCount, int[] siteCountPerPattern, byte[] stateOfPattern) {
		this.nrOfNodes = nodeCount;
		this.nrOfPatterns = stateOfPattern.length;

		isUnknown = new boolean[2][nodeCount][];
		unknownLenght = new double[2][nodeCount][];

		currentPartialsIndex = new int[nodeCount];
		storedPartialsIndex = new int[nodeCount];

		this.stateOfPattern = new byte[stateOfPattern.length];
		System.arraycopy(stateOfPattern, 0, this.stateOfPattern, 0, stateOfPattern.length);

		this.countOfPattern = new int[siteCountPerPattern.length];
		System.arraycopy(siteCountPerPattern, 0, this.countOfPattern, 0, siteCountPerPattern.length);
	}

	public void initNodeUnknowns(int nodeIndex) {
		this.isUnknown[0][nodeIndex] = new boolean[nrOfPatterns];
		this.isUnknown[1][nodeIndex] = new boolean[nrOfPatterns];
		this.unknownLenght[0][nodeIndex] = new double[nrOfPatterns];
		this.unknownLenght[1][nodeIndex] = new double[nrOfPatterns];
	}

	public void setLeafNodeUnknown(int nodeIndex, boolean[] unknown) {
		System.arraycopy(unknown, 0, isUnknown[currentPartialsIndex[nodeIndex]][nodeIndex], 0, unknown.length);
		this.unknownLenght[currentPartialsIndex[nodeIndex]][nodeIndex] = new double[unknown.length];
		
	}

	public void setNodePartialsForUpdate(int nodeIndex) {
		currentPartialsIndex[nodeIndex] = 1 - currentPartialsIndex[nodeIndex];
	}

	// a subtree is unknown only when both children are
	public void calculateUnknownPartials(int nodeIndex1, int nodeIndex2, int nodeIndex3, 
			double length1, double length2) {
		boolean[] parent = isUnknown[currentPartialsIndex[nodeIndex1]][nodeIndex1];
		boolean[] child1 = isUnknown[currentPartialsIndex[nodeIndex2]][nodeIndex2];
		boolean[] child2 = isUnknown[currentPartialsIndex[nodeIndex3]][nodeIndex3];
		double[] parentLengths = unknownLenght[currentPartialsIndex[nodeIndex1]][nodeIndex1];
		double[] unknownLengths1 = unknownLenght[currentPartialsIndex[nodeIndex2]][nodeIndex2];
		double[] unknownLengths2 = unknownLenght[currentPartialsIndex[nodeIndex3]][nodeIndex3];
				

		// unknownLenght[node][m] is the length below that node that is unknown, not
		// counting the node's own branch. built from the children rather than added into
		// them, so running the traversal again on an unchanged tree gives the same answer
		for (int m = 0; m < nrOfPatterns; m++) {
			double below = unknownLengths1[m] + unknownLengths2[m];

			if (child1[m]) {
				below += length1;
			}
			if (child2[m]) {
				below += length2;
			}

			parentLengths[m] = below;
			parent[m] = child1[m] && child2[m];
		}
	}

	public boolean isUnknown(int nodeIndex, int patternIndex) {
		return isUnknown[currentPartialsIndex[nodeIndex]][nodeIndex][patternIndex];
	}

	/**
	 * totalLength is the length * branch rate summed over the tree, so a pattern's
	 * effective length is that minus the part it spends unknown, which the traversal has
	 * already accumulated at the root.
	 */
	public double calculateConstantLogP(int rootIndex, double totalLength, double[] exitRate,
			double[] categRates, double[] categProportions) {
		int numCat = categRates.length;
		double[] unknownLength = unknownLenght[currentPartialsIndex[rootIndex]][rootIndex];

		double logP = 0.0;

		for (int m = 0; m < nrOfPatterns; m++) {
			double rate = exitRate[stateOfPattern[m]] * (totalLength - unknownLength[m]);

			double sum = 0.0;
			for (int c = 0; c < numCat; c++) {
				sum += categProportions[c] * Math.exp(-rate * categRates[c]);
			}

			logP += Math.log(sum) * countOfPattern[m];
		}

		return logP;
	}
	
	// check if node's subtree was unknown for previous state
	public boolean wasUnknown(int nodeIndex, int unknownPatternIndex) {
		return isUnknown[storedPartialsIndex[nodeIndex]][nodeIndex][unknownPatternIndex];
	}

	public void store() {
		System.arraycopy(currentPartialsIndex, 0, storedPartialsIndex, 0, nrOfNodes);
	}

	public void restore() {
		int[] tmp = currentPartialsIndex;
		currentPartialsIndex = storedPartialsIndex;
		storedPartialsIndex = tmp;
	}

	public void unstore() {
		System.arraycopy(storedPartialsIndex, 0, currentPartialsIndex, 0, nrOfNodes);
	}
}
