package mixedemat.likelihood;

/**
 * Constant site core for the case with more than one rate category.
 *
 * With a single rate the exponent is additive across edges, so the per edge state counts
 * in ConstantLikelihoodCore are all that is needed. With several categories the log of
 * the mixture sits outside the sum over categories, so sites only collapse when they
 * share both the state and the effective length, and that pair is what a pattern is.
 *
 * This core therefore keeps no per edge counts. It tracks the same unknown subtrees and
 * works out one number per pattern instead: how much of the tree that pattern spends
 * unknown.
 */
public class GammaConstantLikelihoodCore extends ConstantLikelihoodCore {

	// only the unknown subtrees are needed here, so skip maintaining the per edge counts
	@Override
	public void calculatePartials(int nodeIndex1, int nodeIndex2, int nodeIndex3) {
		boolean[] parent = isUnknown[currentPartialsIndex[nodeIndex1]][nodeIndex1];
		boolean[] child1 = isUnknown[currentPartialsIndex[nodeIndex2]][nodeIndex2];
		boolean[] child2 = isUnknown[currentPartialsIndex[nodeIndex3]][nodeIndex3];

		for (int m = 0; m < nrOfUnknownPatterns; m++) {
			// subtree only unknown if both children are unknown
			parent[m] = child1[m] && child2[m];
		}
	}

	@Override
	public void setLeafNodeUnknown(int nodeIndex, boolean[] unknown) {
		System.arraycopy(unknown, 0, isUnknown[currentPartialsIndex[nodeIndex]][nodeIndex], 0, unknown.length);
	}

	/**
	 * nodeLengths is length * branch rate per node, 0 for the root. totalLength is their
	 * sum, so a pattern's effective length is that minus the part it spends unknown.
	 */
	public double calculateConstantLogP(double[] nodeLengths, double totalLength, double[] exitRate,
			double[] categRates, double[] categProportions) {
		int numCat = categRates.length;

		double[] unknownLength = new double[nrOfUnknownPatterns];
		for (int node = 0; node < nrOfNodes; node++) {
			double length = nodeLengths[node];
			if (length == 0.0) {
				continue;
			}
			boolean[] unknown = isUnknown[currentPartialsIndex[node]][node];
			for (int m = 0; m < nrOfUnknownPatterns; m++) {
				if (unknown[m]) {
					unknownLength[m] += length;
				}
			}
		}

		double logP = 0.0;
		double[] terms = new double[numCat];

		for (int m = 0; m < nrOfUnknownPatterns; m++) {
			double rate = exitRate[stateOfPattern[m]] * (totalLength - unknownLength[m]);

			double max = Double.NEGATIVE_INFINITY;
			for (int c = 0; c < numCat; c++) {
				terms[c] = Math.log(categProportions[c]) - rate * categRates[c];
				if (terms[c] > max) {
					max = terms[c];
				}
			}

			double sum = 0.0;
			for (int c = 0; c < numCat; c++) {
				sum += Math.exp(terms[c] - max);
			}

			logP += (max + Math.log(sum)) * countOfPattern[m];
		}

		return logP;
	}
}
