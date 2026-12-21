package mixedemat.likelihood;

import java.util.Arrays;
import java.util.List;

import beast.base.evolution.likelihood.LikelihoodCore;

/**
 * standard likelihood core, uses no caching *
 */
public class SubtreePatternLikelihoodCore extends LikelihoodCore {
	protected int nrOfStates;
	protected int nrOfNodes;
	protected int nrOfPatterns;
	protected int partialsSize;
	protected int matrixSize;
	protected int nrOfMatrices;

	protected boolean integrateCategories;

	/**
	 * Step between consecutive patterns, which is nrOfStates * nrOfMatrices.
	 *
	 * <p>The rate categories are interleaved <em>inside</em> a pattern:
	 * {@code partials[pattern * patternStride + category * nrOfStates + state]}. Both
	 * kernels loop pattern-outer and category-inner, so this puts everything one pattern
	 * needs - every state of every category - in one contiguous run. Held the other way
	 * round, with a category-major block per rate, those same values sat in four blocks
	 * tens of kilobytes apart and each pattern cost four cache lines on four pages.
	 */
	protected int patternStride;

	protected double[][][] partials;

	// keeps track of the intermediate partials
	protected double[] intermediatePartials1;
	protected double[] intermediatePartials2;

	
	// array to keep track of the partials after multiplications with the matrices
	protected double[][][] edgePartials;

	
	// repeated calculation, can be saved
	int correction;

	protected int[][] states;

	protected double[][][] matrices;

	protected int[] currentMatrixIndex;
	protected int[] storedMatrixIndex;
	protected int[] currentPartialsIndex;
	protected int[] storedPartialsIndex;
	protected int[] currentEdgeIndex;
	protected int[] storedEdgeIndex;
	

	protected boolean useScaling = false;

	protected double[][][] scalingFactors;
	
	double mutcount = 0.0;
	int count = 0;

	private double scalingThreshold = 1.0E-100;
	double SCALE = 2;

	public SubtreePatternLikelihoodCore(int nrOfStates) {
		this.nrOfStates = nrOfStates;
	} // c'tor

	protected void calculateStatesPruning(int[] stateIndex, double[] matrices, double[] intermediatePartials) {

		// only the reserved constant slots, patterns 0 .. nrOfStates-1
		for (int l = 0; l < nrOfMatrices; l++) {
			final int co = l * nrOfStates;
			for (int k = 0; k < nrOfStates; k++) {
				final int state1 = stateIndex[k];
				final int out = k * patternStride + co;
				int w = l * matrixSize + state1;
				for (int i = 0; i < nrOfStates; i++) {
					intermediatePartials[out + i] = matrices[w];
					w += nrOfStates;
				}
			}
		}
	}

	protected void calculatePartialPruning(double[] partials, double[] matrices, double[] intermediatePartials,
			int slots) {

		// slots 0..nrOfStates-1 are the constant states, the rest are this node's live
		// patterns in calcForPatterns order, so the whole range is one contiguous walk
		for (int l = 0; l < nrOfMatrices; l++) {
			final int co = l * nrOfStates;
			final int mo = l * matrixSize;
			for (int k = 0; k < slots; k++) {
				prunePattern(partials, matrices, intermediatePartials, k * patternStride + co, mo);
			}
		}
	}

	/** One pattern, one category: out[off..] = M * in[off..]. */
	private void prunePattern(double[] partials, double[] matrices, double[] intermediatePartials, int off, int mo) {
		int w = mo;
		for (int i = 0; i < nrOfStates; i++) {
			double sum = 0.0;
			for (int j = 0; j < nrOfStates; j++) {
				sum += matrices[w] * partials[off + j];
				w++;
			}
			intermediatePartials[off + i] = sum;
		}
	}

	protected void updatePartials(double[] partials, 
			double[] intermediatePartials1, double[] intermediatePartials2,
			int[] mutations1, 
			int[] mutations2,
			int liveCount) {

		// the constant slots line up one to one in both children
		for (int i = 0; i < nrOfStates * patternStride; i++) {
			partials[i] = intermediatePartials1[i] * intermediatePartials2[i];
		}

		// each live pattern reads the slot its own mutation list points at in each child
		for (int rank = 0; rank < liveCount; rank++) {
			final int u = (nrOfStates + rank) * patternStride;
			final int v1 = mutations1[rank] * patternStride;
			final int v2 = mutations2[rank] * patternStride;
			for (int i = 0; i < patternStride; i++) {
				partials[u + i] = intermediatePartials1[v1 + i] * intermediatePartials2[v2 + i];
			}
		}
	}
	

	/**
	 * Integrates partials across categories.
	 *
	 * @param inPartials  the array of partials to be integrated
	 * @param proportions the proportions of sites in each category
	 * @param outPartials an array into which the partials will go
	 */
	@Override
	protected void calculateIntegratePartials(double[] inPartials, double[] proportions, double[] outPartials) {
		throw new UnsupportedOperationException("this core integrates over subtree pattern slots, not over the whole pattern axis");
	}

	protected void calculateIntegratePartials(double[] inPartials, double[] proportions, double[] outPartials,
			int slots) {
		// the input is interleaved, so one pattern's whole block is read in one run; the
		// output stays plain array-of-structs, which is what calculateLogLikelihoods and
		// the constantPattern indices expect
		for (int k = 0; k < slots; k++) {
			final int in = k * patternStride;
			final int out = k * nrOfStates;
			final double p0 = proportions[0];
			for (int i = 0; i < nrOfStates; i++) {
				outPartials[out + i] = inPartials[in + i] * p0;
			}
			for (int l = 1; l < nrOfMatrices; l++) {
				final int src = in + l * nrOfStates;
				final double pl = proportions[l];
				for (int i = 0; i < nrOfStates; i++) {
					outPartials[out + i] += inPartials[src + i] * pl;
				}
			}
		}
	}
	

	/**
	 * Calculates pattern log likelihoods at a node.
	 *
	 * @param partials          the partials used to calculate the likelihoods
	 * @param frequencies       an array of state frequencies
	 * @param outLogLikelihoods an array into which the likelihoods will go
	 */
	@Override
	public void calculateLogLikelihoods(double[] partials, double[] frequencies, double[] outLogLikelihoods) {
		throw new UnsupportedOperationException("this core works over subtree pattern slots, not over the whole pattern axis");
	}

	public void calculateLogLikelihoods(double[] partials, double[] frequencies, double[] outLogLikelihoods,
			int slots) {
		int v = 0;
		for (int k = 0; k < slots; k++) {

			double sum = 0.0;
			for (int i = 0; i < nrOfStates; i++) {

				sum += frequencies[i] * partials[v];
				v++;
					
			}
			outLogLikelihoods[k] = Math.log(sum) + getLogScalingFactor(k);
		}
	}

	/**
	 * initializes partial likelihood arrays.
	 *
	 * @param nodeCount           the number of nodes in the tree
	 * @param patternCount        the number of patterns
	 * @param matrixCount         the number of matrices (i.e., number of
	 *                            categories)
	 * @param integrateCategories whether sites are being integrated over all
	 *                            matrices
	 */
	@Override
	public void initialize(int nodeCount, int patternCount, int matrixCount, boolean integrateCategories,
			boolean useAmbiguities) {

		this.nrOfNodes = nodeCount;
		this.nrOfPatterns = patternCount;
		this.nrOfMatrices = matrixCount;

		this.integrateCategories = integrateCategories;

		if (integrateCategories) {
			partialsSize = patternCount * nrOfStates * matrixCount;
			patternStride = nrOfStates * matrixCount;
		} else {
			partialsSize = patternCount * nrOfStates;
			patternStride = nrOfStates;
		}

		partials = new double[2][nodeCount][];
		edgePartials = new double[2][nodeCount][];

		currentMatrixIndex = new int[nodeCount];
		storedMatrixIndex = new int[nodeCount];

		currentPartialsIndex = new int[nodeCount];
		storedPartialsIndex = new int[nodeCount];
		
		currentEdgeIndex = new int[nodeCount];
		storedEdgeIndex = new int[nodeCount];

		states = new int[nodeCount][];

		for (int i = 0; i < nodeCount; i++) {
			partials[0][i] = null;
			partials[1][i] = null;
			edgePartials[0][i] = null;
			edgePartials[1][i] = null;

			states[i] = null;
		}

		matrixSize = nrOfStates * nrOfStates;

		matrices = new double[2][nodeCount][matrixCount * matrixSize];

		intermediatePartials1 = new double[partialsSize];
		intermediatePartials2 = new double[partialsSize];

		correction = nrOfMatrices * nrOfStates;
	}

	/**
	 * cleans up and deallocates arrays.
	 */
	@Override
	public void finalize() throws java.lang.Throwable {
		nrOfNodes = 0;
		nrOfPatterns = 0;
		nrOfMatrices = 0;

		partials = null;
		currentPartialsIndex = null;
		storedPartialsIndex = null;
		states = null;
		matrices = null;
		currentMatrixIndex = null;
		storedMatrixIndex = null;

		scalingFactors = null;
	}

	@Override
	public void setUseScaling(double scale) {
		useScaling = (scale != 1.0);

		if (useScaling) {
			scalingFactors = new double[2][nrOfNodes][nrOfPatterns];
		}
	}

	/**
	 * Allocates partials for a node
	 */
	@Override
	public void createNodePartials(int nodeIndex) {
		// start at the constant slots only; grown to fit as the node's live set is known
		this.partials[0][nodeIndex] = new double[nrOfStates * patternStride];
		this.partials[1][nodeIndex] = new double[nrOfStates * patternStride];
	}

	public void createEdgePartials(int nodeIndex){
		this.edgePartials[0][nodeIndex] = new double[nrOfStates * patternStride];
		this.edgePartials[1][nodeIndex] = new double[nrOfStates * patternStride];
	}

	/**
	 * Make sure a buffer holds at least this many slots. The arrays are sized to what a
	 * node actually uses rather than to the whole pattern axis, which is the point of the
	 * dense numbering: a node's working set is its own live patterns, not 3000-odd of them
	 * scattered through a much larger array.
	 */
	private static double[] fit(double[] array, int needed) {
		return array != null && array.length >= needed ? array : new double[needed];
	}

	protected void fitPartials(int nodeIndex, int slots) {
		final int needed = slots * patternStride;
		partials[currentPartialsIndex[nodeIndex]][nodeIndex] =
				fit(partials[currentPartialsIndex[nodeIndex]][nodeIndex], needed);
	}

	protected void fitEdge(int nodeIndex, int slots) {
		final int needed = slots * patternStride;
		edgePartials[currentEdgeIndex[nodeIndex]][nodeIndex] =
				fit(edgePartials[currentEdgeIndex[nodeIndex]][nodeIndex], needed);
	}
	
	
	/**
	 * Sets partials for a node
	 */
	@Override
	public void setNodePartials(int nodeIndex, double[] partials) {

		if (this.partials[0][nodeIndex] == null) {
			createNodePartials(nodeIndex);
		}
		spread(partials, this.partials[0][nodeIndex]);
	}

	/**
	 * Copy one category's worth of partials into every category slot. With the categories
	 * interleaved these are strided writes, not one block per category.
	 */
	private void spread(double[] from, double[] to) {
		if (from.length < partialsSize) {
			for (int k = 0; k < nrOfPatterns; k++) {
				for (int l = 0; l < nrOfMatrices; l++) {
					System.arraycopy(from, k * nrOfStates, to, k * patternStride + l * nrOfStates, nrOfStates);
				}
			}
		} else {
			System.arraycopy(from, 0, to, 0, from.length);
		}
	}
	
	public void setEdgePartials(int nodeIndex, double edgePartials) {
		if (this.edgePartials[0][nodeIndex] == null) {
			createEdgePartials(nodeIndex);
		}
		if (edgePartials < partialsSize) {
			int k = 0;
			for (int i = 0; i < nrOfMatrices; i++) {
				System.arraycopy(partials, 0, this.edgePartials[0][nodeIndex], k, partials.length);
				k += partials.length;
			}
		} else {
			System.arraycopy(partials, 0, this.edgePartials[0][nodeIndex], 0, partials.length);
		}
	}

	@Override
	public void getNodePartials(int nodeIndex, double[] partialsOut) {
		System.arraycopy(partials[currentPartialsIndex[nodeIndex]][nodeIndex], 0, partialsOut, 0, partialsOut.length);
	}

	/**
	 * Allocates states for a node
	 */
	public void createNodeStates(int nodeIndex) {

		this.states[nodeIndex] = new int[nrOfStates];
	}

	/**
	 * Sets states for a node
	 */
	@Override
	public void setNodeStates(int nodeIndex, int[] states) {

		if (this.states[nodeIndex] == null) {
			createNodeStates(nodeIndex);
		}
		System.arraycopy(states, 0, this.states[nodeIndex], 0, nrOfStates);
	}
	
	public void setEdgeStates(int nodeIndex, int[] states) {

        if (this.states[nodeIndex] == null) {
            createNodeStates(nodeIndex);
        }
        System.arraycopy(states, 0, this.states[nodeIndex], 0, nrOfStates);
    }

	/**
	 * Gets states for a node
	 */
	@Override
	public void getNodeStates(int nodeIndex, int[] states) {
		System.arraycopy(this.states[nodeIndex], 0, states, 0, nrOfStates);
	}

	@Override
	public void setNodeMatrixForUpdate(int nodeIndex) {
		currentMatrixIndex[nodeIndex] = 1 - currentMatrixIndex[nodeIndex];
	}
	
	public void setEdgeForUpdate(int nodeIndex) {
		currentEdgeIndex[nodeIndex] = 1 - currentEdgeIndex[nodeIndex];
	}
	/**
	 * Sets probability matrix for a node
	 */
	@Override
	public void setNodeMatrix(int nodeIndex, int matrixIndex, double[] matrix) {
		System.arraycopy(matrix, 0, matrices[currentMatrixIndex[nodeIndex]][nodeIndex], matrixIndex * matrixSize,
				matrixSize);
	}

	public void setPaddedNodeMatrices(int nodeIndex, double[] matrix) {
		System.arraycopy(matrix, 0, matrices[currentMatrixIndex[nodeIndex]][nodeIndex], 0, nrOfMatrices * matrixSize);
	}

	/**
	 * Gets probability matrix for a node
	 */
	@Override
	public void getNodeMatrix(int nodeIndex, int matrixIndex, double[] matrix) {
		System.arraycopy(matrices[currentMatrixIndex[nodeIndex]][nodeIndex], matrixIndex * matrixSize, matrix, 0,
				matrixSize);
	}

	@Override
	public void setNodePartialsForUpdate(int nodeIndex) {
		currentPartialsIndex[nodeIndex] = 1 - currentPartialsIndex[nodeIndex];
	}

	/**
	 * Sets the currently updating node partials for node nodeIndex. This may need
	 * to repeatedly copy the partials for the different category partitions
	 */
	public void setCurrentNodePartials(int nodeIndex, double[] partials) {
		spread(partials, this.partials[currentPartialsIndex[nodeIndex]][nodeIndex]);
	}

	/**
	 * Calculates partial likelihoods at a node.
	 *
	 * @param nodeIndex1       the 'child 1' node
	 * @param nodeIndex2       the 'child 2' node
	 * @param nodeIndex3       the 'parent' node
	 * @param calcForPatterns
	 * @param mutations2
	 * @param mutations1
	 * @param calcForPatterns2
	 */
	public void calculatePartials(int nodeIndex1, int nodeIndex2, int nodeIndex3, int[] mutations1,
			int[] mutations2, int liveCount1, int liveCount2, int liveCountParent,
			boolean recalculate1, boolean recalculate2) {

		final int slots1 = nrOfStates + liveCount1;
		final int slots2 = nrOfStates + liveCount2;
		final int slotsParent = nrOfStates + liveCountParent;

		if (recalculate1) {
			fitEdge(nodeIndex1, slots1);
			if (states[nodeIndex1] != null) {
				calculateStatesPruning(states[nodeIndex1],
						matrices[currentMatrixIndex[nodeIndex1]][nodeIndex1],
						edgePartials[currentEdgeIndex[nodeIndex1]][nodeIndex1]);
			} else {
				calculatePartialPruning(partials[currentPartialsIndex[nodeIndex1]][nodeIndex1],
						matrices[currentMatrixIndex[nodeIndex1]][nodeIndex1],
						edgePartials[currentEdgeIndex[nodeIndex1]][nodeIndex1], slots1);
			}
		}

		if (recalculate2) {
			fitEdge(nodeIndex2, slots2);
			if (states[nodeIndex2] != null) {
				calculateStatesPruning(states[nodeIndex2],
						matrices[currentMatrixIndex[nodeIndex2]][nodeIndex2],
						edgePartials[currentEdgeIndex[nodeIndex2]][nodeIndex2]);
			} else {
				calculatePartialPruning(partials[currentPartialsIndex[nodeIndex2]][nodeIndex2],
						matrices[currentMatrixIndex[nodeIndex2]][nodeIndex2],
						edgePartials[currentEdgeIndex[nodeIndex2]][nodeIndex2], slots2);
			}
		}

		fitPartials(nodeIndex3, slotsParent);
		updatePartials(partials[currentPartialsIndex[nodeIndex3]][nodeIndex3],
				edgePartials[currentEdgeIndex[nodeIndex1]][nodeIndex1],
				edgePartials[currentEdgeIndex[nodeIndex2]][nodeIndex2],
				mutations1, mutations2, liveCountParent);

		if (useScaling) {
			scalePartials(nodeIndex3, slotsParent);
		}
	}

	public void integratePartials(int nodeIndex, double[] proportions, double[] outPartials, int slots) {
		calculateIntegratePartials(partials[currentPartialsIndex[nodeIndex]][nodeIndex], proportions, outPartials,
				slots);
	}

	public void integratePartials(int nodeIndex, double[] proportions, double[] outPartials) {
		throw new UnsupportedOperationException("this core integrates over subtree pattern slots, not over the whole pattern axis");
	}

	/**
	 * Scale the partials at a given node. This uses a scaling suggested by Ziheng
	 * Yang in Yang (2000) J. Mol. Evol. 51: 423-432
	 * <p/>
	 * This function looks over the partial likelihoods for each state at each
	 * pattern and finds the largest. If this is less than the scalingThreshold
	 * (currently set to 1E-40) then it rescales the partials for that pattern by
	 * dividing by this number (i.e., normalizing to between 0, 1). It then stores
	 * the log of this scaling. This is called for every internal node after the
	 * partials are calculated so provides most of the performance hit. Ziheng
	 * suggests only doing this on a proportion of nodes but this sounded like a
	 * headache to organize (and he doesn't use the threshold idea which improves
	 * the performance quite a bit).
	 *
	 * @param nodeIndex
	 */
	protected void scalePartials(int nodeIndex, int slots) {
//        int v = 0;
//    	double [] partials = m_fPartials[m_iCurrentPartialsIndices[nodeIndex]][nodeIndex];
//        for (int i = 0; i < m_nPatternCount; i++) {
//            for (int k = 0; k < m_nMatrixCount; k++) {
//                for (int j = 0; j < m_nStateCount; j++) {
//                	partials[v] *= SCALE;
//                	v++;
//                }
//            }
//        }
		final double[] nodePartials = partials[currentPartialsIndex[nodeIndex]][nodeIndex];
		final double[] nodeFactors = scalingFactors[currentPartialsIndex[nodeIndex]][nodeIndex];

		// interleaved: a slot's entries are one contiguous block of patternStride
		for (int i = 0; i < slots; i++) {
			final int u = i * patternStride;

			double scaleFactor = 0.0;
			for (int j = 0; j < patternStride; j++) {
				if (nodePartials[u + j] > scaleFactor) {
					scaleFactor = nodePartials[u + j];
				}
			}

			if (scaleFactor < scalingThreshold) {
				for (int j = 0; j < patternStride; j++) {
					nodePartials[u + j] /= scaleFactor;
				}
				nodeFactors[i] = Math.log(scaleFactor);
			} else {
				nodeFactors[i] = 0.0;
			}
		}
	}

	/**
	 * This function returns the scaling factor for that pattern by summing over the
	 * log scalings used at each node. If scaling is off then this just returns a 0.
	 *
	 * @return the log scaling factor
	 */
	@Override
	public double getLogScalingFactor(int patternIndex_) {
//    	if (m_bUseScaling) {
//    		return -(m_nNodeCount/2) * Math.log(SCALE);
//    	} else {
//    		return 0;
//    	}        
		double logScalingFactor = 0.0;
		if (useScaling) {
			for (int i = 0; i < nrOfNodes; i++) {
				logScalingFactor += scalingFactors[currentPartialsIndex[i]][i][patternIndex_];
			}
		}
		return logScalingFactor;
	}

	/**
	 * Gets the partials for a particular node.
	 *
	 * @param nodeIndex   the node
	 * @param outPartials an array into which the partials will go
	 */
	public void getPartials(int nodeIndex, double[] outPartials) {
		double[] partials1 = partials[currentPartialsIndex[nodeIndex]][nodeIndex];

		System.arraycopy(partials1, 0, outPartials, 0, partialsSize);
	}

	/**
	 * Store current state
	 */
	@Override
	public void restore() {
		// Rather than copying the stored stuff back, just swap the pointers...
		int[] tmp1 = currentMatrixIndex;
		currentMatrixIndex = storedMatrixIndex;
		storedMatrixIndex = tmp1;

		int[] tmp2 = currentPartialsIndex;
		currentPartialsIndex = storedPartialsIndex;
		storedPartialsIndex = tmp2;
		
		int[] tmp3 = currentEdgeIndex;
		currentEdgeIndex = storedEdgeIndex;
		storedEdgeIndex = tmp3;
	}

	@Override
	public void unstore() {
		System.arraycopy(storedMatrixIndex, 0, currentMatrixIndex, 0, nrOfNodes);
		System.arraycopy(storedPartialsIndex, 0, currentPartialsIndex, 0, nrOfNodes);
		System.arraycopy(storedEdgeIndex, 0, currentEdgeIndex, 0, nrOfNodes);
	}

	/**
	 * Restore the stored state
	 */
	@Override
	public void store() {
		System.arraycopy(currentMatrixIndex, 0, storedMatrixIndex, 0, nrOfNodes);
		System.arraycopy(currentPartialsIndex, 0, storedPartialsIndex, 0, nrOfNodes);
		System.arraycopy(currentEdgeIndex, 0, storedEdgeIndex, 0, nrOfNodes);
	}

//	@Override
//    public void calcRootPsuedoRootPartials(double[] frequencies, int nodeIndex, double [] pseudoPartials) {
//		int u = 0;
//		double [] inPartials = m_fPartials[m_iCurrentPartials[nodeIndex]][nodeIndex];
//		for (int k = 0; k < m_nPatterns; k++) {
//			for (int l = 0; l < m_nMatrices; l++) {
//				for (int i = 0; i < m_nStates; i++) {
//					pseudoPartials[u] = inPartials[u] * frequencies[i];
//					u++;
//				}
//			}
//		}
//    }
//	@Override
//    public void calcNodePsuedoRootPartials(double[] inPseudoPartials, int nodeIndex, double [] outPseudoPartials) {
//		double [] partials = m_fPartials[m_iCurrentPartials[nodeIndex]][nodeIndex];
//		double [] oldPartials = m_fPartials[m_iStoredPartials[nodeIndex]][nodeIndex];
//		int maxK = m_nPatterns * m_nMatrices * m_nStates; 
//		for (int k = 0; k < maxK; k++) {
//			outPseudoPartials[k] = inPseudoPartials[k] * partials[k] / oldPartials[k];
//		}
//	}
//    
//	@Override
//    public void calcPsuedoRootPartials(double [] parentPseudoPartials, int nodeIndex, double [] pseudoPartials) {
//		int v = 0;
//		int u = 0;
//		double [] matrices = m_fMatrices[m_iCurrentMatrices[nodeIndex]][nodeIndex];
//		for (int k = 0; k < m_nPatterns; k++) {
//			for (int l = 0; l < m_nMatrices; l++) {
//				for (int i = 0; i < m_nStates; i++) {
//					int w = 0;
//					double sum = 0;
//					for (int j = 0; j < m_nStates; j++) {
//					      sum += parentPseudoPartials[u+j] * matrices[w + i];
//					      w+=m_nStates;
//					}
//					pseudoPartials[v] = sum;
//					v++;
////					int w = l * m_nMatrixSize;
////					double sum = 0;
////					for (int j = 0; j < m_nStates; j++) {
////					      sum += parentPseudoPartials[u+j] * matrices[w+j];
////					}
////					pseudoPartials[v] = sum;
////					v++;
//				}
//				u += m_nStates;
//			}
//		}
//    }
//
//
//    @Override
//    void integratePartialsP(double [] inPartials, double [] proportions, double [] m_fRootPartials) {
//		int maxK = m_nPatterns * m_nStates;
//		for (int k = 0; k < maxK; k++) {
//			m_fRootPartials[k] = inPartials[k] * proportions[0];
//		}
//
//		for (int l = 1; l < m_nMatrices; l++) {
//			int n = maxK * l;
//			for (int k = 0; k < maxK; k++) {
//				m_fRootPartials[k] += inPartials[n+k] * proportions[l];
//			}
//		}
//    } // integratePartials
//
//	/**
//	 * Calculates pattern log likelihoods at a node.
//	 * @param partials the partials used to calculate the likelihoods
//	 * @param frequencies an array of state frequencies
//	 * @param outLogLikelihoods an array into which the likelihoods will go
//	 */
//    @Override
//	public void calculateLogLikelihoodsP(double[] partials,double[] outLogLikelihoods)
//	{
//        int v = 0;
//		for (int k = 0; k < m_nPatterns; k++) {
//            double sum = 0.0;
//			for (int i = 0; i < m_nStates; i++) {
//				sum += partials[v];
//				v++;
//			}
//            outLogLikelihoods[k] = Math.log(sum) + getLogScalingFactor(k);
//		}
//	}
//	
//	
//	//    @Override
////    LikelihoodCore feelsGood() {return null;}

	@Override
	public boolean getUseScaling() {
		return useScaling;
	}

	@Override
	public void calculatePartials(int node1, int node2Index, int node3) {
		throw new RuntimeException("Not implemented");
	}

} // class BeerLikelihoodCore
