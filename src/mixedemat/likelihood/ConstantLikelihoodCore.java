package mixedemat.likelihood;

import java.util.Arrays;
import java.util.List;

import beast.base.evolution.likelihood.LikelihoodCore;

/**
 * standard likelihood core, uses no caching *
 */
// only handles patterns with at least one unknown
public class ConstantLikelihoodCore {
	protected int nrOfUnknownPatterns;
	protected int nrOfNodes;
	
	protected int[] ATGCcount;
	protected int[] countOfPattern;

	protected boolean integrateCategories;

	protected boolean[][][] isUnknown;
	
	protected byte[] stateOfPattern;
	
	protected int[][][] patternCountOnEdge;
	
	protected int[] currentPartialsIndex;
	protected int[] storedPartialsIndex;


	protected void updateNode(boolean[] unknownParent, boolean[] unknownChild1, boolean[] unknownChild2, int[] countOfPatterns) {
		// calculate the product of the two intermediate matrices to get the partials at the parent node
		for (int m = 0; m < nrOfUnknownPatterns; m++) {
			unknownParent[m] = unknownChild1[m] && unknownChild2[m]; // subtree only unknown if both children are unknown
			if (unknownParent[m]) {
                // if the subtree is unknown, we need to subtract the count of this pattern from the ATGCcount
                countOfPatterns[stateOfPattern[m]] -= countOfPattern[m];
            }
		}	
	}
	

	public void initialize(int nodeCount, int[] siteCountPerPattern, byte[] stateOfPattern) {
		this.nrOfNodes = nodeCount;
		this.nrOfUnknownPatterns = stateOfPattern.length;

		isUnknown = new boolean[2][nodeCount][];
		this.patternCountOnEdge = new int[2][nodeCount][4];
//
		currentPartialsIndex = new int[nodeCount];
		storedPartialsIndex = new int[nodeCount];
		
		// make a copy of the stateOfPattern array, since it is used to
		this.stateOfPattern = new byte[stateOfPattern.length];
		System.arraycopy(stateOfPattern, 0, this.stateOfPattern, 0, stateOfPattern.length);
		this.countOfPattern = new int[stateOfPattern.length];
		System.arraycopy(siteCountPerPattern, 0, this.countOfPattern, 0, siteCountPerPattern.length);
		
		// sum up all the states weighted by the number of sites corresponding to the pattern
		ATGCcount = new int[4];
		for (int i = 0; i < stateOfPattern.length; i++) {
			ATGCcount[stateOfPattern[i]] += siteCountPerPattern[i];
		}
	}

	public void initNodeUnknowns(int nodeIndex) {
		this.isUnknown[0][nodeIndex] = new boolean[nrOfUnknownPatterns];
		this.isUnknown[1][nodeIndex] = new boolean[nrOfUnknownPatterns];
		
		this.patternCountOnEdge[0][nodeIndex] = new int[4];
		this.patternCountOnEdge[1][nodeIndex] = new int[4];
	}
	

	public void getNodeUnknowns(int nodeIndex, boolean[] unknownOut) {
		System.arraycopy(isUnknown[currentPartialsIndex[nodeIndex]][nodeIndex], 0, unknownOut, 0, unknownOut.length);
	}

	public int[] getNodePatternCount(int nodeIndex) {
		return patternCountOnEdge[currentPartialsIndex[nodeIndex]][nodeIndex];
	}

	// total number of sites per state across all patterns, i.e. the counts before any
	// unknown subtree is taken off
	public int[] getATGCcount() {
		return ATGCcount;
	}

	public void setNodePartialsForUpdate(int nodeIndex) {
		currentPartialsIndex[nodeIndex] = 1 - currentPartialsIndex[nodeIndex];
	}
	
	public void setLeafNodeUnknown(int nodeIndex, boolean[] unknown) {
		System.arraycopy(unknown, 0, isUnknown[currentPartialsIndex[nodeIndex]][nodeIndex], 0, unknown.length);
		// next, compute the pattern counts on the edge leading to this leaf node as a copy of ATGCcount
		System.arraycopy(ATGCcount, 0, patternCountOnEdge[currentPartialsIndex[nodeIndex]][nodeIndex], 0, ATGCcount.length);
		// now, remove the counts for the unknown patterns
		for (int m = 0; m < nrOfUnknownPatterns; m++) {
            if (unknown[m]) {
                patternCountOnEdge[currentPartialsIndex[nodeIndex]][nodeIndex][stateOfPattern[m]] -= countOfPattern[m];
            }
        }
		
	}
	
	public void setNodeNodeUnknown(int nodeIndex, boolean[] unknown) {
		System.arraycopy(unknown, 0, isUnknown[currentPartialsIndex[nodeIndex]][nodeIndex], 0, unknown.length);
	}

	public void calculatePartials(int nodeIndex1, int nodeIndex2, int nodeIndex3) {
		// copy the ATGCcount on the count of the edge for the parent
		System.arraycopy(ATGCcount, 0, patternCountOnEdge[currentPartialsIndex[nodeIndex1]][nodeIndex1], 0, 4);
		
		updateNode(isUnknown[currentPartialsIndex[nodeIndex1]][nodeIndex1], 
				isUnknown[currentPartialsIndex[nodeIndex2]][nodeIndex2],
				isUnknown[currentPartialsIndex[nodeIndex3]][nodeIndex3],
				patternCountOnEdge[currentPartialsIndex[nodeIndex1]][nodeIndex1]);			
	}

	// check if node's subtree is unknown for the given index
	public boolean isUnknown(int nodeIndex, int unknownPatternIndex) {
		return isUnknown[currentPartialsIndex[nodeIndex]][nodeIndex][unknownPatternIndex];
	}
	
	// check if node's subtree was unknown for previous state
	public boolean wasUnknown(int nodeIndex, int unknownPatternIndex) {
		return isUnknown[storedPartialsIndex[nodeIndex]][nodeIndex][unknownPatternIndex];
	}
	
	/**
	 * Store current state
	 */
	public void restore() {
		// Rather than copying the stored stuff back, just swap the pointers...
		int[] tmp2 = currentPartialsIndex;
		currentPartialsIndex = storedPartialsIndex;
		storedPartialsIndex = tmp2;
	}

	public void unstore() {
		System.arraycopy(storedPartialsIndex, 0, currentPartialsIndex, 0, nrOfNodes);
	}

	/**
	 * Restore the stored state
	 */
	public void store() {
		System.arraycopy(currentPartialsIndex, 0, storedPartialsIndex, 0, nrOfNodes);
	}

} // class BeerLikelihoodCore
