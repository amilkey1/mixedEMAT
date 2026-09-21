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

	protected boolean integrateCategories;

	protected boolean[][][] isUnknown;
	
	protected int[] stateOfPattern;
	
	protected int[] currentPartialsIndex;
	protected int[] storedPartialsIndex;


	protected void updateNode(boolean[] unknownParent, boolean[] unknownChild1, boolean[] unknownChild2) {
		// calculate the product of the two intermediate matrices to get the partials at the parent node
		for (int m = 0; m < nrOfUnknownPatterns; m++) {
			unknownParent[m] = unknownChild1[m] && unknownChild2[m]; // subtree only unknown if both children are unknown
		}	
	}
	

	public void initialize(int nodeCount, int unknownPatternCount) {
		this.nrOfNodes = nodeCount;
		this.nrOfUnknownPatterns = unknownPatternCount;

		isUnknown = new boolean[2][nodeCount][];
//
		currentPartialsIndex = new int[nodeCount];
		storedPartialsIndex = new int[nodeCount];
//		
//		// TODO: some changes just to get program running with no N sites
////		stateOfPattern = new int[stateOfPattern.length];
////		System.arraycopy(stateOfPattern, 0, this.stateOfPattern, 0, stateOfPattern.length);
//		this.stateOfPattern = new int[stateOfPattern.length];
//		System.arraycopy(stateOfPattern, 0, this.stateOfPattern, 0, stateOfPattern.length);
//		
//
//		for (int i = 0; i < nodeCount; i++) {
//			isUnknown[0][i] = null;
//			isUnknown[1][i] = null;
//		}
	}

	public void createNodeUnknowns(int nodeIndex) {
		this.isUnknown[0][nodeIndex] = new boolean[nrOfUnknownPatterns];
		this.isUnknown[1][nodeIndex] = new boolean[nrOfUnknownPatterns];
	}
	

	public void getNodeUnknowns(int nodeIndex, boolean[] unknownOut) {
		System.arraycopy(isUnknown[currentPartialsIndex[nodeIndex]][nodeIndex], 0, unknownOut, 0, unknownOut.length);
	}


	public void setNodePartialsForUpdate(int nodeIndex) {
		currentPartialsIndex[nodeIndex] = 1 - currentPartialsIndex[nodeIndex];
	}
	
	public void setLeafNodeUnknown(int nodeIndex, boolean[] unknown) {
		System.arraycopy(unknown, 0, isUnknown[currentPartialsIndex[nodeIndex]][nodeIndex], 0, unknown.length);
//		sumUnknownPerState[currentPartialsIndex[nodeIndex]][nodeIndex] = new int[4];
//		for (int i = 0; i < unknown.length; i++) {
//			if (unknown[i]) {
//				sumUnknownPerState[currentPartialsIndex[nodeIndex]][nodeIndex][stateOfPattern[i]]++;
//			}
//		}
	}
	
	public void setNodeNodeUnknown(int nodeIndex, boolean[] unknown) {
		System.arraycopy(unknown, 0, isUnknown[currentPartialsIndex[nodeIndex]][nodeIndex], 0, unknown.length);
	}


	public void calculatePartials(int nodeIndex1, int nodeIndex2, int nodeIndex3) {
		updateNode(isUnknown[currentPartialsIndex[nodeIndex1]][nodeIndex1], 
				isUnknown[currentPartialsIndex[nodeIndex2]][nodeIndex2],
				isUnknown[currentPartialsIndex[nodeIndex3]][nodeIndex3]);			
	}

	// check if node's subtree is unknown for the given index, as of the last store() (i.e. before
	// the currently-in-progress proposal) -- lets a caller detect a KNOWN-before/UNKNOWN-after
	// transition caused specifically by the current proposal, as distinct from a pre-existing
	// violation this proposal had nothing to do with
	public boolean wasUnknown(int nodeIndex, int unknownPatternIndex) {
		return isUnknown[storedPartialsIndex[nodeIndex]][nodeIndex][unknownPatternIndex];
	}

	// check if node's subtree is unknown for the given index
	public boolean isUnknown(int nodeIndex, int unknownPatternIndex) {
		return isUnknown[currentPartialsIndex[nodeIndex]][nodeIndex][unknownPatternIndex];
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
