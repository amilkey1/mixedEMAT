package mixedemat.operators;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeInterface;
import beast.base.util.Randomizer;
import mixedemat.mutations.MutationStore;

// holds functions that handle the mutation branch operator moves
// helper functions to implement the moves

public class MutationMoveController {
	
	private MutationMoveController() {}
	
	static double totalTreeLength(TreeInterface tree) {
		double total = 0.0;
		for (int i = 0; i < tree.getNodeCount(); i++) {
			Node node = tree.getNode(i);
			if (!node.isRoot()) total += node.getLength();
		}
		return total;
	}
	
	static Node sampleBranchByLength(TreeInterface tree, double totalTreeLength) {
		double r = Randomizer.nextDouble() * totalTreeLength;
		double accumulated = 0.0;
		
		for (int i = 0; i < tree.getNodeCount(); i++) {
			Node node = tree.getNode(i);
			if (!node.isRoot()) {
				accumulated += node.getLength();
				if (accumulated >= r) {
					return node;
				}
			}
		}
		// safety check
		return tree.getRoot().getChild(0);
	}
	
	// find bounds of the interval around target time (anchorTime) without other mutations
	// on one site and one branch
	// ensures a new pair added won't conflict with existing mutations
	static double[] findGapBounds(MutationStore mutationStore, int nodeId, int site,
			double anchorTime, double branchLength) {
		return findGapBoundsExcluding(mutationStore, nodeId, site, anchorTime, branchLength, -1, -1);
	}
	
	static double[] findGapBoundsExcluding(MutationStore mutationStore, int nodeId, int site,
			double anchorTime, double branchLength, int excludeIndex1, int excludeIndex2) {
		double gapStart = 0.0;
		double gapEnd = branchLength;
		int count = mutationStore.getMutationCount(nodeId);
		
		for (int i = 0; i < count; i++) {
			if (i == excludeIndex1 || i == excludeIndex2) {
				continue;
			}
			if (mutationStore.getSiteIndex(nodeId, i) != site) {
				continue;
			}
			double t = mutationStore.getMutationTimes(nodeId, i);
			if (t <= anchorTime && t > gapStart) {
				gapStart = t;
			} else if (t > anchorTime && t < gapEnd) {
				gapEnd = t;
			}
		}
		return new double[] {gapStart, gapEnd};
	}
	
	public static List<int[]> findMutationPairsAtSite(MutationStore mutationStore, int nodeId, int site) {
		List<int[]> pairs = new ArrayList<>();
		int count = mutationStore.getMutationCount(nodeId);
		List<Integer> indices = new ArrayList<>();
		
		for (int i = 0; i < count; i++) {
			if (mutationStore.getSiteIndex(nodeId, i) == site) indices.add(i);
		}
		
		if (indices.size() < 2) return pairs;
		addNonOverlappingPairs(mutationStore, nodeId, indices, pairs);
		return pairs;
	}
	
	// decompose sorted mutation events on a single branch into round trip pairs
	// ex. (A --> C --> A)
	// [claude] new method, added to fix a pair-miscounting bug (see below)
	// decomposes a site's chronologically-sorted mutation events on one branch into a maximal,
	// non-overlapping set of immediately-self-cancelling round-trip pairs (state X -> Y -> X),
	// matching exactly the set of histories MutationBranchOperator's add/delete moves can produce.
	// A naive adjacent-index scan over-counts: e.g. events X->Y->X->Y->X contain 3 adjacent
	// windows that each individually look like a round trip, but only 2 are non-overlapping.
	private static void addNonOverlappingPairs(MutationStore mutationStore, int nodeId, List<Integer> indices, List<int[]> pairs) {
		indices.sort((x, y) -> Double.compare(
				mutationStore.getMutationTimes(nodeId, x),
				mutationStore.getMutationTimes(nodeId, y)));

		// stack of {state, eventIndex}; eventIndex == -1 marks the base state (no event to pair with)
		Deque<int[]> stack = new ArrayDeque<>();
		stack.push(new int[] {mutationStore.getFromState(nodeId, indices.get(0)), -1});

		for (int idx : indices) {
			byte to = mutationStore.getToState(nodeId, idx);
			int[] top = stack.peek();
			java.util.Iterator<int[]> it = stack.iterator();
			it.next(); // skip 'top'
			if (it.hasNext() && it.next()[0] == to) {
				stack.pop(); // 'top' is cancelled by this event
				if (top[1] != -1) {
					pairs.add(new int[] {nodeId, top[1], idx});
				}
			} else {
				stack.push(new int[] {to, idx});
			}
		}
	}
	
    // note this function slightly over weights a specific location if >1 mutation pair present
    static int[] pickPairWeightedByBranchLength(List<int[]> pairs, TreeInterface tree) {
    	double totalWeight = 0.0;
    	double[] weights = new double[pairs.size()];
    	for (int i = 0; i < pairs.size(); i++) {
    		int nodeId = pairs.get(i)[0];
    		weights[i] = tree.getNode(nodeId).getLength();
    		totalWeight += weights[i];
    	}
    	double r = Randomizer.nextDouble() * totalWeight;
    	double accumulated = 0.0;
    	for (int i = 0; i < pairs.size(); i++) {
    		accumulated += weights[i];
    		if (accumulated >= r) return pairs.get(i);
    	}
    	return pairs.get(pairs.size() - 1);
    }
    
    
    static double totalTreeLengthForPairs(List<int[]> mutationPairs, TreeInterface tree) {
    	Set<Integer> branchesWithPairs = new HashSet<>();
    	for (int[] pair : mutationPairs) {
    		branchesWithPairs.add(pair[0]);
    	}
    	
    	double total = 0.0;
    	for (int nodeId : branchesWithPairs) {
    			total += tree.getNode(nodeId).getLength();
    		}
    		return total;
    	}
    
    // remove a back and forth (round trip) pair
    // fix up the fromState for whatever mutation comes next
    // to make sure the mutation stays consistent with the tip state
//    static void removePairAndPatchFromState(MutationStore mutationStore, int nodeId, int site,
//    		int firstIndex, int secondIndex, double[] gapAfterRemoval, double branchLength) {
//    	if (gapAfterRemoval[1] < branchLength) {
//    		int nextIndex = -1;
//    		int count = mutationStore.getMutationCount(nodeId);
//    		for (int i = 0; i < count; i++) {
//    			if (i == firstIndex || i == secondIndex) continue;
//    			if (mutationStore.getSiteIndex(nodeId, i) == site
//    					&& mutationStore.getMutationTimes(nodeId, i) == gapAfterRemoval[1]) {
//    				nextIndex = i;
//    				break;
//    			}
//    		}
//    		if (nextIndex != -1) {
//    			byte correctedFromState = mutationStore.getStateAtTime(nodeId, site, gapAfterRemoval[0]);
//    			mutationStore.setFromState(nodeId, nextIndex, correctedFromState);
//    		}
//    	}
//    	
//    	// remove the higher index first so removing it doesn't shift the lower index
//    	int hi = Math.max(firstIndex, secondIndex);
//    	int lo = Math.min(firstIndex, secondIndex);
//    	mutationStore.removeMutation(nodeId, hi);
//    	mutationStore.removeMutation(nodeId, lo);
//    }
    
    static List<Integer> sitesInCountRange(int[] siteCounts, int minCount, int maxCount) {
    	List<Integer> sites = new ArrayList<>();
    	for (int site = 0; site < siteCounts.length; site++) {
    		if (siteCounts[site] >= minCount && siteCounts[site] <= maxCount) {
    			sites.add(site);
    		}
    	}
    	return sites;
    }
	
    static List<int[]> filterPairsBySiteCountRange(List<int[]> pairs, MutationStore mutationStore,
    		int[] siteCounts, int minCount, int maxCount) {

    	List<int[]> result = new ArrayList<>();
    	for (int[] p : pairs) {
    		int total = siteCounts[mutationStore.getSiteIndex(p[0], p[1])];
    		if (total >= minCount && total <= maxCount) {
    			result.add(p);
    		}
    	}
    	return result;
    }



}
