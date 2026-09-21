package mixedemat.operators;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.Map;
import java.util.HashMap;
import java.util.Comparator;

import beast.base.core.Input;
import beast.base.core.Input.Validate;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeInterface;
import beast.base.util.Randomizer;
import mixedemat.mutations.MutationStore;
import mixedemat.mutations.MutationStore.Mutation;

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
			double anchorTime) {
		return findGapBoundsExcluding(mutationStore, nodeId, site, anchorTime, -1, -1);
	}
	
	static double[] findGapBoundsExcluding(MutationStore mutationStore, int nodeId, int site,
			double anchorTime, int excludeIndex1, int excludeIndex2) {
		double gapStart = 0.0;
		double gapEnd = 1.0;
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
	
	// decompose sorted mutation events on a single branch into round trip pairs ex. A --> C --> A
	// avoid overcounting, ex. X --> Y --> X --> Y --> X should have 2 non overlapping pairs, not 3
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


    // find every mutation eligible for DetourMutationOperator's split move
    // everything except root flip compensations
    // because splitting a root flip compensation will leave the two mutations stuck as singleton mutations
    // that can't ever get removed
    // same as triangle operator (same reasoning)
    static List<int[]> findDetourSplitCandidates(MutationStore mutationStore, TreeInterface tree) {
    	List<int[]> candidates = new ArrayList<>();

    	for (int nodeId = 0; nodeId < tree.getNodeCount(); nodeId++) {
    		if (tree.getNode(nodeId).isRoot()) {
    			continue;
    		}
    		int count = mutationStore.getMutationCount(nodeId);

    		for (int i = 0; i < count; i++) {
    			// needs to be enabled to reach expected number of mutations
//    			if (mutationStore.getRootFlipId(nodeId, i) != -1) {
//    				continue;
//    			}

    			// crossPairId-tagged mutations are excluded: MutationTriangleOperator's down-move
    			// rediscovery of a crossPairId group looks the tag up via getFirstMutationIndex
    			// (position-dependent, not tag-free like the root-flip search), so splitting one
    			// would insert a new, earlier, untagged mutation on the same site/branch and push
    			// the tag off the "first mutation" position -- permanently orphaning that group
    			// from Triangle's down-move search while pushMutationUp keeps creating more,
    			// causing runaway mutation-count growth (confirmed via CountAblation on a tree with
    			// an internal+leaf sibling pair). Unlike pairPartner, there's no cheap re-tagging
    			// fix here since the group's other two members live on different branches entirely.
    			if (mutationStore.getCrossPairId(nodeId, i) != -1) {
    				continue;
    			}

    			// pairPartner-tagged mutations (one half of a same-branch round-trip pair) stay in
    			// the pool -- proposeSplit treats them exactly like any other candidate, inserting
    			// an intermediate state to make a genuine 3-event chain rather than resampling the
    			// pair's shared intermediate state
    			candidates.add(new int[]{nodeId, i});
    		}
    	}
    	return candidates;
    }
    
    // finds two mutation chains (ex. A --> I, I --> T on a branch)
    // that DetourMutationOperator can merge
    // different from a round trip pair because start and end state are different
    // cannot be part of a root flip pair because this can leave an orphan with no removal ability
    static List<int[]> findDetourChainCandidates(MutationStore mutationStore, TreeInterface tree) {
    	List<int[]> candidates = new ArrayList<>();

    	for (int nodeId = 0; nodeId < tree.getNodeCount(); nodeId++) {

    		Node node = tree.getNode(nodeId);
    		if (node.isRoot()) continue;

    		 final int currentNodeId = nodeId;

    		int count = mutationStore.getMutationCount(nodeId);
    		Map<Integer, List<Integer>> bySite = new HashMap<>();

    		for (int i = 0; i < count; i++) {
    			int site = mutationStore.getSiteIndex(nodeId, i);
    			bySite.computeIfAbsent(site, k -> new ArrayList<>()).add(i);
    		}

    		for (List<Integer> indices : bySite.values()) {
    			if (indices.size() < 2) continue;
    			indices.sort(Comparator.comparingDouble(idx -> mutationStore.getMutationTimes(currentNodeId, idx)));

    			for (int k = 0; k + 1 < indices.size(); k++) {
    				int firstIndex = indices.get(k);
    				int secondIndex = indices.get(k + 1);
    				
    				// must be enabled to reach expected number of mutations
//    				if (mutationStore.getRootFlipId(nodeId, firstIndex) != -1 || mutationStore.getRootFlipId(nodeId, secondIndex) != -1) {
//    					continue;
//    				}

    				// same reasoning as findDetourSplitCandidates: merging either half of a
    				// crossPairId-tagged mutation with its same-branch neighbor can move (or
    				// destroy) the tag's position, orphaning that cross-branch group from
    				// Triangle's down-move search.
    				if (mutationStore.getCrossPairId(nodeId, firstIndex) != -1
    						|| mutationStore.getCrossPairId(nodeId, secondIndex) != -1) {
    					continue;
    				}

    				byte toFirst = mutationStore.getToState(nodeId, firstIndex);
    				byte fromSecond = mutationStore.getFromState(nodeId, secondIndex);
    				byte fromFirst = mutationStore.getFromState(nodeId, firstIndex);
    				byte toSecond = mutationStore.getToState(nodeId, secondIndex);
    				
    				if (toFirst == fromSecond && fromFirst != toSecond) {
    					candidates.add(new int[] {nodeId, firstIndex, secondIndex});
    				}
    			}
    		}
    	}
    	return candidates;
    }
    
    // find the gap between parent node and first mutation on the child branch (time flowing up paret --> child)
    static double gapBeforeEarliestMutation(MutationStore mutationStore, int nodeId, int site,
    		int excludeIndex) {
    	double earliest = 1.0;
    	int count = mutationStore.getMutationCount(nodeId);
    	for (int i = 0; i < count; i++) {
    		if (i == excludeIndex || mutationStore.getSiteIndex(nodeId, i) != site) {
    			continue;
    		}
    		
    		double t = mutationStore.getMutationTimes(nodeId, i);
    		if (t < earliest) {
    			earliest = t;
    		}
    	}
    	return earliest;
    }
    
    // maps site --> index of site's earliest mutation on branch nodeId
    private static Map<Integer, Integer> earliestMutationIndexBySite(MutationStore mutationStore, int nodeId) {
    	Map<Integer, Integer> bestIndex = new HashMap<>();
    	Map<Integer, Double> bestTime = new HashMap<>();
    	int count = mutationStore.getMutationCount(nodeId);
    	
    	for (int i = 0; i < count; i++) {
    		int site = mutationStore.getSiteIndex(nodeId, i);
    		double t = mutationStore.getMutationTimes(nodeId, i);
    		Double current = bestTime.get(site);
    		
    		if (current == null || t < current) {
    			bestTime.put(site,  t);
    			bestIndex.put(site, i);
    		}
    	}
    	return bestIndex;
    }
    
    // sites eligible for root state operator's flip up move
    // both of root's child branches must have room (gap > 0) to insert new compensating mutation
    // before whatever is already there
    // false if there's an existing mutation at t = 0
    static List<Integer> findRootFlipUpEligibleSites(MutationStore mutationStore, TreeInterface tree) {
    	Node root = tree.getRoot();
    	
    	Node leftChild = root.getLeft();
    	Node rightChild = root.getRight();
    	
    	int leftId = leftChild.getNr();
    	int rightId = rightChild.getNr();

    	int nSites = mutationStore.getMutationCountsPerSiteReadOnly().length;
    	List<Integer> sites = new ArrayList<>();

    	for (int site = 0; site < nSites; site++) {
    		if (gapBeforeEarliestMutation(mutationStore, leftId, site, -1) <= 0.0) {
    			continue;
    		}

    		if (gapBeforeEarliestMutation(mutationStore, rightId, site, -1) <= 0.0) {
    			continue;
    		}
    		
    		sites.add(site);
    	}
    	return sites;
    }
    
    // sites eligible for root state operator's flip down move
    // need to check the entire tree, not just children of root, because of topology-changing operators
    // returns {site, nodeIdA, indexA, nodeIdB, indexB}
    static List<int[]> findRootFlipDownEligibleSites(MutationStore mutationStore, TreeInterface tree) {
    	int stateCount = 4;
    	
    	// bucket key: site * stateCount + toState -> candidates {nodeId, index}
    	Map<Integer, List<int[]>> buckets = new HashMap<>();

    	for (int nodeId = 0; nodeId < tree.getNodeCount(); nodeId++) {
    		if (tree.getNode(nodeId).isRoot()) {
    			continue;
    		}
    		int count = mutationStore.getMutationCount(nodeId);
    		for (int i = 0; i < count; i++) {
    			int site = mutationStore.getSiteIndex(nodeId, i);
    			if (i != earliestMutationIndex(mutationStore, nodeId, site)) {
    				continue; // not eligible for root flip if not earliest mutation (closest to parent)
    			}
    			
    			byte toState = mutationStore.getToState(nodeId, i);
    			int key = site * stateCount + toState;
    			buckets.computeIfAbsent(key, k -> new ArrayList<>()).add(new int[] {nodeId, i}); // looks up key, if key is absent, creates a new ArrayList to insert
    			}
    		}
    		
	    	// look through buckets
	    	List<int[]> eligible = new ArrayList<>();
	    	for (Map.Entry<Integer, List<int[]>> entry : buckets.entrySet()) {
	    		int site = entry.getKey() / stateCount; // get back to site component
	    		List<int[]> candidates = entry.getValue();
	    		for (int a = 0; a < candidates.size(); a++) {
	    			for (int b = a + 1; b < candidates.size(); b++) {
	    				int[] first = candidates.get(a);
	    				int[] second = candidates.get(b);
	    				if (first[0] == second[0]) {
	    					continue; // candidates can't be on the same branch
	    			}
	    				eligible.add(new int[] {site, first[0], first[1], second[0], second[1]});
	    		}
	    		}
	    	}
	    	return eligible;
    
    }

    // check if removing mutation index i would change what this branch tells children
    // ex. it's the last mutation on this site / branch and something else comes before it
    private static boolean isLatestButNotOnlyMutation(MutationStore mutationStore, int nodeId, int site, int i) {
    	if (i != latestMutationIndex(mutationStore, nodeId, site)) {
    		return false; // not the latest at all -- always safe to remove
    	}
    	return i != earliestMutationIndex(mutationStore, nodeId, site); // false only if it's also the sole mutation
    }

    static int latestMutationIndex(MutationStore mutationStore, int nodeId, int site) {
    	int bestIndex = -1;
    	double bestTime = Double.NEGATIVE_INFINITY;
    	int count = mutationStore.getMutationCount(nodeId);
    	for (int i = 0; i < count; i++) {
    		if (mutationStore.getSiteIndex(nodeId, i) != site) {
    			continue;
    		}
    		double t = mutationStore.getMutationTimes(nodeId, i);
    		if (t > bestTime) {
    			bestTime = t;
    			bestIndex = i;
    		}
    	}
    	return bestIndex; // -1 if this branch has no mutation for this site
    }
    
	// check whether the mutation just placed at (nodeId, newIndex) and pushedFromState --> pushedtoState
	// and at time newTime
	// is immediately followed (same site, same branch) by existing mutation that exactly reverses it
	// so pushedToState --> pushedFromState with nothing else in between
	// if these conditions are met, tag two mutations with tagAsPair
	static void tagIfFormsRoundTrip(MutationStore mutationStore, int nodeId, int site,
			byte pushedFromState, byte pushedToState, double newTime, int newIndex) {
		int count = mutationStore.getMutationCount(nodeId);
		int nextIndex = -1;
		double nextTime = Double.POSITIVE_INFINITY;
		int prevIndex = -1;
		double prevTime = Double.NEGATIVE_INFINITY;

		for (int i = 0; i < count; i++) {
			if (i == newIndex || mutationStore.getSiteIndex(nodeId, i) != site) {
				continue;
			}
			double t = mutationStore.getMutationTimes(nodeId, i);
			if (t > newTime && t < nextTime) {
				nextTime = t;
				nextIndex = i;
			}
			if (t < newTime && t > prevTime) {
				prevTime = t;
				prevIndex = i;
			}
		}

		// check the next mutation in time, does it reverse the current mutation?
		if (nextIndex != -1 && mutationStore.getPairPartner(nodeId, nextIndex) == -1
				&& mutationStore.getFromState(nodeId, nextIndex) == pushedToState
				&& mutationStore.getToState(nodeId, nextIndex) == pushedFromState) {
			mutationStore.tagAsPair(nodeId, newIndex, nextIndex);
			return;
		}

		// check the previous mutation in time, does the new one reverse it?
		if (prevIndex != -1 && mutationStore.getPairPartner(nodeId, prevIndex) == -1
				&& mutationStore.getFromState(nodeId, prevIndex) == pushedToState
				&& mutationStore.getToState(nodeId, prevIndex) == pushedFromState) {
			mutationStore.tagAsPair(nodeId, prevIndex, newIndex);
		}
	}
	
	// check if either child is eligible for uniform root operator
	static boolean isEligibleForUniformRoot(MutationStore mutationStore, int nodeId, int otherId, int site) {
	    int earliestIndex = earliestMutationIndex(mutationStore, nodeId, site);
	    if (earliestIndex == -1) {
	        return false; // no mutation for this site on this branch
	    }
	    if (mutationStore.getFromState(nodeId, earliestIndex) != mutationStore.getRootState(site)) {
	        return false; // earliest mutation isn't same state as root (shouldn't happen but check)
	    }
	    return MutationMoveController.gapBeforeEarliestMutation(mutationStore, otherId, site, -1) > 0.0;
	}
	
	static int earliestMutationIndex(MutationStore mutationStore, int nodeId, int site) {
	    int bestIndex = -1;
	    double bestTime = Double.POSITIVE_INFINITY;
	    int count = mutationStore.getMutationCount(nodeId);
	    for (int i = 0; i < count; i++) {
	        if (mutationStore.getSiteIndex(nodeId, i) != site) {
	            continue;
	        }
	        double t = mutationStore.getMutationTimes(nodeId, i);
	        if (t < bestTime) {
	            bestTime = t;
	            bestIndex = i;
	        }
	    }
	    return bestIndex; // -1 if this branch has no mutation for this site
	}
	
	// check if a chain has another untagged mutation that would also make a valid round trip pair
	static List<int[]> findAlternateRemovablePairs(MutationStore mutationStore, TreeInterface tree) {
		List<int[]> alternates = new ArrayList<>();
		for (int [] pair: mutationStore.getAddedMutationPairs()) {
			int nodeId = pair[0], x = pair[1], y = pair[2];
			int site = mutationStore.getSiteIndex(nodeId, x);

	        List<Integer> run = new ArrayList<>();
	        run.add(x);
	        run.add(y);

	        int cur = x;
	        while (true) {
	        	int before = adjacentMutationIndex(mutationStore, nodeId, site, x, true);
	            if (before == -1 || mutationStore.getPairPartner(nodeId, before) != -1
//	                    || mutationStore.getRootFlipId(nodeId, before) != -1
	                    || !formsRoundTrip(mutationStore, nodeId, before, cur)) {
	                break;
	            }
	            run.add(0, before);
	            cur = before;
	        }

	        cur = y;
	        while (true) {
	            int after = adjacentMutationIndex(mutationStore, nodeId, site, cur, false);
	            if (after == -1 || mutationStore.getPairPartner(nodeId, after) != -1
//	                    || mutationStore.getRootFlipId(nodeId, after) != -1
	                    || !formsRoundTrip(mutationStore, nodeId, cur, after)) {
	                break;
	            }
	            run.add(after);
	            cur = after;
	        }
	        
	        for (int i = 0; i < run.size() - 1; i++) {
	            int a = run.get(i), b = run.get(i + 1);
	            if (a == x && b == y) continue; // already included via getAddedMutationPairs()
	            alternates.add(new int[] {nodeId, a, b});
	        }
	        
		}
			return alternates;
	}
		
		// true if q, immediately after p, exactly reverses p
		private static boolean formsRoundTrip(MutationStore store, int nodeId, int p, int q) {
			return store.getFromState(nodeId, q) == store.getToState(nodeId, p)
					&& store.getToState(nodeId, q) == store.getFromState(nodeId, p);
		}
		
		// index of the mutation on nodeId / site just before or after refIndex in time, or -1
		private static int adjacentMutationIndex(MutationStore mutationStore, int nodeId, int site, int refIndex, boolean earlier) {
			double refTime = mutationStore.getMutationTimes(nodeId, refIndex);
			int best = -1;
			double bestTime = earlier ? Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY;
			int count = mutationStore.getMutationCount(nodeId);
			for (int i = 0; i < count; i++) {
				if (i == refIndex || mutationStore.getSiteIndex(nodeId, i) != site) {
					continue;
				}
				double t = mutationStore.getMutationTimes(nodeId, i);
				if (earlier && t < refTime && t >bestTime) {
					bestTime = t;
					best = i;
				}
				if (!earlier && t > refTime && t < bestTime) {
					bestTime = t;
					best = i;
				}
			}
			return best;
		}

}
