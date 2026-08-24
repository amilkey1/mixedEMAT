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


    // finds every unpaired mutation across the tree
    // these are eligible for DetourMutationOperator move to split a mutation
    static List<int[]> findUnpairedMutations(MutationStore mutationStore, TreeInterface tree) {
    	List<int[]> candidates = new ArrayList<>();
    	
    	for (int nodeId = 0; nodeId < tree.getNodeCount(); nodeId++) {
    		if (tree.getNode(nodeId).isRoot()) {
    			continue;
    		}
    		int count = mutationStore.getMutationCount(nodeId);
    		
    		for (int i = 0; i < count; i++) {
    			if (mutationStore.getPairPartner(nodeId, i) == -1
    					&& mutationStore.getRootFlipId(nodeId, i) == -1) {
    				candidates.add(new int[]{nodeId, i});
    			}
    		}
    	}
    	return candidates;
    }
    
    // finds two mutation chains (ex. A --> I, I --> T on a branch)
    // that DetourMutationOperator can merge
    // different from a round trip pair because start and end state are different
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
    				
    				if (mutationStore.getPairPartner(nodeId, firstIndex) != -1
    						|| mutationStore.getPairPartner(nodeId, secondIndex) != -1
    						|| mutationStore.getRootFlipId(nodeId, firstIndex) != -1
    						|| mutationStore.getRootFlipId(nodeId, secondIndex) != -1) {
    					continue; // round-trip pairs and root-flip compensations can't be touched here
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
    		double branchLength, int excludeIndex) {
    	double earliest = branchLength;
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
    	
    	double leftLength = leftChild.getLength();
    	double rightLength = rightChild.getLength();
    	
    	int nSites = mutationStore.getMutationCountsPerSite().length;
    	List<Integer> sites = new ArrayList<>();
    	
    	for (int site = 0; site < nSites; site++) {
    		if (gapBeforeEarliestMutation(mutationStore, leftId, site, leftLength, -1) <= 0.0) {
    			continue;
    		}
    		
    		if (gapBeforeEarliestMutation(mutationStore, rightId, site, rightLength, -1) <= 0.0) {
    			continue;
    		}
    		
    		sites.add(site);
    	}
    	return sites;
    }
    
    // sites eligible for root state operator's flip down move: finds tagged compensating
    // mutation pairs by matching rootFlipId, wherever their branches currently sit in the tree
    // (not by asking which nodes are the root's CURRENT children - a mutation's branch can
    // move away from the root via WilsonBalding/SubtreeSlide, but its tag travels with it).
    // returns {site, nodeIdA, indexA, nodeIdB, indexB}
    static List<int[]> findRootFlipDownEligibleSites(MutationStore mutationStore, TreeInterface tree) {
    	Map<Long, int[]> firstSeen = new HashMap<>(); // flipId -> {nodeId, index}
    	List<int[]> eligible = new ArrayList<>();

    	for (int nodeId = 0; nodeId < tree.getNodeCount(); nodeId++) {
    		if (tree.getNode(nodeId).isRoot()) {
    			continue;
    		}
    		int count = mutationStore.getMutationCount(nodeId);
    		for (int i = 0; i < count; i++) {
    			long flipId = mutationStore.getRootFlipId(nodeId, i);
    			if (flipId == -1) {
    				continue;
    			}

    			int[] partner = firstSeen.get(flipId);
    			if (partner == null) {
    				firstSeen.put(flipId, new int[] {nodeId, i});
    				continue;
    			}

    			int otherNodeId = partner[0];
    			int otherIndex = partner[1];
    			int site = mutationStore.getSiteIndex(nodeId, i);
    			if (mutationStore.getToState(nodeId, i) == mutationStore.getToState(otherNodeId, otherIndex)) {
    				eligible.add(new int[] {site, otherNodeId, otherIndex, nodeId, i});
    			}
    		}
    	}
    	return eligible;
    }

}
