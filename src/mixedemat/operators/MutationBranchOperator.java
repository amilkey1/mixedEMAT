package mixedemat.operators;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.HashMap;
import java.util.Map;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.core.Input.Validate;
import beast.base.inference.Operator;
import beast.base.inference.StateNode;
import beast.base.util.Randomizer;
import beast.base.evolution.tree.Tree;
import beast.base.evolution.tree.TreeInterface;
import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.tree.Node;
import mixedemat.mutations.*;


// this class proposes new mutations and deletes old mutations
@Description("Proposes adding and deleting mutations.")
public class MutationBranchOperator extends Operator {
	// inputs for XML parsing
	public final Input<Tree> treeInput = new Input<> (
			"tree", "Tree containing mutations for operator", Validate.REQUIRED);
	
	public final Input<MutationStore> mutationStoreInput = new Input<> (
			"mutationStore", "store containing mutation events", Validate.REQUIRED);
	
    public final Input<Alignment> dataInput = new Input<>(
            "alignment", 
            "uninformative sites only", 
            Input.Validate.REQUIRED);
	
    private boolean lastMoveWasAdd;
    private boolean debug = false;
    
	private int addAttempts = 0, addAccepts = 0, deleteAttempts = 0, deleteAccepts = 0;
	
	@Override
	public void initAndValidate() {
	}

	@Override
	public double proposal() {
		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();
		double pAdd = 0.5; // TODO: hard coding for now
		double totalTreeLength = 0.0;
		for (int i = 0; i < tree.getNodeCount(); i++) {
			Node node = tree.getNode(i);
			if (!node.isRoot()) totalTreeLength += node.getLength();
		}
		boolean add = Randomizer.nextDouble() < pAdd;
		
		if (debug) {
			lastMoveWasAdd = add;
			if (add) {
				addAttempts++;
			} else {
				deleteAttempts++;
			}
			
			if ((addAttempts + deleteAttempts) % 100 == 0) {
			    System.err.println("add=" + addAccepts + "/" + addAttempts
			            + " delete=" + deleteAccepts + "/" + deleteAttempts);
			}
		}
		
		List<int[]> mutationPairs = findMutationPairs(mutationStore, tree);
		
		if (debug) {
			int totalPairs = mutationPairs.size();
			int nodeCount = tree.getNodeCount();
			int totalMutations = 0;
			
			for (int i = 0; i < nodeCount; i++) {
				Node node = tree.getNode(i);
				if (!node.isRoot()) {
					totalMutations += mutationStore.getMutationCount(i);
				}
			}
			
			if (Randomizer.nextDouble() < 0.01) { // sample ~1% of proposals to keep output manageable
				System.err.println("STATE totalMutations=" + totalMutations + " totalPairs=" + totalPairs);
			}
			}
		
		return add ? proposeAddMutation(totalTreeLength, pAdd) : proposeRemoveMutation(totalTreeLength, pAdd, mutationPairs);
	}
	
	@Override
	public void accept() {
	    super.accept();
	    if (debug) {
	    	if (lastMoveWasAdd) addAccepts++; else deleteAccepts++;
	    }
	}

	// add new pair of mutations to random branch and return log-Hastings ratio (prob move / prob reverse move)
	private double proposeAddMutation(double totalTreeLength, double pAdd) {
		int stateCount = 4; // TODO: hard coding for now
		MutationStore mutationStore = mutationStoreInput.get();
		int nSites = dataInput.get().getSiteCount();
		
		// choose a non-root branch, weighted by tree length
		Node selectedNode = sampleBranchByLength(totalTreeLength);
		int nodeId = selectedNode.getNr();
		double branchLength = selectedNode.getLength();
		
        // get a random site
        int site = Randomizer.nextInt(nSites);
		
		// pick a mutation time
		double distanceBetweenMutations = Randomizer.nextDouble() * branchLength;
		double[] gap = findGapBounds(mutationStore, nodeId, site, distanceBetweenMutations, branchLength);
		double gapStart = gap[0];
		double gapEnd = gap[1];
		double gapLength = gapEnd - gapStart;
		
		assert (gapLength != 0.0);
		
		// pick two times within the gap and sort them
		double a = gapStart + Randomizer.nextDouble() * gapLength;
		double b = gapStart + Randomizer.nextDouble() * gapLength;
		double t1 = Math.min(a, b);
		double t2 = Math.max(a, b);
		
		// find state that is in effect through the whole gap time
		byte baseState = mutationStore.getStateAtTime(nodeId, site, gapStart);
		
		// pick an intermediate state that is different from baseState
		int draw = Randomizer.nextInt(stateCount - 1);
		byte intermediateState = (byte) (draw < baseState ? draw : draw + 1);
		
		// insert the new pair
		// baseState --> intermediateState --> baseState
		mutationStore.addMutationToNode(nodeId, site, baseState, intermediateState, t1);
		mutationStore.addMutationToNode(nodeId, site, intermediateState, baseState, t2);
		
		// log Hastings ratio log(q(reverse / delete proposal)) - log(q(forward / add proposal))
		List<int[]> localPairsAfter = findMutationPairsAtSite(mutationStore, nodeId, site);
		int totalLocalPairsAfter = localPairsAfter.size();
		
		// log (QAdd) accounts for:
			// prob choosing to add instead of delete
			// choose a branch for the mutation (weighted by total tree length)
			// choose that site (1 / nSites)
			// choose that particular time increment - prob choosing two times uniformly and ordering them is 1 / (time) ^2
			// choose the toState (1 / (nStates - 1))
		
		// log (Qdelete) accounts for:
			// prob choosing to delete instead of add
			// choose a branch to delete (weighted by total tree length)
			// choose that site (1 / nSites)
			// choose that pair (1 / totalPairs)
		
		double logQAdd = Math.log(pAdd) - Math.log(totalTreeLength) - Math.log(nSites)
				+ Math.log(2.0) - Math.log(gapLength) - Math.log(stateCount - 1);
		double logQDelete = Math.log(1 - pAdd) - Math.log(totalTreeLength) - Math.log(nSites) - Math.log(totalLocalPairsAfter);
		
        return logQDelete - logQAdd;
	}
	
	// remove pair of mutations from random branch and return log-Hastings ratio (prob move / prob reverse move)
	private double proposeRemoveMutation(double totalTreeLength, double pAdd, List<int[]> mutationPairs) {
		if (mutationPairs.isEmpty()) {
			return Double.NEGATIVE_INFINITY; // can't delete
			// keep add and delete proposals symmetric so just reject the move
		}
		
		MutationStore mutationStore = mutationStoreInput.get();
		TreeInterface tree = treeInput.get();
		int nSites = dataInput.get().getSiteCount();
		int stateCount = 4;
		
		int[] pair = pickPairWeightedByBranchLength(mutationPairs, tree); // choose from existing mutations
		int nodeId = pair[0];
		int firstIndex = pair[1], secondIndex = pair[2];
		double branchLength = tree.getNode(nodeId).getLength();
		int site = mutationStore.getSiteIndex(nodeId, firstIndex);
		
		List<int[]> localPairs = findMutationPairsAtSite(mutationStore, nodeId, site);
		
		double timeFirst = mutationStore.getMutationTimes(nodeId, firstIndex);
		double timeSecond = mutationStore.getMutationTimes(nodeId, secondIndex);
		double gapTime = (timeFirst + timeSecond) / 2.0;
		double[] gapAfterRemoval = findGapBoundsExcluding(
				mutationStore, nodeId, site, gapTime, branchLength, firstIndex, secondIndex);
		double gapLengthAfterRemoval = gapAfterRemoval[1] - gapAfterRemoval[0];
		
		// if another mutation came after the pair that's being removed,
		// the fromState needs to change
		if (gapAfterRemoval[1] < branchLength) {
			int nextIndex = -1;
			int count = mutationStore.getMutationCount(nodeId);
			for (int i = 0; i < count; i++) {
				if (i == firstIndex || i == secondIndex) continue;
				if (mutationStore.getSiteIndex(nodeId, i) == site 
						&& mutationStore.getMutationTimes(nodeId, i) == gapAfterRemoval[1]) {
					nextIndex = i;
					break;
				}
			}
			if (nextIndex != -1) {
				byte correctedFromState = mutationStore.getStateAtTime(nodeId, site, gapAfterRemoval[0]);
				mutationStore.setFromState(nodeId, nextIndex, correctedFromState);
			}
		}
		
		// remove the higher index first so removing it doesn't shift the lower index
		int hi = Math.max(firstIndex, secondIndex);
		int lo = Math.min(firstIndex, secondIndex);
		mutationStore.removeMutation(nodeId, hi);
		mutationStore.removeMutation(nodeId, lo);
		
		// log Hastings ratio: log(q(reverse proposal)) - log(q(forward proposal))
		// reverse proposal is adding a pair back; forward proposal is deleting the pair
		
	// log (QAdd) accounts for:
		// prob choosing to add instead of delete
		// choose a branch for the mutation (weighted by total tree length)
		// choose that site (1 / nSites)
		// choose that particular time increment - prob choosing two times uniformly and ordering them is 1 / (time) ^2
		// choose the toState (1 / (nStates - 1))
	
	// log (Qdelete) accounts for:
		// prob choosing to delete instead of add
		// choose a branch to delete (weighted by total tree length)
		// choose that site (1 / nSites)
		// choose that pair (1 / totalPairs)
		
		double logQDelete = Math.log(1 - pAdd) - Math.log(totalTreeLength) - Math.log(nSites) - Math.log(localPairs.size());
		double logQAdd = Math.log(pAdd) - Math.log(totalTreeLength) - Math.log(nSites) 
				+ Math.log(2.0) - Math.log(gapLengthAfterRemoval) - Math.log(stateCount - 1);
		
		return logQAdd - logQDelete;
	}
	
	private Node sampleBranchByLength(double totalTreeLength) {
		TreeInterface tree = treeInput.get();
		double rand = Randomizer.nextDouble();
		double r = rand * totalTreeLength;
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
		// fallback safety
		return tree.getRoot().getChild(0);
	}
	
	@Override
	public List<StateNode> listStateNodes() { // override default Operator method
		// populate state nodes
		// for beast2 MCMC code
		List<StateNode> stateNodes = new ArrayList<>();
		if (mutationStoreInput.get() != null) {
			stateNodes.add(mutationStoreInput.get());
		}
		return stateNodes;
	}
	
	private List<int[]> findMutationPairs(MutationStore mutationStore, TreeInterface tree) {
		List<int[]> pairs = new ArrayList<>();
		int nodeCount = tree.getNodeCount();
		
		for (int nd = 0; nd < nodeCount; nd++) {
			Node node = tree.getNode(nd);
			int nodeId = nd;
			
			if (node.isRoot()) {
				continue;
			}
			
			int count = mutationStore.getMutationCount(nodeId);
			if (count < 2) {
				continue;
			}
			
			// group branch's mutation indices by site
			Map<Integer, List<Integer>> mutationIndicesBySite = new HashMap<>();
			for (int i = 0; i < count; i++) {
				int site = mutationStore.getSiteIndex(nodeId, i);
				mutationIndicesBySite.computeIfAbsent(site,  k -> new ArrayList<>()).add(i);
			}
			
			for (List<Integer> indices : mutationIndicesBySite.values()) {
				if (indices.size() < 2) {
					continue;
				}
				
				indices.sort((x, y) -> Double.compare(
						mutationStore.getMutationTimes(nodeId, x),
						mutationStore.getMutationTimes(nodeId, y)));
				
				for (int k = 0; k < indices.size() - 1; k++) {
					int first = indices.get(k);
					int second = indices.get(k+1);
					
					byte from1 = mutationStore.getFromState(nodeId, first);
					byte to1 = mutationStore.getToState(nodeId, first);
					byte from2 = mutationStore.getFromState(nodeId, second);
					byte to2 = mutationStore.getToState(nodeId, second);
					
					if (to1 == from2 && from1 == to2) {
						pairs.add(new int[] {nodeId, first, second});
					}
				}
			}
		}
		return pairs;
	}
	
    // bounds of the interval around anchorTime that contains no other mutation
    // at this site on this branch
	// a new pair added in here can't mess up any existing mutations
    private double[] findGapBounds(MutationStore mutationStore, int nodeId, int site,
                    double anchorTime, double branchLength) {
            return findGapBoundsExcluding(mutationStore, nodeId, site, anchorTime, branchLength, -1, -1);
    }
    
    private double[] findGapBoundsExcluding(MutationStore mutationStore, int nodeId, int site,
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
    
    private List<int[]> findMutationPairsAtSite(MutationStore mutationStore, int nodeId, int site) {
    	List<int[]> pairs = new ArrayList<>();
    	int count = mutationStore.getMutationCount(nodeId);
    	List<Integer> indices = new ArrayList<>();
    	
    	for (int i = 0; i < count; i++) {
    		if (mutationStore.getSiteIndex(nodeId,  i) == site) indices.add(i);
    	}
    	if (indices.size() < 2) return pairs;
    	indices.sort(Comparator.comparingDouble(idx -> mutationStore.getMutationTimes(nodeId, idx)));
    	for (int k = 0; k < indices.size() - 1; k++) {
    		int first = indices.get(k), second = indices.get(k+1);
    		byte from1 = mutationStore.getFromState(nodeId, first), to1 = mutationStore.getToState(nodeId, first);
    		byte from2 = mutationStore.getFromState(nodeId, second), to2 = mutationStore.getToState(nodeId, second);
    		if (to1 == from2 && from1 == to2) pairs.add(new int[] {nodeId, first, second});
    	}
    	return pairs;
    }
    
    // note this function slightly over weights a specific location if >1 mutation pair present
    private int[] pickPairWeightedByBranchLength(List<int[]> pairs, TreeInterface tree) {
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
}
