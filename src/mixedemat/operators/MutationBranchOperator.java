package mixedemat.operators;

import java.util.ArrayList;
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
import beast.base.core.Description;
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
	
	private double pAdd;
	
	@Override
	public void initAndValidate() {
	}

	@Override
	public double proposal() {
		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();
		
		pAdd = 0.5; // TODO: hard coding for now - probability of adding
		int nodeCount = tree.getNodeCount();
		
		// get total mutation count and total tree length
		int totalMutations = 0;
		double totalTreeLength = 0.0;
		
		for (int i = 0; i < nodeCount; i++) {
			Node node = tree.getNode(i);
			if (!node.isRoot()) {
				totalMutations += mutationStore.getMutationCount(i);
				totalTreeLength += node.getLength();
			}
		}
		
		// find pairs of adjacent mutations at same site on same branch that reverse each other (ex. a-->c then c-->a)
		// can only remove a pair without changing the tip state
		List<int[]> mutationPairs = findMutationPairs(mutationStore, tree);
		int totalPairs = mutationPairs.size();
		
		boolean add = false;
		
		if (totalMutations == 0 || totalPairs == 0) {
			// if 0 mutations or 0 pairs of mutations, must add
			add = true;
		} else {
			double rand = Randomizer.nextDouble();
			add = rand < pAdd;
		}
		
		if (add) {
			return proposeAddMutation(totalMutations, totalTreeLength, pAdd, totalPairs);
		}
		else {
			return proposeRemoveMutation(totalMutations, totalTreeLength, pAdd, mutationPairs);
		}
	}

	// add new pair of mutations to random branch and return log-Hastings ratio (prob move / prob reverse move)
	private double proposeAddMutation(int totalMutations, double totalTreeLength, double pAdd, int totalPairs) {
		int stateCount = 4; // TODO: hard coding for now
		TreeInterface tree = treeInput.get();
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
		double pAddForward = (totalPairs == 0) ? 1.0 : pAdd;
		double pDeleteReverse = 1 - pAdd;
		List<int[]> mutationPairs = findMutationPairs(mutationStore, tree);
		int totalPairsAfter = mutationPairs.size();
		
		// TODO: I am really not sure about this, leave this for now but go back to this
		// prob of choosing this branch, site, gap interval (t1, t2), intermediate state
		// branchLength cancels out of P(branch) * P(gap | anchor uniform on branch)
		// subtraction accounts for log(1/term)
		double logQAdd = Math.log(pAddForward) - Math.log(totalTreeLength) - Math.log(nSites)
				+ Math.log(2.0) - Math.log(gapLength) - Math.log(stateCount - 1);
		
        // account for selecting this specific pair if you were going to delete
        double logQDelete = Math.log(pDeleteReverse) - Math.log(totalPairsAfter);

        return logQDelete - logQAdd;
	}
	
	// add new mutation to random branch and return log-Hastings ratio (prob move / prob reverse move)
	private double proposeRemoveMutation(int totalMutations, double totalTreeLength, double pAdd, List<int[]> mutationPairs) {
		int stateCount = 4; // TODO: hard coding for now
		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();
		int nSites = dataInput.get().getSiteCount();
		
		int totalPairs = mutationPairs.size();
		assert (totalPairs > 0);
		
		// pick an existing pair to remove
		int chosen = Randomizer.nextInt(totalPairs);
		int[] pair = mutationPairs.get(chosen);
		int nodeId = pair[0];
		int firstIndex = pair[1];
		int secondIndex = pair[2];
		
		int site = mutationStore.getSiteIndex(nodeId, firstIndex);
		double timeFirst = mutationStore.getMutationTimes(nodeId, firstIndex);
		double timeSecond = mutationStore.getMutationTimes(nodeId, secondIndex);
		double branchLength = tree.getNode(nodeId).getLength();
		
		// find that gap that reappears once the mutation pair is removed
		double gapTime = (timeFirst + timeSecond) / 2.0;
		double[] gapAfterRemoval = findGapBoundsExcluding(
				mutationStore, nodeId, site, gapTime, branchLength, firstIndex, secondIndex);
		double gapLengthAfterRemoval = gapAfterRemoval[1] - gapAfterRemoval[0];
		
		// remove the higher index first so removing it doesn't shift the lower index
		int hi = Math.max(firstIndex, secondIndex);
		int lo = Math.min(firstIndex, secondIndex);
		mutationStore.removeMutation(nodeId, hi);
		mutationStore.removeMutation(nodeId, lo);
		
		// log Hastings ratio: log(q(reverse proposal)) - log(q(forward proposal))
		// reverse proposal is adding a pair back; forward proposal is deleting the pair
		
		// TODO: unsure about hastings ratio
		
		double forwardPDelete = 1.0 - pAdd; // delete proposals
		mutationPairs = findMutationPairs(mutationStore, tree);
		int totalPairsAfter = mutationPairs.size();
		
		double reversePAdd = (totalPairsAfter == 0) ? 1.0 : pAdd;
		
		double logQDelete = Math.log(forwardPDelete) - Math.log(totalPairs); // scale by number of pairs
		
		double logQAdd = Math.log(reversePAdd) - Math.log(totalTreeLength) - Math.log(nSites)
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
    // at this site on this branch - a new pair confined here can't disturb any
    // existing mutation's recorded fromState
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
}
