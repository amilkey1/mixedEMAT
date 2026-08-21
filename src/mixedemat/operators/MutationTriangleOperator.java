package mixedemat.operators;

import java.util.ArrayList;
import java.util.List;

import beast.base.core.Input;
import beast.base.core.Input.Validate;
import beast.base.evolution.tree.Tree;
import beast.base.inference.Operator;
import beast.base.util.Randomizer;
import mixedemat.mutations.MutationStore;
import beast.base.evolution.tree.TreeInterface;
import beast.base.evolution.tree.Node;

// this class will hold an operator that moves between class 1 mutation and 2+ mutations
// triangle operator
// ex:

// | | |		| | |
// x x |  <-->	| | |
//  -- |		 -- |
//   | | 		  x	|
//   | |		  | |
//   --			   --

// TODO: this class is currently unreachable because two tip mutations will be parsimony informative

public class MutationTriangleOperator extends Operator {

	 public final Input<Tree> treeInput = new Input<>("tree", "Tree containing mutations for operator", Validate.REQUIRED);
     public final Input<MutationStore> mutationStoreInput = new Input<>("mutationStore", "store containing mutation events", Validate.REQUIRED);

	private boolean lastMoveWasUp;
	private boolean debug = true;
	private int upAttempts = 0, upAccepts = 0, downAttempts = 0, downAccepts = 0;

	@Override
	public void initAndValidate() {
		// TODO Auto-generated method stub

	}

	@Override
	public double proposal() {
		double pUp = 0.5; // TODO: hard coding for now
		// pUp is prob of proposing push mutation up move
		boolean up = Randomizer.nextDouble() < pUp;

		if (debug) {
			lastMoveWasUp = up;
			if (up) upAttempts++; else downAttempts++;

			if ((upAttempts + downAttempts) % 100 == 0) {
				System.err.println("triangleUp=" + upAccepts + "/" + upAttempts
						+ " triangleDown=" + downAccepts + "/" + downAttempts);
			}
		}

		return up ? pushMutationUp(pUp) : pushMutationDown(pUp);
	}

	@Override
	public void accept() {
		super.accept();
		if (debug) {
			if (lastMoveWasUp) upAccepts++; else downAccepts++;
		}
	}

	private double pushMutationDown(double pUp) {
		// take first mutation on a non-tip branch (meaning closest to 0)
		// if it's not part of a pair, push it up onto child branches
		// on child branches, find the gap on the bottom part of the branch, draw uniform time, then add mutation
		
		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();
		
		// find sister tip pairs that share the same first mutation (closest to the parent)
		// mutation cannot be part of a round-trip pair on either tip branch
		List<Node[]> eligiblePairs = findEligibleDownMoveCandidates(tree, mutationStore);

	        
	        if (eligiblePairs.isEmpty()) {
	        	return Double.NEGATIVE_INFINITY; // no eligible mutations to move
	        }
	        
	        Node[] chosen = eligiblePairs.get(Randomizer.nextInt(eligiblePairs.size()));
	        Node tip = chosen[0];
	        Node sister = chosen[1];
	        Node parent = tip.getParent();
	        
	        int tipNodeId = tip.getNr();
	        int sisterNodeId = sister.getNr();
	        int parentNodeId = parent.getNr();
	        
	        int tipFirst = getFirstMutationIndex(mutationStore, tipNodeId);
	        int sisterFirst = getFirstMutationIndex(mutationStore, sisterNodeId);
	        
	        int site = mutationStore.getSiteIndex(tipNodeId, tipFirst);
	        byte fromState = mutationStore.getFromState(tipNodeId, tipFirst);
	        byte toState = mutationStore.getToState(tipNodeId, tipFirst);
	        
	        // put combined new mutation in gap at top of parent branch
	        // to avoid conflicting with existing mutations on the parent branch
	        double parentBranchLength = parent.getLength();
	        double[] gap = MutationMoveController.findGapBounds(mutationStore, parentNodeId, site, parentBranchLength, parentBranchLength);
	        double newTime = gap[0] + Randomizer.nextDouble() * (gap[1] - gap[0]);
	        
	        mutationStore.removeMutation(tipNodeId, tipFirst);
	        mutationStore.removeMutation(sisterNodeId, sisterFirst);
	        mutationStore.addMutationToNode(parentNodeId, site, fromState, toState, newTime);
	        
	        double tipBranchLength = tip.getLength();
	        double sisterBranchLength = sister.getLength();
	        
	        // gap near the parent end (time 0) of each child branch
	        // find the gap up to the next mutation on each child branch
	        double[] gapOne = MutationMoveController.findGapBounds(mutationStore, tipNodeId, site, 0.0, tipBranchLength);
	        double[] gapTwo = MutationMoveController.findGapBounds(mutationStore, sisterNodeId, site, 0.0, sisterBranchLength);
	        
	        double gapLength_one = gapOne[1] - gapOne[0];
	        double gapLength_two = gapTwo[1] - gapTwo[0];
	        
	        int eligibleUpMoves = countEligibleUpMoves(tree, mutationStore);
	        
	        double gapLength = gap[1] - gap[0];
	        
	        double qForward = Math.log(1 - pUp) - Math.log(eligiblePairs.size()) - Math.log(gapLength) + Math.log(2);
	        // 2 accounts for fact that eligible pairs counts every pair twice (ex. AB and BA)
	        double qReverse = Math.log(pUp) - Math.log(eligibleUpMoves) - Math.log(gapLength_one) - Math.log(gapLength_two);
	        
	        double logHastingsRatio = qReverse - qForward;
	        return logHastingsRatio;
		}


	private double pushMutationUp(double pUp) {
		// take a mutation on a parent and push it up onto two tip children
		
		// find the eligible branches (have a mutation and two tip children)
		// for each tip, calculate the gap time and draw a uniform time for the mutation to be placed in that gap
		// add and remove mutations as needed
		// calculate the hastings ratio
		
		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();
		
		List<Node> eligibleCandidates = findEligibleUpMoveCandidates(tree, mutationStore);
		
		if (eligibleCandidates.isEmpty()) {
			return Double.NEGATIVE_INFINITY; // no eligible mutations
		}
		
		Node parent = eligibleCandidates.get(Randomizer.nextInt(eligibleCandidates.size()));
		int parentNodeId = parent.getNr();
		
		Node tip = parent.getChild(0);
		Node sister = parent.getChild(1);
		int tipNodeId = tip.getNr();
		int sisterNodeId = sister.getNr();
		
		int lastIndex = getLastMutationIndex(mutationStore, parentNodeId);
		int site = mutationStore.getSiteIndex(parentNodeId, lastIndex);
		byte fromState = mutationStore.getFromState(parentNodeId, lastIndex);
		byte toState = mutationStore.getToState(parentNodeId, lastIndex);
		
		// gap on each child branch (near time 0, parent end) to place the mutations
		double tipBranchLength = tip.getLength();
		double sisterBranchLength = sister.getLength();
		
		double[] gapOne = MutationMoveController.findGapBounds(mutationStore, tipNodeId, site, 0.0, tipBranchLength);
		double[] gapTwo = MutationMoveController.findGapBounds(mutationStore, sisterNodeId, site, 0.0, sisterBranchLength);
		
		double gapLength_one = gapOne[1] - gapOne[0];
		double gapLength_two = gapTwo[1] - gapTwo[0];
		
		double newTipTime = gapOne[0] + Randomizer.nextDouble() * gapLength_one;
		double newSisterTime = gapTwo[0] + Randomizer.nextDouble() * gapLength_two;
		
		// find the gap the removed mutation leaves behind on parent branch
		// needed for the hastings ratio
		double parentBranchLength = parent.getLength();
		double[] gap = MutationMoveController.findGapBoundsExcluding(mutationStore, parentNodeId, site, parentBranchLength, parentBranchLength, lastIndex, -1);
		double gapLength = gap[1] - gap[0];
		
		mutationStore.removeMutation(parentNodeId, lastIndex);
		mutationStore.addMutationToNode(tipNodeId, site, fromState, toState, newTipTime);
		mutationStore.addMutationToNode(sisterNodeId, site, fromState, toState, newSisterTime);
		
		// find the eligible candidates after the move
		// for the hastings ratio
		int eligiblePairsAfter = findEligibleDownMoveCandidates(tree, mutationStore).size();
		
		double qForward = Math.log(pUp) - Math.log(eligibleCandidates.size()) - Math.log(gapLength_one) - Math.log(gapLength_two);
		double qReverse = Math.log(1 - pUp) - Math.log(eligiblePairsAfter) + Math.log(2) - Math.log(gapLength);
		

		double logHastingsRatio = qReverse - qForward;
		return logHastingsRatio;
	}
	
	// this function gets the index of the mutation closest to the parent (smallest time = lowest time on branch)
	private int getFirstMutationIndex(MutationStore mutationStore, int nodeId) {
		int count = mutationStore.getMutationCount(nodeId);
		if (count == 0) {
			return -1;
		}
		
		int firstIndex = 0;
		double bestTime = mutationStore.getMutationTimes(nodeId, 0);
		for (int i = 1; i < count; i++) {
			double time = mutationStore.getMutationTimes(nodeId, i);
			if (time < bestTime) {
				bestTime = time;
				firstIndex = i;
			}
		}
		return firstIndex;
	}
	
	// this function gets the index of the mutation furthest from the parent (largest time)
	private int getLastMutationIndex(MutationStore mutationStore, int nodeId) {
		int count = mutationStore.getMutationCount(nodeId);
		if (count == 0) {
			return -1;
		}
		
		int lastIndex = 0;
		double bestTime = mutationStore.getMutationTimes(nodeId, 0);
		for (int i = 1; i < count; i++) {
			double time = mutationStore.getMutationTimes(nodeId, i);
			if (time > bestTime) {
				bestTime = time;
				lastIndex = i;
			}
		}
		return lastIndex;
	}
	
	private Node getSister(Node node) {
	    Node parent = node.getParent();
	    if (parent == null) {
	        return null;
	    }
	    for (Node child : parent.getChildren()) {
	        if (child.getNr() != node.getNr()) {
	            return child;
	        }
	    }
	    return null;
	}
	
	// counts internal branches who have two tip children
	// whose last mutation (closest to child) exists
	// and isn't part of a round-trip pair
	// this counts the number of options pushMutationUp could have to split back the mutation onto the child branches
	private List<Node> findEligibleUpMoveCandidates(TreeInterface tree, MutationStore mutationStore) {
		List<Node> candidates = new ArrayList<>();
		
		for (Node node : tree.getInternalNodes()) {
			if (node.isRoot()) {
				continue; // root has no branch
			}
			
			List<Node> children = node.getChildren();
			if (children.size() != 2 || !children.get(0).isLeaf() || !children.get(1).isLeaf()) {
				continue; // both children must be leaves
			}
			
			int nodeId = node.getNr();
			int lastIndex = getLastMutationIndex(mutationStore, nodeId);
			if (lastIndex < 0 || mutationStore.getPairPartner(nodeId, lastIndex) != -1) {
				continue;
			}
			candidates.add(node);
		}
		return candidates;
	}
	
	private int countEligibleUpMoves(TreeInterface tree, MutationStore mutationStore) {
		return findEligibleUpMoveCandidates(tree, mutationStore).size();
	}
	
	private List<Node[]> findEligibleDownMoveCandidates(TreeInterface tree, MutationStore mutationStore) {
	      // find sister tip pairs that share the same first mutation (closest to the parent)
	      // mutation cannot be part of a round-trip pair on either tip branch
	      List<Node[]> eligiblePairs = new ArrayList<>();

	      for (Node tip : tree.getExternalNodes()) {
	              Node parent = tip.getParent();
	              if (parent == null || parent.isRoot()) {
	                      continue; // no parent branch to push the mutation onto
	              }

	              Node sister = getSister(tip);
	              if (sister == null || !sister.isLeaf()) {
	                      continue;
	              }

	              int tipFirst = getFirstMutationIndex(mutationStore, tip.getNr());
	              if (tipFirst < 0 || mutationStore.getPairPartner(tip.getNr(), tipFirst) != -1) {
	                      continue;
	              }

	              int sisterFirst = getFirstMutationIndex(mutationStore, sister.getNr());
	              if (sisterFirst < 0 || mutationStore.getPairPartner(sister.getNr(), sisterFirst) != -1) {
	                      continue;
	              }

	              if (mutationStore.getSiteIndex(tip.getNr(), tipFirst) != mutationStore.getSiteIndex(sister.getNr(), sisterFirst)
	                              || mutationStore.getFromState(tip.getNr(), tipFirst) != mutationStore.getFromState(sister.getNr(), sisterFirst)
	                              || mutationStore.getToState(tip.getNr(), tipFirst) != mutationStore.getToState(sister.getNr(), sisterFirst)) {
	                      continue;
	              }

	              eligiblePairs.add(new Node[] {tip, sister});
	      }

	      return eligiblePairs;
	}

}
