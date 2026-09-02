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

public class MutationTriangleOperator extends Operator {

	 public final Input<Tree> treeInput = new Input<>("tree", "Tree containing mutations for operator", Validate.REQUIRED);
     public final Input<MutationStore> mutationStoreInput = new Input<>("mutationStore", "store containing mutation events", Validate.REQUIRED);

	private boolean lastMoveWasUp;
	private boolean debug = false;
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
		
		mutationStoreInput.get().clearTouchedSites();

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
		// the mutation MAY be part of a round-trip pair
		// in which case, pushing it down breaks that pair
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
	        
	        mutationStore.markTouchedSite(site);
	        
	        byte fromState = mutationStore.getFromState(tipNodeId, tipFirst);
	        byte toState = mutationStore.getToState(tipNodeId, tipFirst);
	        
	        // put combined new mutation in gap at top of parent branch
	        // to avoid conflicting with existing mutations on the parent branch
	        double[] gap = MutationMoveController.findGapBounds(mutationStore, parentNodeId, site, 1.0);
	        double newTime = gap[0] + Randomizer.nextDouble() * (gap[1] - gap[0]);
	        
	        // free either mutation's cross-branch partner tag (if any) before removal --
	        // pairPartner links don't need this since removeMutation clears those automatically
	        mutationStore.releaseRootFlipCompensation(tipNodeId, tipFirst);
	        mutationStore.releaseRootFlipCompensation(sisterNodeId, sisterFirst);
	        mutationStore.removeMutation(tipNodeId, tipFirst);
	        mutationStore.removeMutation(sisterNodeId, sisterFirst);
	        mutationStore.addMutationToNode(parentNodeId, site, fromState, toState, newTime);
	        
	        // gap near the parent end (time 0) of each child branch
	        // find the gap up to the next mutation on each child branch
	        double[] gapOne = MutationMoveController.findGapBounds(mutationStore, tipNodeId, site, 0.0);
	        double[] gapTwo = MutationMoveController.findGapBounds(mutationStore, sisterNodeId, site, 0.0);
	        
	        double gapLength_one = gapOne[1] - gapOne[0];
	        double gapLength_two = gapTwo[1] - gapTwo[0];

	        int eligibleUpMoves = countEligibleUpMoves(tree, mutationStore);
	        
	        double gapLength = gap[1] - gap[0];
	        
	        // Q(forward) =
	        // prob choosing down move = 1 - pUp
	        // prob choosing this pair to move = 2 / n eligible pairs (2 because eligible pairs counts every pair twice ex. AB and BA)
	        // prob choosing a new time = 1 / gap len
	        // multiply gap len by branch len to get absolute time of mutation
	        
	        // Q(reverse) =
	        // prob choosing up move = pUp
	        // prob choosing this mutation to push up = 1 / eligible up moves
	        // prob choosing 2 new times = 1 / gap len 1 ^ 2 * 1 / gap len 2 ^ 2
	        // multiply gap len by branch len to get absolute time of mutation
	        
//	        double qForward = Math.log(1 - pUp) - Math.log(eligiblePairs.size()) - Math.log(gapLength * parent.getLength()) + Math.log(2);
//	        double qReverse = Math.log(pUp) - Math.log(eligibleUpMoves) - Math.log(gapLength_one * tip.getLength()) - Math.log(gapLength_two * sister.getLength());
	        
	        double qForward = Math.log(1 - pUp) - Math.log(eligiblePairs.size()) - Math.log(gapLength) + Math.log(2);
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
		
		mutationStore.markTouchedSite(site);
		
		byte fromState = mutationStore.getFromState(parentNodeId, lastIndex);
		byte toState = mutationStore.getToState(parentNodeId, lastIndex);
		
		// gap on each child branch (near time 0, parent end) to place the mutations
		double[] gapOne = MutationMoveController.findGapBounds(mutationStore, tipNodeId, site, 0.0);
		double[] gapTwo = MutationMoveController.findGapBounds(mutationStore, sisterNodeId, site, 0.0);

		double gapLength_one = gapOne[1] - gapOne[0];
		double gapLength_two = gapTwo[1] - gapTwo[0];

		double newTipTime = gapOne[0] + Randomizer.nextDouble() * gapLength_one;
		double newSisterTime = gapTwo[0] + Randomizer.nextDouble() * gapLength_two;

		// find the gap the removed mutation leaves behind on parent branch
		// needed for the hastings ratio
		double[] gap = MutationMoveController.findGapBoundsExcluding(mutationStore, parentNodeId, site, 1.0, lastIndex, -1);
		double gapLength = gap[1] - gap[0];
		
		// free the cross-branch partner's tag (if any) before this mutation is replaced
		mutationStore.releaseRootFlipCompensation(parentNodeId, lastIndex);
		mutationStore.removeMutation(parentNodeId, lastIndex);

		int newTipIndex = mutationStore.getMutationCount(tipNodeId);
		mutationStore.addMutationToNode(tipNodeId, site, fromState, toState, newTipTime);
		int newSisterIndex = mutationStore.getMutationCount(sisterNodeId);
		mutationStore.addMutationToNode(sisterNodeId, site, fromState, toState, newSisterTime);

		// if either child branch already had a mutation immediately following the one we just
		// placed, and it exactly reverses it (same site, toState->fromState back to back with
		// nothing between), that's a self-contained round trip
		// tag it as a pair so it's independently eligible for other operator's pair removals
		tagIfFormsRoundTrip(mutationStore, tipNodeId, site, fromState, toState, newTipTime, newTipIndex);
		tagIfFormsRoundTrip(mutationStore, sisterNodeId, site, fromState, toState, newSisterTime, newSisterIndex);

		// find the eligible candidates after the move
		// for the hastings ratio
		int eligiblePairsAfter = findEligibleDownMoveCandidates(tree, mutationStore).size();
		
        // Q(reverse) =
        // prob choosing down move = 1 - pUp
        // prob choosing this pair to move = 2 / n eligible pairs (2 because eligible pairs counts every pair twice ex. AB and BA)
        // prob choosing a new time = 1 / gap len
        // multiply gap len by branch len to get absolute time of mutation
        
        // Q(forward) =
        // prob choosing up move = pUp
        // prob choosing this mutation to push up = 1 / eligible up moves
        // prob choosing 2 new times = 1 / gap len 1 ^ 2 * 1 / gap len 2 ^ 2
        // multiply gap len by branch len to get absolute time of mutation
		
//		double qForward = Math.log(pUp) - Math.log(eligibleCandidates.size()) - Math.log(gapLength_one * tip.getLength()) - Math.log(gapLength_two * sister.getLength());
//		double qReverse = Math.log(1 - pUp) - Math.log(eligiblePairsAfter) + Math.log(2) - Math.log(gapLength * parent.getLength());

		double qForward = Math.log(pUp) - Math.log(eligibleCandidates.size()) - Math.log(gapLength_one) - Math.log(gapLength_two);
		double qReverse = Math.log(1 - pUp) - Math.log(eligiblePairsAfter) + Math.log(2) - Math.log(gapLength);

		
		double logHastingsRatio = qReverse - qForward;
		return logHastingsRatio;
	}
	
	// check whether the mutation just placed at (nodeId, newIndex) and pushedFromState --> pushedtoState
	// and at time newTime
	// is immediately followed (same site, same branch) by existing mutation that exactly reverses it
	// so pushedToState --> pushedFromState with nothing else in between
	// if these conditions are met, tag two mutations with tagAsPair
	private void tagIfFormsRoundTrip(MutationStore mutationStore, int nodeId, int site,
			byte pushedFromState, byte pushedToState, double newTime, int newIndex) {
		int count = mutationStore.getMutationCount(nodeId);
		int nextIndex = -1;
		double nextTime = Double.POSITIVE_INFINITY;

		for (int i = 0; i < count; i++) {
			if (i == newIndex || mutationStore.getSiteIndex(nodeId, i) != site) {
				continue;
			}
			double t = mutationStore.getMutationTimes(nodeId, i);
			if (t > newTime && t < nextTime) {
				nextTime = t;
				nextIndex = i;
			}
		}

		if (nextIndex == -1) {
			return; // nothing existing on this branch at this site to pair with
		}

		if (mutationStore.getPairPartner(nodeId, nextIndex) != -1) {
			// already tagged as pair with another mutation
			// do nothing to avoid overwriting that tag
			return;
		}

		if (mutationStore.getFromState(nodeId, nextIndex) == pushedToState
				&& mutationStore.getToState(nodeId, nextIndex) == pushedFromState) {
			mutationStore.tagAsPair(nodeId, newIndex, nextIndex);
		}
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
	
	// this function gets the index of the mutation farthest from the parent (largest time)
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
	
	// count internal branches who have two tip children whose last mutation (closest to child) exists
	// can be part of a round trip pair or root flip pair
	// splitting it breaks that tag which will be handled in pushMutationUp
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
			if (lastIndex < 0) {
				continue;
			}
			// cannot be part of a root flip pair -- pushing it would release both sides of the
			// tag (releaseRootFlipCompensation) while leaving the untouched sibling stranded,
			// with no way for RootStateOperator to ever find and reverse that flip again
			if (mutationStore.getRootFlipId(nodeId, lastIndex) != -1) {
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
		// find sister tip pairs that share the same first mutation (closest to the parent).
		// pushMutationDown handles removing tags if mutations are part of a pair (round trip or root flip)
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
	              if (tipFirst < 0) {
	                      continue;
	              }

	              int sisterFirst = getFirstMutationIndex(mutationStore, sister.getNr());
	              if (sisterFirst < 0) {
	                      continue;
	              }

	              if (mutationStore.getSiteIndex(tip.getNr(), tipFirst) != mutationStore.getSiteIndex(sister.getNr(), sisterFirst)
	                              || mutationStore.getFromState(tip.getNr(), tipFirst) != mutationStore.getFromState(sister.getNr(), sisterFirst)
	                              || mutationStore.getToState(tip.getNr(), tipFirst) != mutationStore.getToState(sister.getNr(), sisterFirst)) {
	                      continue;
	              }

	              // cannot be part of a root flip pair -- see the matching check in
	              // findEligibleUpMoveCandidates for why breaking one side strands the other
	              if (mutationStore.getRootFlipId(tip.getNr(), tipFirst) != -1
	                              || mutationStore.getRootFlipId(sister.getNr(), sisterFirst) != -1) {
	                      continue;
	              }

	              eligiblePairs.add(new Node[] {tip, sister});
	      }

	      return eligiblePairs;
	}

}
