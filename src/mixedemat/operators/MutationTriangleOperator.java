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
import mixedemat.likelihood.EmatLikelihood;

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
     public final Input<EmatLikelihood> likelihoodInput = new Input<>("likelihood", "emat likelihood for unknown branch tracking", Validate.REQUIRED);

	private boolean lastMoveWasUp;
	private boolean debug = false;
	private int upAttempts = 0, upAccepts = 0, downAttempts = 0, downAccepts = 0;

	public void setDebug(boolean debug) {
		this.debug = debug;
	}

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
		// find two sibling branches, tip or internal, that share same first mutation (closest to parent)
		// merge shared mutation onto the parent branch

		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();

        // start by picking a random site
		int nSites = mutationStore.dataInput.get().getSiteCount();
		int site =  Randomizer.nextInt(nSites);
		
		// find sibling branch pairs that share the same first mutation (closest to the parent)
		// the mutation MAY be part of a round-trip pair
		// in which case, pushing it down breaks that pair and pair identity needs to be removed
		List<Node[]> eligiblePairs = findEligibleDownMoveCandidates(tree, mutationStore, site);

	        if (eligiblePairs.isEmpty()) {
	        	return Double.NEGATIVE_INFINITY; // no eligible mutations to move
	        }
	        
	        Node[] chosen = eligiblePairs.get(Randomizer.nextInt(eligiblePairs.size()));
	        Node branchOne = chosen[0];
	        Node branchTwo = chosen[1];
	        Node parent = branchOne.getParent();

	        int branchOneNodeId = branchOne.getNr();
	        int branchTwoNodeId = branchTwo.getNr();
	        int parentNodeId = parent.getNr();

	        int branchOneFirst = getFirstMutationIndex(mutationStore, branchOneNodeId, site);
	        int branchTwoFirst = getFirstMutationIndex(mutationStore, branchTwoNodeId, site);

			
//	        int site = mutationStore.getSiteIndex(branchOneNodeId, branchOneFirst);
	        byte fromState = likelihoodInput.get().enteringStateFor(branchOne, site, mutationStore.getRootState(site));
	        byte toState = mutationStore.getToState(branchOneNodeId, branchOneFirst);
	        
	        // check if reverse move (pushMutationUp) is allowed
	        // if either child is unknown, the parent wouldn't be able to push the mutation back up to the children
	        // this shouldn't happen but check as as safeguard
			if (likelihoodInput.get().isUnknownBranch(branchOneNodeId, site)
					|| likelihoodInput.get().isUnknownBranch(branchTwoNodeId, site)) {
				return Double.NEGATIVE_INFINITY;
			}

			// candidate may have been found through shared crossPairId
			// crossPairId may still be valid even if two sides' states have been split
			// check that the merge is still valid (states match)
	        if (mutationStore.getSiteIndex(branchTwoNodeId, branchTwoFirst) != site
	                || mutationStore.getToState(branchTwoNodeId, branchTwoFirst) != toState) {
	            return Double.NEGATIVE_INFINITY;
	        }

	        mutationStore.markTouchedSite(site);

	        // put combined new mutation in gap at top of parent branch
	        // to avoid conflicting with existing mutations on the parent branch
	        double[] gap = MutationMoveController.findGapBounds(mutationStore, parentNodeId, site, 1.0);
	        double newTime = gap[0] + Randomizer.nextDouble() * (gap[1] - gap[0]);

	        // if both sides being merged carry the same cross-branch pair tag
	        // propagate that tag onto the merged mutation instead of releasing it
	        // so the new merged mutation can maintain its original pair
	        long branchOneFlipId = mutationStore.getRootFlipId(branchOneNodeId, branchOneFirst);
	        long branchTwoFlipId = mutationStore.getRootFlipId(branchTwoNodeId, branchTwoFirst);
	        long mergedFlipId = (branchOneFlipId != -1 && branchOneFlipId == branchTwoFlipId) ? branchOneFlipId : -1;
	        if (mergedFlipId == -1) {
	            mutationStore.releaseRootFlipCompensation(branchOneNodeId, branchOneFirst);
	            mutationStore.releaseRootFlipCompensation(branchTwoNodeId, branchTwoFirst);
	        }

	        // release any crossPairId on the mutations being merged
	        // tagIfFormsRoundTrip will reestablish necessary pairings
	        mutationStore.releaseCrossPair(branchOneNodeId, branchOneFirst);
	        mutationStore.releaseCrossPair(branchTwoNodeId, branchTwoFirst);

	        mutationStore.removeMutation(branchOneNodeId, branchOneFirst);
	        mutationStore.removeMutation(branchTwoNodeId, branchTwoFirst);
	        mutationStore.addMutationToNode(parentNodeId, site, fromState, toState, newTime);

	        int newParentIndex = mutationStore.getMutationCount(parentNodeId) - 1;
	        if (mergedFlipId != -1) {
	            mutationStore.tagRootFlipCompensation(parentNodeId, newParentIndex, mergedFlipId);
	        }

	        // if the parent branch already had a mutation immediately following this merged one,
	        // and it exactly reverses it, tag as pair
	        MutationMoveController.tagIfFormsRoundTrip(mutationStore, parentNodeId, site, fromState, toState, newTime, newParentIndex);

	        // gap near the parent end (time 0) of each child branch
	        // find the gap up to the next mutation on each child branch
	        double[] gapOne = MutationMoveController.findGapBounds(mutationStore, branchOneNodeId, site, 0.0);
	        double[] gapTwo = MutationMoveController.findGapBounds(mutationStore, branchTwoNodeId, site, 0.0);
	        
	        double gapLength_one = gapOne[1] - gapOne[0];
	        double gapLength_two = gapTwo[1] - gapTwo[0];

	        int eligibleUpMoves = countEligibleUpMoves(tree, mutationStore, site);
	        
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
		// take a mutation on a parent branch and push it up onto both of its children
		// (either child may be a tip or an internal branch)

		// find the eligible branches (have a mutation and exactly two children)
		// for each child, calculate the gap time and draw a uniform time for the mutation to be placed in that gap
		// add and remove mutations as needed

		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();

		// start by picking a random site
		int nSites = mutationStore.dataInput.get().getSiteCount();
		int site =  Randomizer.nextInt(nSites);
		
		List<Node> eligibleCandidates = findEligibleUpMoveCandidates(tree, mutationStore, site);

		if (eligibleCandidates.isEmpty()) {
			return Double.NEGATIVE_INFINITY; // no eligible mutations
		}

		Node parent = eligibleCandidates.get(Randomizer.nextInt(eligibleCandidates.size()));
		int parentNodeId = parent.getNr();

		Node childOne = parent.getChild(0);
		Node childTwo = parent.getChild(1);
		int childOneNodeId = childOne.getNr();
		int childTwoNodeId = childTwo.getNr();

		// TODO: need to do this by site not across all sites
		
		int lastIndex = getLastMutationIndex(mutationStore, parentNodeId, site);
		
		// check if proposal is on an unknown branch
		if (likelihoodInput.get().isUnknownBranch(childOneNodeId, site) || likelihoodInput.get().isUnknownBranch(childTwoNodeId, site)) {
			return Double.NEGATIVE_INFINITY;
		}

		mutationStore.markTouchedSite(site);

		byte fromState = mutationStore.getFromState(parentNodeId, lastIndex);
		byte toState = mutationStore.getToState(parentNodeId, lastIndex);

		// gap on each child branch (near time 0, parent end) to place the mutations
		double[] gapOne = MutationMoveController.findGapBounds(mutationStore, childOneNodeId, site, 0.0);
		double[] gapTwo = MutationMoveController.findGapBounds(mutationStore, childTwoNodeId, site, 0.0);

		double gapLength_one = gapOne[1] - gapOne[0];
		double gapLength_two = gapTwo[1] - gapTwo[0];

		double newChildOneTime = gapOne[0] + Randomizer.nextDouble() * gapLength_one;
		double newChildTwoTime = gapTwo[0] + Randomizer.nextDouble() * gapLength_two;

		// find the gap the removed mutation leaves behind on parent branch
		// needed for the hastings ratio
		double[] gap = MutationMoveController.findGapBoundsExcluding(mutationStore, parentNodeId, site, 1.0, lastIndex, -1);
		double gapLength = gap[1] - gap[0];

		// if the mutation being pushed up was part of a cross-branch pair
		// propagate that same tag onto both new child mutations instead of releasing it
		// because releasing would strand the original pairing
		// only release if no tag
		long existingFlipId = mutationStore.getRootFlipId(parentNodeId, lastIndex);
		if (existingFlipId == -1) {
			mutationStore.releaseRootFlipCompensation(parentNodeId, lastIndex);
		}

		// if the mutation being pushed up is the surviving half of a same-branch pairPartner round-trip pair
		// removing would leave the partner as a stranded singleton
		// so save the partner's index before removal
		// and retag with shared crossPairId
		int pairPartnerIndex = mutationStore.getPairPartner(parentNodeId, lastIndex);
		long existingCrossPairId = pairPartnerIndex != -1
				? mutationStore.getCrossPairId(parentNodeId, pairPartnerIndex) : -1;
		
		// release cross pair if the mutation being moved was part of a cross pair
		// don't propagate the pair id because the mutation will be removed
		mutationStore.releaseCrossPair(parentNodeId, lastIndex);

		mutationStore.removeMutation(parentNodeId, lastIndex);
		if (pairPartnerIndex != -1 && pairPartnerIndex > lastIndex) {
			pairPartnerIndex--; // removeMutation shifted everything after lastIndex down by one
		}

		int newChildOneIndex = mutationStore.getMutationCount(childOneNodeId);
		mutationStore.addMutationToNode(childOneNodeId, site, fromState, toState, newChildOneTime);
		int newChildTwoIndex = mutationStore.getMutationCount(childTwoNodeId);
		mutationStore.addMutationToNode(childTwoNodeId, site, fromState, toState, newChildTwoTime);

		if (existingFlipId != -1) {
			mutationStore.tagRootFlipCompensation(childOneNodeId, newChildOneIndex, existingFlipId);
			mutationStore.tagRootFlipCompensation(childTwoNodeId, newChildTwoIndex, existingFlipId);
		}

		if (pairPartnerIndex != -1) {
			long crossPairId = existingCrossPairId != -1 ? existingCrossPairId : mutationStore.newCrossPairId();
			mutationStore.tagCrossPair(parentNodeId, pairPartnerIndex, crossPairId);
			mutationStore.tagCrossPair(childOneNodeId, newChildOneIndex, crossPairId);
			mutationStore.tagCrossPair(childTwoNodeId, newChildTwoIndex, crossPairId);
		}

		// if either child branch already had a mutation immediately following the one we just
		// placed, and it exactly reverses it (same site, toState->fromState back to back with
		// nothing between), that's a self-contained round trip
		// tag it as a pair so it's independently eligible for other operator's pair removals
		MutationMoveController.tagIfFormsRoundTrip(mutationStore, childOneNodeId, site, fromState, toState, newChildOneTime, newChildOneIndex);
		MutationMoveController.tagIfFormsRoundTrip(mutationStore, childTwoNodeId, site, fromState, toState, newChildTwoTime, newChildTwoIndex);

		// find the eligible candidates after the move
		// for the hastings ratio
		int eligiblePairsAfter = findEligibleDownMoveCandidates(tree, mutationStore, site).size();
		
        // Q(reverse) =
        // prob choosing down move = 1 - pUp
        // prob choosing this pair to move = 2 / n eligible pairs (2 because eligible pairs counts every pair twice ex. AB and BA)
        // prob choosing a new time = 1 / gap len
        
        // Q(forward) =
        // prob choosing up move = pUp
        // prob choosing this mutation to push up = 1 / eligible up moves
        // prob choosing 2 new times = 1 / gap len 1 ^ 2 * 1 / gap len 2 ^ 2
		
//		double qForward = Math.log(pUp) - Math.log(eligibleCandidates.size()) - Math.log(gapLength_one * tip.getLength()) - Math.log(gapLength_two * sister.getLength());
//		double qReverse = Math.log(1 - pUp) - Math.log(eligiblePairsAfter) + Math.log(2) - Math.log(gapLength * parent.getLength());

		double qForward = Math.log(pUp) - Math.log(eligibleCandidates.size()) - Math.log(gapLength_one) - Math.log(gapLength_two);
		double qReverse = Math.log(1 - pUp) - Math.log(eligiblePairsAfter) + Math.log(2) - Math.log(gapLength);


		double logHastingsRatio = qReverse - qForward;
		return logHastingsRatio;
	}
	
	// this function gets the index of the mutation farthest from the parent (largest time)
	private int getFirstMutationIndex(MutationStore mutationStore, int nodeId, int site) {
		// get mutation times on branch
		List<Integer> mutationIndices =  mutationStore.getMutationsAtSiteAndBranch(nodeId, site);
		if (mutationIndices.isEmpty()) {
			return -1;
		}
		else {
			// sort mutations by time
			int first = mutationIndices.get(0);
			double firstTime = mutationStore.getMutationTimes(nodeId,  first);
			
			for (int i : mutationIndices) {
				double t = mutationStore.getMutationTimes(nodeId, i);
				if (t < firstTime) {
					firstTime = t;
					first = i;
				}
			}
			return first;
		}
	}
	
	// this function gets the index of the mutation farthest from the parent (largest time)
	private int getLastMutationIndex(MutationStore mutationStore, int nodeId, int site) {
		// get mutation times on branch
		List<Integer> mutationIndices =  mutationStore.getMutationsAtSiteAndBranch(nodeId, site);
		if (mutationIndices.isEmpty()) {
			return -1;
		}
		else {
			// sort mutations by time
			int last = mutationIndices.get(0);
			double lastTime = mutationStore.getMutationTimes(nodeId,  last);
			
			for (int i : mutationIndices) {
				double t = mutationStore.getMutationTimes(nodeId, i);
				if (t > lastTime) {
					lastTime = t;
					last = i;
				}
			}
			return last;
		}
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
	
	// count internal branches with exactly 2 children (tips or internal branches)
	// whose last mutation (closest to child) exists
	// can be part of any existing pairing
	private List<Node> findEligibleUpMoveCandidates(TreeInterface tree, MutationStore mutationStore, int site) {
		List<Node> candidates = new ArrayList<>();

		for (Node node : tree.getInternalNodes()) {
			if (node.isRoot()) {
				continue; // root has no branch
			}

			List<Node> children = node.getChildren();
			if (children.size() != 2) {
				continue; // must have exactly two children to push a mutation onto both
			}

			int nodeId = node.getNr();
			int lastIndex = getLastMutationIndex(mutationStore, nodeId, site);
			if (lastIndex < 0) {
				continue;
			}
			candidates.add(node);
		}
		return candidates;
	}
	
	private int countEligibleUpMoves(TreeInterface tree, MutationStore mutationStore, int site) {
		return findEligibleUpMoveCandidates(tree, mutationStore, site).size();
	}
	
	// count sibling branch pairs (tip or internal branch) that share same first mutation (closest to parent)
	
	private List<Node[]> findEligibleDownMoveCandidates(TreeInterface tree, MutationStore mutationStore, int site) {
	      List<Node[]> eligiblePairs = new ArrayList<>();

	      // walk through every non-root node
	      // every unordered sibling pair visited twice (once from each side)
	      // TODO: maybe just visit each one once and remove the log(2) from the hastings ratio
	      for (Node branch : tree.getNodesAsArray()) {
	              Node parent = branch.getParent();
	              if (parent == null || parent.isRoot()) {
	                      continue; // no parent branch to push the mutation onto
	              }

	              Node sister = getSister(branch);
	              if (sister == null) {
	                      continue;
	              }

	              int branchFirst = getFirstMutationIndex(mutationStore, branch.getNr(), site);
	              if (branchFirst < 0) {
	                      continue;
	              }

	              int sisterFirst = getFirstMutationIndex(mutationStore, sister.getNr(), site);
	              if (sisterFirst < 0) {
	                      continue;
	              }

	              boolean sameSite = mutationStore.getSiteIndex(branch.getNr(), branchFirst)
	                              == mutationStore.getSiteIndex(sister.getNr(), sisterFirst);
	              boolean statesMatch = sameSite
	                              && mutationStore.getToState(branch.getNr(), branchFirst) == mutationStore.getToState(sister.getNr(), sisterFirst);

	              long branchCrossPairId = mutationStore.getCrossPairId(branch.getNr(), branchFirst);
	              boolean sameCrossPair = sameSite && branchCrossPairId != -1
	                              && branchCrossPairId == mutationStore.getCrossPairId(sister.getNr(), sisterFirst);
	              if (!statesMatch && !sameCrossPair) {
	                      continue;
	              }

	              eligiblePairs.add(new Node[] {branch, sister});
	      }

	      return eligiblePairs;
	}

}