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

	public final Input<Boolean> relocateInput = new Input<>("relocate",
			"propose moving a mutation between a child branch and its parent, creating or "
			+ "consuming a compensating revert on the sibling. Off restores the operator to "
			+ "its push up / push down moves alone", true);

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
		mutationStoreInput.get().clearTouchedSites();

		// Two independent move families. The outer choice is symmetric and each family's
		// reverse lies inside the same family, so the 0.5 cancels in every Hastings ratio.
		if (relocateInput.get() && Randomizer.nextDouble() < 0.5) {
			return relocateProposal();
		}

		double pUp = 0.5; // TODO: hard coding for now
		// pUp is prob of proposing push mutation up move
		boolean up = Randomizer.nextDouble() < pUp;

		if (debug) {
			lastMoveWasUp = up;
			if (up) upAttempts++; else downAttempts++;
		}

		return up ? pushMutationUp(pUp) : pushMutationDown(pUp);
	}

	/**
	 * Moves a mutation between a child branch and its parent, creating or consuming a
	 * compensating revert on the sibling. The two states it connects are
	 *
	 *   A:  from->to on child c,          nothing on the sibling d, nothing on the parent p
	 *   B:  from->to on p,                to->from on d,            nothing on c
	 *
	 * which leave every tip in the same state, so both are consistent with the data. B
	 * carries a real share of the posterior -- on a singleton site it is where the mutation
	 * sits a little over 1% of the time -- but pushMutationDown() only ever consumes a
	 * matching pair of sibling mutations and never creates the revert, so nothing could
	 * reach B except by first adding a round trip pair to d and merging, an intermediate
	 * roughly a hundred times less likely than B itself. That bottleneck left singleton
	 * sites pinned at one mutation.
	 *
	 * Requiring exactly one mutation on the carrying branch and none on the other two makes
	 * the map between A and B a bijection, so every gap is the whole branch, every proposed
	 * time is uniform on [0,1], and the densities cancel. What remains is the ratio of the
	 * two candidate set sizes.
	 */
	private double relocateProposal() { // TODO: I think this is overly restrictive - why restricted to single mutation on a branch?
		// TODO: also need to take into account receiving branch can't be unknown
		MutationStore mutationStore = mutationStoreInput.get();

		// pick a site that has at least 1 mutation
		int nActive = mutationStore.getActiveSiteCount();
		if (nActive == 0) {
			return Double.NEGATIVE_INFINITY;
		}
		int site = mutationStore.getActiveSitesReadOnly()[Randomizer.nextInt(nActive)];

		boolean up = Randomizer.nextDouble() < 0.5;
		return up ? relocateUp(site) : relocateDown(site);
	}

	// A -> B: take the child's mutation to the parent and put the revert on the sibling
	private double relocateUp(int site) {
		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();

		List<Node> candidates = findRelocateUpCandidates(tree, mutationStore, site);
		if (candidates.isEmpty()) {
			return Double.NEGATIVE_INFINITY;
		}

		Node child = candidates.get(Randomizer.nextInt(candidates.size()));
		Node parent = child.getParent();
		Node sister = getSister(child);
		int childId = child.getNr(), parentId = parent.getNr(), sisterId = sister.getNr();

		mutationStore.markTouchedSite(site);

		int index = getFirstMutationIndex(mutationStore, childId, site);
		byte from = likelihoodInput.get().enteringStateFor(child, site, mutationStore.getRootState(site));
		byte to = mutationStore.getToState(childId, index);

		int parentLast = getLastMutationIndex(mutationStore, parentId, site);
		double gapTimeParent = parentLast  < 0 ? 1.0 : 1.0 - mutationStore.getMutationTimes(parentId, parentLast);

		int sisterFirst = getFirstMutationIndex(mutationStore, sisterId, site);
		double gapTimeSister = sisterFirst < 0 ? 1.0 : mutationStore.getMutationTimes(sisterId, sisterFirst);
	 
		mutationStore.releaseRootFlipCompensation(childId, index);
		mutationStore.releaseCrossPair(childId, index);
		mutationStore.removeMutation(childId, index);

		mutationStore.addMutationToNode(parentId, site, from, to, (1.0 - gapTimeParent) + Randomizer.nextDouble() * gapTimeParent);
		mutationStore.addMutationToNode(sisterId, site, to, from, Randomizer.nextDouble() * gapTimeSister);
		       
        // gap at the target branch
		int childFirst = getFirstMutationIndex(mutationStore, childId, site);
		double gapTimeTarget = childFirst < 0 ? 1.0 : mutationStore.getMutationTimes(childId, childFirst);
        
		int reverseCandidates = findRelocateDownCandidates(tree, mutationStore, site).size();
		if (reverseCandidates == 0) {
			return Double.NEGATIVE_INFINITY;
		}
		
		double logQForward = Math.log(0.5) - Math.log(candidates.size()) - Math.log(gapTimeParent) - Math.log(gapTimeSister);
		double logQReverse = Math.log(0.5) - Math.log(reverseCandidates) - Math.log(gapTimeTarget);
		return logQReverse - logQForward;
	}

	// B -> A: drop the parent's mutation and the sibling's revert, restore the child's
	private double relocateDown(int site) {
		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();

		List<Node[]> candidates = findRelocateDownCandidates(tree, mutationStore, site);
		if (candidates.isEmpty()) {
			return Double.NEGATIVE_INFINITY;
		}

		Node[] chosen = candidates.get(Randomizer.nextInt(candidates.size()));
		Node parent = chosen[0], reverter = chosen[1], target = chosen[2];
		int parentId = parent.getNr(), reverterId = reverter.getNr(), targetId = target.getNr();
		

		mutationStore.markTouchedSite(site);

		int parentIndex = getLastMutationIndex(mutationStore, parentId, site);
		byte from = mutationStore.getTrueFromState(parentId, parentIndex);
		byte to = mutationStore.getToState(parentId, parentIndex);
		int reverterIndex = getFirstMutationIndex(mutationStore, reverterId, site);
		
		int sisterId = getSister(target).getNr();
		
		mutationStore.releaseRootFlipCompensation(parentId, parentIndex);
		mutationStore.releaseCrossPair(parentId, parentIndex);
		mutationStore.releaseRootFlipCompensation(reverterId, reverterIndex);
		mutationStore.releaseCrossPair(reverterId, reverterIndex);
		mutationStore.removeMutation(parentId, parentIndex);
		mutationStore.removeMutation(reverterId, reverterIndex);

        // get gap at the target branch
		int targetFirst = getFirstMutationIndex(mutationStore, targetId, site);
		double gapTimeTarget = targetFirst < 0 ? 1.0 : mutationStore.getMutationTimes(targetId, targetFirst);
		
		mutationStore.addMutationToNode(targetId, site, from, to, Randomizer.nextDouble() * gapTimeTarget);

		// get gaps at the branches that would be child and parent
		int parentLast = getLastMutationIndex(mutationStore, parentId, site);
		double gapTimeParent = parentLast  < 0 ? 1.0 : 1.0 - mutationStore.getMutationTimes(parentId, parentLast);

		int sisterFirst = getFirstMutationIndex(mutationStore, sisterId, site);
		double gapTimeSister = sisterFirst < 0 ? 1.0 : mutationStore.getMutationTimes(sisterId, sisterFirst);

		
		int reverseCandidates = findRelocateUpCandidates(tree, mutationStore, site).size();
		if (reverseCandidates == 0) {
			return Double.NEGATIVE_INFINITY;
		}
		
		double logQForward = Math.log(0.5) - Math.log(candidates.size())  - Math.log(gapTimeTarget);
		double logQReverse = Math.log(0.5) - Math.log(reverseCandidates) - Math.log(gapTimeParent) - Math.log(gapTimeSister);
		return logQReverse - logQForward;

	}

	private int countAtSite(MutationStore mutationStore, int nodeId, int site) {
		return mutationStore.getMutationsAtSiteAndBranch(nodeId, site).size();
	}

	// branch is a candidate for relocateUp if there is a mutation on the branch at this site
	// sibling and parent can have mutations too as long as there is space at the bottom (child) or top (parent)
	// to add a new mutation
	private List<Node> findRelocateUpCandidates(TreeInterface tree, MutationStore mutationStore, int site) {
		List<Node> candidates = new ArrayList<>();
		for (Node child : tree.getNodesAsArray()) {
			Node parent = child.getParent();
			if (parent == null || parent.isRoot()) {
				continue; // the parent needs a branch of its own to take the mutation
			}
			Node sister = getSister(child);
			if (sister == null) {
				continue;
			}
			
			int sisterId = sister.getNr();
			int parentId = parent.getNr();
			int childId = child.getNr();
			
			if (countAtSite(mutationStore, childId, site) == 0) {
				continue;
			}
			
			// check if sister has space at the bottom of the branch
	        int sisterFirst = getFirstMutationIndex(mutationStore, sisterId, site);
	        
	        // check if parent has space at the top of the branch
	        int parentLast = getLastMutationIndex(mutationStore, parentId, site);
	        
	        double gapTimeSister = sisterFirst < 0 ? 1.0 : mutationStore.getMutationTimes(sisterId, sisterFirst);
	        double gapTimeParent = parentLast  < 0 ? 1.0 : 1.0 - mutationStore.getMutationTimes(parentId, parentLast);
	        
	        if (gapTimeSister == 0.0 || gapTimeParent == 0.0) {
	        	continue; // not a candidate
	        }

			// all three branches must be known in BOTH directions, or a configuration could
			// be a candidate here without its image being a candidate for the reverse move,
			// which would break detailed balance
			if (likelihoodInput.get().isUnknownBranch(child.getNr(), site)
					|| likelihoodInput.get().isUnknownBranch(parent.getNr(), site)
					|| likelihoodInput.get().isUnknownBranch(sister.getNr(), site)) {
				continue;
			}
			candidates.add(child);
		}
		return candidates;
	}

	// branch is a candidate for relocateDown if the parent carries the mutation, and one child has the exact revert
	private List<Node[]> findRelocateDownCandidates(TreeInterface tree, MutationStore mutationStore, int site) {
		List<Node[]> candidates = new ArrayList<>();
		for (Node parent : tree.getInternalNodes()) {
			if (parent.isRoot() || parent.getChildCount() != 2) {
				continue;
			}
			int parentId = parent.getNr();
			
			// parent must have a mutation
			if (countAtSite(mutationStore, parentId, site) == 0) {
				continue;
			}
			
	        int parentIndex = getLastMutationIndex(mutationStore, parentId, site);
	        
			byte from = mutationStore.getTrueFromState(parentId, parentIndex);
			byte to = mutationStore.getToState(parentId, parentIndex);

			for (int k = 0; k < 2; k++) {
				Node reverter = parent.getChild(k);
				Node target = parent.getChild(1 - k);
				
				// check if target has a gap to place the mutation
				int targetIndex = getFirstMutationIndex(mutationStore, target.getNr(), site);
		        double gapTimeIndex = targetIndex < 0 ? 1.0 : mutationStore.getMutationTimes(target.getNr(), targetIndex);
		        if (gapTimeIndex == 0.0) {
		        	continue; // not a candidate
		        }
		        
				if (countAtSite(mutationStore, reverter.getNr(), site) == 0) {
					continue;
				}
				
				int reverterIndex = getFirstMutationIndex(mutationStore, reverter.getNr(), site);
				
				if (mutationStore.getTrueFromState(reverter.getNr(), reverterIndex) != to
						|| mutationStore.getToState(reverter.getNr(), reverterIndex) != from) {
					continue; // not the exact revert, so this is some other history
				}
				// same predicate as findRelocateUpCandidates(), over the same three branches
				if (likelihoodInput.get().isUnknownBranch(target.getNr(), site)
						|| likelihoodInput.get().isUnknownBranch(parentId, site)
						|| likelihoodInput.get().isUnknownBranch(reverter.getNr(), site)) {
					continue;
				}
				candidates.add(new Node[] {parent, reverter, target});
			}
		}
		return candidates;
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
	        
	        // the sister may be unknown at this site: then only the known branch carries the mutation, and
	        // it moves up on its own (the mirror of pushing a mutation onto the known child alone)
	        boolean singleChild = likelihoodInput.get().isUnknownBranch(branchTwoNodeId, site);
	        if (singleChild) {
	            return pushSingleMutationDown(pUp, tree, mutationStore, site, eligiblePairs.size(), branchOne, branchTwo, parent);
	        }

	        // check if reverse move (pushMutationUp) is allowed
	        // if either child is unknown, the parent wouldn't be able to push the mutation back up to the children
	        // this shouldn't happen but check as as safeguard
			if (likelihoodInput.get().isUnknownBranch(branchOneNodeId, site)) {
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
		
		// one unknown child: the mutation goes onto the known child alone
		boolean oneUnknown = likelihoodInput.get().isUnknownBranch(childOneNodeId, site);
		boolean twoUnknown = likelihoodInput.get().isUnknownBranch(childTwoNodeId, site);
		if (oneUnknown && twoUnknown) {
			return Double.NEGATIVE_INFINITY;
		}
		if (oneUnknown || twoUnknown) {
			return pushSingleMutationUp(pUp, tree, mutationStore, site, eligibleCandidates.size(), parent,
					oneUnknown ? childTwo : childOne, lastIndex);
		}

		mutationStore.markTouchedSite(site);

		byte fromState = mutationStore.getTrueFromState(parentNodeId, lastIndex);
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
	
	// push the parent's last mutation onto its one known child, at a time drawn uniformly in the gap at the
	// top (parent end) of that child. the unknown child gets nothing: it has no state to constrain.
	// one time is replaced by one time, so there is no gap factor beyond the new time's own 1 / gap
	private double pushSingleMutationUp(double pUp, TreeInterface tree, MutationStore mutationStore, int site,
			int nEligibleUp, Node parent, Node knownChild, int lastIndex) {
		int parentNodeId = parent.getNr();
		int childNodeId = knownChild.getNr();

		mutationStore.markTouchedSite(site);

		byte fromState = mutationStore.getTrueFromState(parentNodeId, lastIndex);
		byte toState = mutationStore.getToState(parentNodeId, lastIndex);

		double[] gapChild = MutationMoveController.findGapBounds(mutationStore, childNodeId, site, 0.0);
		double gapLengthChild = gapChild[1] - gapChild[0];
		double newTime = gapChild[0] + Randomizer.nextDouble() * gapLengthChild;

		// the gap the removed mutation leaves at the end of the parent branch (the reverse move draws from it)
		double[] gap = MutationMoveController.findGapBoundsExcluding(mutationStore, parentNodeId, site, 1.0, lastIndex, -1);
		double gapLength = gap[1] - gap[0];

		long existingFlipId = mutationStore.getRootFlipId(parentNodeId, lastIndex);
		if (existingFlipId == -1) {
			mutationStore.releaseRootFlipCompensation(parentNodeId, lastIndex);
		}
		int pairPartnerIndex = mutationStore.getPairPartner(parentNodeId, lastIndex);
		long existingCrossPairId = pairPartnerIndex != -1
				? mutationStore.getCrossPairId(parentNodeId, pairPartnerIndex) : -1;
		mutationStore.releaseCrossPair(parentNodeId, lastIndex);

		mutationStore.removeMutation(parentNodeId, lastIndex);
		if (pairPartnerIndex != -1 && pairPartnerIndex > lastIndex) {
			pairPartnerIndex--;
		}

		int newIndex = mutationStore.getMutationCount(childNodeId);
		mutationStore.addMutationToNode(childNodeId, site, fromState, toState, newTime);

		if (existingFlipId != -1) {
			mutationStore.tagRootFlipCompensation(childNodeId, newIndex, existingFlipId);
		}
		if (pairPartnerIndex != -1) {
			long crossPairId = existingCrossPairId != -1 ? existingCrossPairId : mutationStore.newCrossPairId();
			mutationStore.tagCrossPair(parentNodeId, pairPartnerIndex, crossPairId);
			mutationStore.tagCrossPair(childNodeId, newIndex, crossPairId);
		}
		MutationMoveController.tagIfFormsRoundTrip(mutationStore, childNodeId, site, fromState, toState, newTime, newIndex);

		int eligibleDownAfter = findEligibleDownMoveCandidates(tree, mutationStore, site).size();

		// forward: choose up, choose this parent, one time in the child's gap
		// reverse: choose down, choose this single-child candidate (listed once, so no factor 2), one time in the parent's gap
		double qForward = Math.log(pUp) - Math.log(nEligibleUp) - Math.log(gapLengthChild);
		double qReverse = Math.log(1 - pUp) - Math.log(eligibleDownAfter) - Math.log(gapLength);
		return qReverse - qForward;
	}

	// the reverse: the known child's first mutation (closest to the parent) moves onto the end of the parent
	// branch, when its sister is unknown
	private double pushSingleMutationDown(double pUp, TreeInterface tree, MutationStore mutationStore, int site,
			int nEligibleDown, Node knownBranch, Node unknownSister, Node parent) {
		int childNodeId = knownBranch.getNr();
		int parentNodeId = parent.getNr();

		if (likelihoodInput.get().isUnknownBranch(childNodeId, site)) {
			return Double.NEGATIVE_INFINITY;
		}
		int childFirst = getFirstMutationIndex(mutationStore, childNodeId, site);
		if (childFirst < 0) {
			return Double.NEGATIVE_INFINITY;
		}

		mutationStore.markTouchedSite(site);

		byte fromState = likelihoodInput.get().enteringStateFor(knownBranch, site, mutationStore.getRootState(site));
		byte toState = mutationStore.getToState(childNodeId, childFirst);

		double[] gap = MutationMoveController.findGapBounds(mutationStore, parentNodeId, site, 1.0);
		double newTime = gap[0] + Randomizer.nextDouble() * (gap[1] - gap[0]);
		double gapLength = gap[1] - gap[0];

		long flipId = mutationStore.getRootFlipId(childNodeId, childFirst);
		if (flipId == -1) {
			mutationStore.releaseRootFlipCompensation(childNodeId, childFirst);
		}
		mutationStore.releaseCrossPair(childNodeId, childFirst);

		mutationStore.removeMutation(childNodeId, childFirst);
		mutationStore.addMutationToNode(parentNodeId, site, fromState, toState, newTime);
		int newIndex = mutationStore.getMutationCount(parentNodeId) - 1;
		if (flipId != -1) {
			mutationStore.tagRootFlipCompensation(parentNodeId, newIndex, flipId);
		}
		MutationMoveController.tagIfFormsRoundTrip(mutationStore, parentNodeId, site, fromState, toState, newTime, newIndex);

		// the gap the reverse move draws from: the top of the child, now that the mutation has left it
		double[] gapChild = MutationMoveController.findGapBounds(mutationStore, childNodeId, site, 0.0);
		double gapLengthChild = gapChild[1] - gapChild[0];
		int eligibleUpAfter = countEligibleUpMoves(tree, mutationStore, site);

		double qForward = Math.log(1 - pUp) - Math.log(nEligibleDown) - Math.log(gapLength);
		double qReverse = Math.log(pUp) - Math.log(eligibleUpAfter) - Math.log(gapLengthChild);
		return qReverse - qForward;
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

	              // an unknown sister carries no mutation, and a mutation on this branch alone can move up
	              // to the parent: a single-child candidate, counted once (an ordinary pair is counted from
	              // both sides)
	              if (likelihoodInput.get().isUnknownBranch(sister.getNr(), site)) {
	                      if (!likelihoodInput.get().isUnknownBranch(branch.getNr(), site)) {
	                              eligiblePairs.add(new Node[] {branch, sister});
	                      }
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