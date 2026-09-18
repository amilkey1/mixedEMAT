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

	public void setDebug(boolean debug) {
		this.debug = debug;
	}

	private static String dumpNode(MutationStore mutationStore, int nodeId) {
		StringBuilder sb = new StringBuilder();
		int count = mutationStore.getMutationCount(nodeId);
		sb.append("node").append(nodeId).append("=[");
		for (int i = 0; i < count; i++) {
			if (i > 0) sb.append(",");
			sb.append(mutationStore.getSiteIndex(nodeId, i)).append(":")
					.append(mutationStore.getFromState(nodeId, i)).append("->")
					.append(mutationStore.getToState(nodeId, i)).append("@")
					.append(mutationStore.getMutationTimes(nodeId, i));
		}
		sb.append("]");
		return sb.toString();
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
		// find two sibling branches (either may be a tip or an internal branch) that share the
		// same first mutation (closest to the parent), and merge that shared mutation onto the
		// parent branch -- if it's not part of a pair, push it up onto child branches
		// on child branches, find the gap on the bottom part of the branch, draw uniform time, then add mutation

		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();

		// find sibling branch pairs that share the same first mutation (closest to the parent)
		// the mutation MAY be part of a round-trip pair
		// in which case, pushing it down breaks that pair
		List<Node[]> eligiblePairs = findEligibleDownMoveCandidates(tree, mutationStore);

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

	        int branchOneFirst = getFirstMutationIndex(mutationStore, branchOneNodeId);
	        int branchTwoFirst = getFirstMutationIndex(mutationStore, branchTwoNodeId);

	        int site = mutationStore.getSiteIndex(branchOneNodeId, branchOneFirst);
	        byte fromState = mutationStore.getFromState(branchOneNodeId, branchOneFirst);
	        byte toState = mutationStore.getToState(branchOneNodeId, branchOneFirst);

	        // this candidate may have been found purely via a shared crossPairId (see
	        // findEligibleDownMoveCandidates), which stays valid even after the two sides' states
	        // have drifted apart (e.g. one side got split by MutationDetourOperator since the group
	        // was tagged). A merge is only actually valid if the states still genuinely match --
	        // otherwise reject outright rather than attempt to merge mismatched histories.
	        if (mutationStore.getSiteIndex(branchTwoNodeId, branchTwoFirst) != site
	                || mutationStore.getFromState(branchTwoNodeId, branchTwoFirst) != fromState
	                || mutationStore.getToState(branchTwoNodeId, branchTwoFirst) != toState) {
	            return Double.NEGATIVE_INFINITY;
	        }

	        mutationStore.markTouchedSite(site);

	        // put combined new mutation in gap at top of parent branch
	        // to avoid conflicting with existing mutations on the parent branch
	        double[] gap = MutationMoveController.findGapBounds(mutationStore, parentNodeId, site, 1.0);
	        double newTime = gap[0] + Randomizer.nextDouble() * (gap[1] - gap[0]);

	        // if both halves being merged carry the SAME cross-branch pair tag (the usual case:
	        // they were split from one originally-tagged parent mutation by an earlier
	        // pushMutationUp, and neither has been independently touched since), propagate that
	        // tag onto the merged mutation instead of releasing it, so the original pairing (e.g.
	        // a root-flip compensation) survives the round trip. Otherwise (untagged, or somehow
	        // mismatched -- e.g. one side was independently retagged by something else in the
	        // meantime) release both sides safely rather than guess -- pairPartner links don't
	        // need this since removeMutation clears those automatically
	        long branchOneFlipId = mutationStore.getRootFlipId(branchOneNodeId, branchOneFirst);
	        long branchTwoFlipId = mutationStore.getRootFlipId(branchTwoNodeId, branchTwoFirst);
	        long mergedFlipId = (branchOneFlipId != -1 && branchOneFlipId == branchTwoFlipId) ? branchOneFlipId : -1;
	        if (mergedFlipId == -1) {
	            mutationStore.releaseRootFlipCompensation(branchOneNodeId, branchOneFirst);
	            mutationStore.releaseRootFlipCompensation(branchTwoNodeId, branchTwoFirst);
	        }

	        // release any crossPairId on the two mutations being merged -- once they're reunited
	        // onto a single branch, tagIfFormsRoundTrip (below) naturally re-establishes an ordinary
	        // same-branch pairPartner tag against whatever residual is already there (if the group
	        // was originally smeared by pushMutationUp, that residual is exactly this branch's own
	        // leftover half), so the cross-branch tag has served its purpose and would otherwise be
	        // left stale. releaseCrossPair is tree-wide by id, so this also clears the group's third
	        // member (the residual) in one call, not just the two being merged here.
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
	        if (debug && (!branchOne.isLeaf() || !branchTwo.isLeaf())) {
	            System.err.println("STATE-DUMP after DOWN: " + dumpNode(mutationStore, 2) + " " + dumpNode(mutationStore, 4)
	                    + " " + dumpNode(mutationStore, 5) + " root=" + mutationStore.getRootState(site));
	            System.err.println("DIAG DOWN nonleaf branchOne=" + branchOneNodeId + "(leaf=" + branchOne.isLeaf() + ")"
	                    + " branchTwo=" + branchTwoNodeId + "(leaf=" + branchTwo.isLeaf() + ")"
	                    + " parent=" + parentNodeId + "(leaf=" + parent.isLeaf() + ")"
	                    + " site=" + site + " from=" + fromState + " to=" + toState
	                    + " eligiblePairs=" + eligiblePairs.size() + " eligibleUpMoves=" + eligibleUpMoves
	                    + " gapLength=" + gapLength + " gapLength_one=" + gapLength_one + " gapLength_two=" + gapLength_two
	                    + " logHastingsRatio=" + logHastingsRatio);
	        }
	        return logHastingsRatio;
		}


	private double pushMutationUp(double pUp) {
		// take a mutation on a parent branch and push it up onto both of its children
		// (either child may be a tip or an internal branch)

		// find the eligible branches (have a mutation and exactly two children)
		// for each child, calculate the gap time and draw a uniform time for the mutation to be placed in that gap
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

		Node childOne = parent.getChild(0);
		Node childTwo = parent.getChild(1);
		int childOneNodeId = childOne.getNr();
		int childTwoNodeId = childTwo.getNr();

		int lastIndex = getLastMutationIndex(mutationStore, parentNodeId);
		int site = mutationStore.getSiteIndex(parentNodeId, lastIndex);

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

		// if the mutation being pushed up was itself part of a cross-branch pair (e.g. a
		// root-flip compensation, tagged with some other mutation elsewhere in the tree),
		// propagate that same tag onto BOTH new child-side mutations instead of releasing it --
		// releasing would permanently sever the original pairing (stranding its other half) the
		// moment this parent happens to become split, even though the split/merge is otherwise a
		// pure relocation of the same mutation and should preserve everything about it, tag
		// included. Only release (safe no-op if untagged) when there's no tag to propagate.
		long existingFlipId = mutationStore.getRootFlipId(parentNodeId, lastIndex);
		if (existingFlipId == -1) {
			mutationStore.releaseRootFlipCompensation(parentNodeId, lastIndex);
		}

		// if the mutation being pushed up is the surviving half of a same-branch pairPartner
		// round-trip pair, removing it will (per removeMutation's own auto-untagging) leave its
		// partner as an ordinary, untagged singleton -- disconnecting it from the rest of the pair
		// entirely, since the two halves now live on different branches. Capture the partner's
		// index before removal (adjusting below for the array shift removeMutation causes) so it
		// can be re-tagged, alongside both new child-side copies, with a shared crossPairId --
		// this keeps the group findable/mergeable later even if the structural match (identical
		// states on both children) that Triangle's own down-move relies on gets broken by some
		// other operator touching just one copy in the meantime.
		int pairPartnerIndex = mutationStore.getPairPartner(parentNodeId, lastIndex);
		long existingCrossPairId = pairPartnerIndex != -1
				? mutationStore.getCrossPairId(parentNodeId, pairPartnerIndex) : -1;
		// the mutation being relocated might itself already be a cross-pair group member from an
		// earlier smearing -- that membership doesn't carry forward automatically (its identity is
		// about to be duplicated onto two new branches, which the earlier group knows nothing
		// about), so release it rather than leave the rest of that group pointing at a mutation
		// that's about to disappear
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
		int eligiblePairsAfter = findEligibleDownMoveCandidates(tree, mutationStore).size();
		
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
		if (debug && (!childOne.isLeaf() || !childTwo.isLeaf())) {
			StringBuilder full = new StringBuilder("FULL-STATE after UP: root=" + mutationStore.getRootState(site));
			for (int nid = 0; nid <= 5; nid++) full.append(" ").append(dumpNode(mutationStore, nid));
			System.err.println(full.toString());
			System.err.println("DIAG UP nonleaf parent=" + parentNodeId + "(leaf=" + parent.isLeaf() + ")"
					+ " childOne=" + childOneNodeId + "(leaf=" + childOne.isLeaf() + ")"
					+ " childTwo=" + childTwoNodeId + "(leaf=" + childTwo.isLeaf() + ")"
					+ " site=" + site + " from=" + fromState + " to=" + toState
					+ " eligibleCandidates=" + eligibleCandidates.size() + " eligiblePairsAfter=" + eligiblePairsAfter
					+ " gapLength=" + gapLength + " gapLength_one=" + gapLength_one + " gapLength_two=" + gapLength_two
					+ " logHastingsRatio=" + logHastingsRatio);
		}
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
	
	// count internal branches with exactly two children (either may be tips or internal
	// branches) whose last mutation (closest to child) exists -- can be part of a round trip
	// pair or root flip pair; splitting it breaks that tag which will be handled in pushMutationUp
	private List<Node> findEligibleUpMoveCandidates(TreeInterface tree, MutationStore mutationStore) {
		List<Node> candidates = new ArrayList<>();

		for (Node node : tree.getInternalNodes()) {
			if (node.isRoot()) {
				continue; // root has no branch
			}

			List<Node> children = node.getChildren();
			if (children.size() != 2) {
				continue; // must have exactly two children to push a mutation onto both -- see
				// triangle_generalized_rootflip_smear_regression memory: known to fail
				// MutationOperatorsExpectedMutationCountTest/GtrTest (rootFlipId smearing across an
				// internal+leaf pair), kept enabled anyway at user's explicit request
			}

			int nodeId = node.getNr();
			int lastIndex = getLastMutationIndex(mutationStore, nodeId);
			if (lastIndex < 0) {
				continue;
			}
			// EXPERIMENT (temporarily disabled 2026-09-03, trying again): this exclusion was
			// added because pushing a root-flip-tagged mutation calls releaseRootFlipCompensation,
			// which demotes both sides of the flip to ordinary/untagged mutations -- previously
			// treated as "stranding" the untouched sibling, but that's a safe, tree-wide, no-op-if-
			// untagged demotion (confirmed via MutationStore.releaseRootFlipCompensation), not an
			// invalid state. Re-enable this guard (uncomment below) if it causes problems again.
//			if (mutationStore.getRootFlipId(nodeId, lastIndex) != -1) {
//				continue;
//			}
			candidates.add(node);
		}
		return candidates;
	}
	
	private int countEligibleUpMoves(TreeInterface tree, MutationStore mutationStore) {
		return findEligibleUpMoveCandidates(tree, mutationStore).size();
	}
	
	private List<Node[]> findEligibleDownMoveCandidates(TreeInterface tree, MutationStore mutationStore) {
		// find sibling branch pairs (either may be a tip or an internal branch) that share the
		// same first mutation (closest to the parent). This must stay the exact reverse of
		// findEligibleUpMoveCandidates: pushMutationUp can place a mutation onto any pair of
		// sibling children, so this search must be able to find it again regardless of whether
		// either sibling is a tip or an internal branch, or up moves would become irreversible.
		// pushMutationDown handles removing tags if mutations are part of a pair (round trip or
		// root flip). KNOWN ISSUE: see triangle_generalized_rootflip_smear_regression memory --
		// kept enabled at user's explicit request despite the known rootFlipId 3-member-group bug.
	      List<Node[]> eligiblePairs = new ArrayList<>();

	      // iterate over every non-root node (tips and internal branches alike) as the first half
	      // of a candidate pair -- each unordered sibling pair is naturally visited twice this way
	      // (once from each side), matching the existing "eligiblePairs counts every pair twice"
	      // convention baked into the Hastings ratio below
	      for (Node branch : tree.getNodesAsArray()) {
	              Node parent = branch.getParent();
	              if (parent == null || parent.isRoot()) {
	                      continue; // no parent branch to push the mutation onto
	              }

	              Node sister = getSister(branch);
	              if (sister == null) {
	                      continue;
	              }

	              int branchFirst = getFirstMutationIndex(mutationStore, branch.getNr());
	              if (branchFirst < 0) {
	                      continue;
	              }

	              int sisterFirst = getFirstMutationIndex(mutationStore, sister.getNr());
	              if (sisterFirst < 0) {
	                      continue;
	              }

	              boolean sameSite = mutationStore.getSiteIndex(branch.getNr(), branchFirst)
	                              == mutationStore.getSiteIndex(sister.getNr(), sisterFirst);
	              boolean statesMatch = sameSite
	                              && mutationStore.getFromState(branch.getNr(), branchFirst) == mutationStore.getFromState(sister.getNr(), sisterFirst)
	                              && mutationStore.getToState(branch.getNr(), branchFirst) == mutationStore.getToState(sister.getNr(), sisterFirst);
	              // besides the usual structural match, also accept a pair tagged with the same
	              // crossPairId even if their states have since drifted apart (e.g. one side got
	              // split by MutationDetourOperator into an intermediate hop) -- this keeps a
	              // smeared group findable instead of permanently stuck once drifted. pushMutationDown
	              // re-checks the states itself and rejects (returns -Infinity) if they no longer
	              // actually match, rather than attempting an invalid merge.
	              long branchCrossPairId = mutationStore.getCrossPairId(branch.getNr(), branchFirst);
	              boolean sameCrossPair = sameSite && branchCrossPairId != -1
	                              && branchCrossPairId == mutationStore.getCrossPairId(sister.getNr(), sisterFirst);
	              if (!statesMatch && !sameCrossPair) {
	                      continue;
	              }

	              // EXPERIMENT (temporarily disabled 2026-09-03, trying again): matches the
	              // up-move exclusion in findEligibleUpMoveCandidates -- see that comment for
	              // why this is being re-tried. Re-enable this guard (uncomment below) if it
	              // causes problems again.
	//              if (mutationStore.getRootFlipId(branch.getNr(), branchFirst) != -1
	//                              || mutationStore.getRootFlipId(sister.getNr(), sisterFirst) != -1) {
	//                      continue;
	//              }

	              eligiblePairs.add(new Node[] {branch, sister});
	      }

	      return eligiblePairs;
	}

}
