package mixedemat.operators;

import java.util.ArrayList;
import java.util.List;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.core.Input.Validate;
import beast.base.inference.Operator;
import beast.base.inference.StateNode;
import beast.base.util.Randomizer;
import beast.base.evolution.tree.Tree;
import beast.base.evolution.tree.TreeInterface;
import beast.base.evolution.tree.Node;
import mixedemat.mutations.*;
import mixedemat.likelihood.EmatLikelihood;


// this class proposes new mutation pairs and deletes existing mutation pairs
//should only move mutations within a class (MutationClassOperator handles between class moves)

@Description("Proposes adding and deleting mutations.")
public class MutationBranchOperator extends Operator {
	// inputs for XML parsing
	public final Input<Tree> treeInput = new Input<> (
			"tree", "Tree containing mutations for operator", Validate.REQUIRED);
	
	public final Input<MutationStore> mutationStoreInput = new Input<> (
			"mutationStore", "store containing mutation events", Validate.REQUIRED);
	
	public final Input<EmatLikelihood> likelihoodInput = new Input<>("likelihood", "emat likelihood for unknown branch tracking", Validate.REQUIRED);
	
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
		
		mutationStoreInput.get().clearTouchedSites();
		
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
		
		List<int[]> mutationPairs = mutationStore.getAddedMutationPairs();
		mutationPairs.addAll(MutationMoveController.findAlternateRemovablePairs(mutationStore, tree));
		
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
			
			if (Randomizer.nextDouble() < 0.1) { // sample ~10% of proposals to keep output manageable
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
	// must stay within the 2+ class, so can only add if there are at least 2 mutations in existence
	private double proposeAddMutation(double totalTreeLength, double pAdd) {
		int stateCount = 4; // TODO: hard coding for now
		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();
		
		// get random site within 2+ class
		// based on pair count not raw mutation count because remove mutations can only remove pairs
		// if there's a singleton mutation, it's not removable so the site shouldn't be eligible
		
//		int[] pairCounts = mutationStore.getPairCountsPerSite();
		int[] mutationCounts = mutationStore.getMutationCountsPerSiteReadOnly();
		List<Integer> highSites = MutationMoveController.sitesInCountRange(mutationCounts, 2, Integer.MAX_VALUE);
		
//		List<Integer> highSites = MutationMoveController.sitesInCountRange(pairCounts, 1, Integer.MAX_VALUE);
		
		if (highSites.isEmpty()) {
			return Double.NEGATIVE_INFINITY; // no sites are in class 2+, so no pair can be added under this operator
		}
		
		int nHigh = highSites.size();
		int site = highSites.get(Randomizer.nextInt(nHigh));
		
		mutationStore.markTouchedSite(site);
		
		// choose a non-root branch, weighted by tree length
		Node selectedNode = MutationMoveController.sampleBranchByLength(tree, totalTreeLength);
		int nodeId = selectedNode.getNr();
		double branchLength = selectedNode.getLength();
		
		// check if proposal is on an unknown branch
		if (likelihoodInput.get().isUnknownBranch(nodeId, site)) {
			return Double.NEGATIVE_INFINITY;
		}
		
		// pick a mutation time
		double distanceBetweenMutations = Randomizer.nextDouble();
		double[] gap = MutationMoveController.findGapBounds(mutationStore, nodeId, site, distanceBetweenMutations);
		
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
		
		// insert the new pair and keep track of the pair added
		// baseState --> intermediateState --> baseState
		mutationStore.addMutationPair(nodeId, site, baseState, intermediateState, t1, t2);

		// log Hastings ratio log(q(reverse aka delete proposal)) - log(q(forward aka add proposal))
//		int[] pairCountsAfter = mutationStore.getPairCountsPerSite();

//		List<int[]> addedPairsAfter = mutationStore.getAddedMutationPairs();
//		List<int[]> eligiblePairsAfter = MutationMoveController.filterPairsBySiteCountRange(addedPairsAfter, mutationStore,
//				pairCountsAfter, 2, Integer.MAX_VALUE);
		
		int[] pairCountsAfter = mutationStore.getPairCountsPerSite();
		
		List<int[]> addedPairsAfter = mutationStore.getAddedMutationPairs();
		addedPairsAfter.addAll(MutationMoveController.findAlternateRemovablePairs(mutationStore, tree));
		
		int[] mutationCountsAfter = mutationStore.getMutationCountsPerSiteReadOnly();
		List<int[]> eligiblePairsAfter = MutationMoveController.filterPairsBySiteCountRange(addedPairsAfter, mutationStore,
		        mutationCountsAfter, 4, Integer.MAX_VALUE);
		
		int totalLocalPairsAfter = 0;
		for (int[] p : eligiblePairsAfter) {
			if (p[0] == nodeId && mutationStore.getSiteIndex(p[0], p[1]) == site) totalLocalPairsAfter++;
		}

		double treeLengthWithPairs = MutationMoveController.totalTreeLengthForPairs(eligiblePairsAfter, treeInput.get());

		
		// log Hastings ratio: log(q(reverse proposal)) - log(q(forward proposal))
		// reverse proposal is deleting the pair; forward proposal is adding a pair
		
		// log (QAdd) accounts for:
		// prob choosing to add instead of delete
		// choose branch weighted by total tree length = branch len / tree len
		// choose that site (1 / nHigh)
		// choose that particular time increment within gap length found - prob choosing two times uniformly and ordering them is 1 / (gap len) ^2
		// choose the toState (1 / (nStates - 1))
		// gap length must be multiplied by branch length to get absolute mutation time because gap length ~ [0,1] (relative time)
	
		// log (Qdelete) accounts for:
		// prob choosing to delete instead of add
		// choose a branch to delete (weighted by total tree length) = branch len / tree len
		// choose that pair (1 / n eligible pairs)

//		double logQAdd = Math.log(pAdd) - Math.log(totalTreeLength) - Math.log(nHigh) // TODO: check through this - what about gap length?
//				+ Math.log(2.0) - Math.log(gapLength * branchLength) - Math.log(gapLength * branchLength) - Math.log(stateCount - 1);
//		double logQDelete = Math.log(1 - pAdd) - Math.log(treeLengthWithPairs) - Math.log(totalLocalPairsAfter)
//				+ Math.log(branchLength);
		
//		double logQAdd = Math.log(pAdd) - Math.log(totalTreeLength) - Math.log(nHigh) // TODO: check through this - what about gap length?
//				+ Math.log(2.0) - Math.log(gapLength) - Math.log(gapLength) - Math.log(stateCount - 1);
//		double logQDelete = Math.log(1 - pAdd) - Math.log(treeLengthWithPairs) - Math.log(totalLocalPairsAfter)
//				+ Math.log(branchLength);

		double logQAdd = Math.log(pAdd) - Math.log(totalTreeLength) - Math.log(nHigh) + Math.log(branchLength)
        + Math.log(2.0) - Math.log(gapLength) - Math.log(stateCount - 1);
		double logQDelete = Math.log(1 - pAdd) - Math.log(MutationMoveController.totalPairWeight(eligiblePairsAfter, tree)) + Math.log(branchLength);

        return logQDelete - logQAdd;
	}
	
	// remove pair of mutations from random branch and return log-Hastings ratio (prob move / prob reverse move)
	// this operator doesn't move between classes, so we can only choose from branches that have 4+ mutations already (minimum move is 4-->2)
	private double proposeRemoveMutation(double totalTreeLength, double pAdd, List<int[]> mutationPairs) {
		MutationStore mutationStore = mutationStoreInput.get();
		TreeInterface tree = treeInput.get();
		int stateCount = 4;
		
		int[] mutationCounts = mutationStore.getMutationCountsPerSiteReadOnly();
		List<int[]> eligiblePairs = MutationMoveController.filterPairsBySiteCountRange(mutationPairs, mutationStore, mutationCounts, 4, Integer.MAX_VALUE);
		
		if (eligiblePairs.isEmpty()) {
			return Double.NEGATIVE_INFINITY	;
		}
		
		int nHigh = MutationMoveController.sitesInCountRange(mutationCounts, 2, Integer.MAX_VALUE).size();
		
		int[] pair = MutationMoveController.pickPairWeightedByBranchLength(eligiblePairs, tree); // choose from only eligible mutations

		int nodeId = pair[0];
		int firstIndex = pair[1], secondIndex = pair[2];
		double branchLength = tree.getNode(nodeId).getLength();
		int site = mutationStore.getSiteIndex(nodeId, firstIndex);
		
		mutationStore.markTouchedSite(site);

		double timeFirst = mutationStore.getMutationTimes(nodeId, firstIndex);
		double timeSecond = mutationStore.getMutationTimes(nodeId, secondIndex);
		double gapTime = (timeFirst + timeSecond) / 2.0;
		double[] gapAfterRemoval = MutationMoveController.findGapBoundsExcluding(
				mutationStore, nodeId, site, gapTime, firstIndex, secondIndex);
		double gapLengthAfterRemoval = gapAfterRemoval[1] - gapAfterRemoval[0];
		
		// retag chosen candidate before removing if it's an alternate (not already tagged)
		if (!mutationStore.isAddedPair(nodeId, firstIndex, secondIndex)) {
			// alternate pairing
			// release whichever of indexA or indexB currently holds a different tag
		    if (mutationStore.getPairPartner(nodeId, firstIndex) != -1) mutationStore.releasePairTag(nodeId, firstIndex);
		    if (mutationStore.getPairPartner(nodeId, secondIndex) != -1) mutationStore.releasePairTag(nodeId, secondIndex);
		    mutationStore.tagAsPair(nodeId, firstIndex, secondIndex);
		}
		
		mutationStore.removeMutationPair(nodeId, firstIndex, secondIndex);
		
		// log Hastings ratio: log(q(reverse proposal)) - log(q(forward proposal))
		// reverse proposal is adding a pair back; forward proposal is deleting the pair
		
	// log (QAdd) accounts for:
		// prob choosing to add instead of delete
		// choose branch weighted by total tree length = branch len / tree len
		// choose that site (1 / nHigh)
		// choose that particular time increment within gap length found - prob choosing two times uniformly and ordering them is 1 / (gap len) ^2
		// choose the toState (1 / (nStates - 1))
		// gap length must be multiplied by branch length to get absolute mutation time because gap length ~ [0,1] (relative time)
	
	// log (Qdelete) accounts for:
		// prob choosing to delete instead of add
		// choose a branch to delete (weighted by total tree length) = branch len / tree len
		// choose that pair (1 / n eligible pairs)

		double treeLengthWithPairs = MutationMoveController.totalTreeLengthForPairs(eligiblePairs, tree);

//		double logQDelete = Math.log(1 - pAdd) - Math.log(treeLengthWithPairs) - Math.log(eligiblePairs.size())
//				+ Math.log(branchLength);
//		double logQAdd = Math.log(pAdd) - Math.log(totalTreeLength) - Math.log(nHigh)
//				+ Math.log(2.0) - Math.log(gapLengthAfterRemoval * branchLength) - Math.log(gapLengthAfterRemoval * branchLength) - Math.log(stateCount - 1);
	
//		double logQDelete = Math.log(1 - pAdd) - Math.log(treeLengthWithPairs) - Math.log(eligiblePairs.size())
//				+ Math.log(branchLength);
//		double logQAdd = Math.log(pAdd) - Math.log(totalTreeLength) - Math.log(nHigh)
//				+ Math.log(2.0) - Math.log(gapLengthAfterRemoval) - Math.log(gapLengthAfterRemoval) - Math.log(stateCount - 1);

		double logQDelete = Math.log(1 - pAdd) - Math.log(MutationMoveController.totalPairWeight(eligiblePairs, tree))
				+ Math.log(branchLength);
		double logQAdd = Math.log(pAdd) - Math.log(totalTreeLength) - Math.log(nHigh)
				+ Math.log(2.0) - Math.log(gapLengthAfterRemoval) - Math.log(stateCount - 1) + Math.log(branchLength);

		
		
		return logQAdd - logQDelete;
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
}
