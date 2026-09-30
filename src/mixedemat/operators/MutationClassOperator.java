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
import mixedemat.mutations.MutationStore;
import mixedemat.likelihood.EmatLikelihood;

// proposes moves that cross mutation-count classes
// class 0 = constant (0 mutations)
// class 1 = tip singleton (1 mutation)
// class 2 = other (2+ mutations)
// MutationBranchOperator handles the within-class add / delete pairs
// mutation classes are organized according to site


@Description("Proposes moves that cross mutation-count classes (0/1 <-> 2+) for a site.")
public class MutationClassOperator extends Operator {

	public final Input<Tree> treeInput = new Input<>(
			"tree", "tree containing mutations for the operator", Validate.REQUIRED);
	
	public final Input<MutationStore> mutationStoreInput = new Input<>(
			"mutationStore", "store contianing the mutation events", Validate.REQUIRED);
	
	public final Input<EmatLikelihood> likelihoodInput = new Input<>("likelihood", "emat likelihood for unknown branch tracking", Validate.REQUIRED);

	private boolean lastMoveWasUp;
	private boolean debug = false;
	private int upAttempts = 0, upAccepts = 0, downAttempts = 0, downAccepts = 0;

	@Override
	public void initAndValidate() {

	}

	@Override
	public double proposal() {
		double pUp = 0.5; // TODO: hard coding for now
		
		mutationStoreInput.get().clearTouchedSites();
		
		// pUp is prob of moving up a class
		boolean up = Randomizer.nextDouble() < pUp;

		if (debug) {
			lastMoveWasUp = up;
			if (up) upAttempts++; else downAttempts++;

			if ((upAttempts + downAttempts) % 100 == 0) {
				System.err.println("classUp=" + upAccepts + "/" + upAttempts
						+ " classDown=" + downAccepts + "/" + downAttempts);
			}
		}

		return up ? proposeClassUp(pUp) : proposeClassDown(pUp);
	}

	@Override
	public void accept() {
		super.accept();
		if (debug) {
			if (lastMoveWasUp) upAccepts++; else downAccepts++;
		}
	}
	
	// move a site from class 0 or 1 into 2+ by adding a forward / backward (round trip) pair
	private double proposeClassUp(double pUp) {
		int stateCount = 4; // TODO: hard coding for now
		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();

		int[] pairCounts = mutationStore.getPairCountsPerSite();
//		List<Integer> lowSites = MutationMoveController.sitesInCountRange(pairCounts, 0, 0);
		int[] mutationCounts = mutationStore.getMutationCountsPerSiteReadOnly();
		List<Integer> lowSites = MutationMoveController.sitesInCountRange(mutationCounts, 0, 1);
		
		if (lowSites.isEmpty()) {
			return Double.NEGATIVE_INFINITY;
		}
		
		int nLow = lowSites.size();
		int site = lowSites.get(Randomizer.nextInt(nLow));
		
		mutationStore.markTouchedSite(site);
		
		double totalTreeLength = MutationMoveController.totalTreeLength(tree);
		Node selectedNode = MutationMoveController.sampleBranchByLength(tree, totalTreeLength);
		int nodeId = selectedNode.getNr();
		double branchLength = selectedNode.getLength();
		
		double anchorTime = Randomizer.nextDouble();
		double[] gap = MutationMoveController.findGapBounds(mutationStore, nodeId, site, anchorTime);
		double gapStart = gap[0];
		double gapEnd = gap[1];
		double gapLength = gapEnd - gapStart;
		
		assert (gapLength != 0.0);
		
		double a = gapStart + Randomizer.nextDouble() * gapLength;
		double b = gapStart + Randomizer.nextDouble() * gapLength;
		double t1 = Math.min(a, b);
		double t2 = Math.max(a, b);
		
		byte baseState = mutationStore.getStateAtTime(nodeId, site, gapStart);
		int draw = Randomizer.nextInt(stateCount - 1);
		byte intermediateState = (byte) (draw < baseState ? draw : draw + 1);
		
		// check if proposal is on an unknown branch
		if (likelihoodInput.get().isUnknownBranch(nodeId, site)) {
			return Double.NEGATIVE_INFINITY;
		}
		
		mutationStore.addMutationPair(nodeId, site, baseState, intermediateState, t1, t2);
		
		// site's total changes now
		// siteCounts[site] + 2 or + 3
		// site moves into the 2+ class
		// reverse move (down) must choose this particular pair from the pool of pairs - account for in the hastings ratio
		List<int[]> addedPairsAfter = mutationStore.getAddedMutationPairs();
		addedPairsAfter.addAll(MutationMoveController.findAlternateRemovablePairs(mutationStore, tree));
//		int[] pairCountsAfter = mutationStore.getPairCountsPerSite();

//		List<int[]> boundaryPairsAfter = MutationMoveController.filterPairsBySiteCountRange(addedPairsAfter, mutationStore, pairCountsAfter, 1, 1);
		
		int[] mutationCountsAfter = mutationStore.getMutationCountsPerSiteReadOnly();
//		List<int[]> addedPairsAfter = mutationStore.getAddedMutationPairs();
//		addedPairsAfter.addAll(MutationMoveController.findAlternateRemovablePairs(mutationStore, tree));
		List<int[]> boundaryPairsAfter = MutationMoveController.filterPairsBySiteCountRange(addedPairsAfter, mutationStore, mutationCountsAfter, 2, 3);

		double treeLengthWithBoundaryAfter = MutationMoveController.totalTreeLengthForPairs(boundaryPairsAfter, tree);

		int nLocalBoundaryAfter = 0;
		for (int[] p : boundaryPairsAfter) {
			if (p[0] == nodeId && mutationStore.getSiteIndex(p[0],  p[1]) == site) nLocalBoundaryAfter++;
		}
		// nLocalBoundaryAfter will usually be 1 since a low class site (0 or 1) can't have a pair already
		// unless the new mutation creates a chain of pairs

//		double logQUp = Math.log(pUp) - Math.log(totalTreeLength) - Math.log(nLow)
//				+ Math.log(2.0) - Math.log(gapLength * branchLength) - Math.log(gapLength * branchLength) - Math.log(stateCount - 1);
//		double logQDown = Math.log(1 - pUp) - Math.log(treeLengthWithBoundaryAfter) - Math.log(nLocalBoundaryAfter)
//				+ Math.log(branchLength);
		
//		double logQUp = Math.log(pUp) - Math.log(totalTreeLength) - Math.log(nLow)
//				+ Math.log(2.0) - Math.log(gapLength) - Math.log(gapLength) - Math.log(stateCount - 1);
//		double logQDown = Math.log(1 - pUp) - Math.log(treeLengthWithBoundaryAfter) - Math.log(nLocalBoundaryAfter)
//				+ Math.log(branchLength);
		
		double logQUp = Math.log(pUp) - Math.log(totalTreeLength) - Math.log(nLow)
				+ Math.log(branchLength) - Math.log(gapLength) - Math.log(stateCount - 1) + Math.log(2.0);
		double logQDown = Math.log(1 - pUp) - Math.log(MutationMoveController.totalPairWeight(boundaryPairsAfter, tree)) + Math.log(branchLength);


		return logQDown - logQUp;
	}
	
	private double proposeClassDown(double pUp) {
		int stateCount = 4;
		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();
		
		int[] pairCounts = mutationStore.getPairCountsPerSite();
		
		int[] mutationCounts = mutationStore.getMutationCountsPerSiteReadOnly();
		
		List<int[]> addedPairs = mutationStore.getAddedMutationPairs();
		addedPairs.addAll(MutationMoveController.findAlternateRemovablePairs(mutationStore, tree));
//		List<int[]> boundaryPairs = MutationMoveController.filterPairsBySiteCountRange(addedPairs, mutationStore, pairCounts, 1, 1);
		List<int[]> boundaryPairs = MutationMoveController.filterPairsBySiteCountRange(addedPairs, mutationStore, mutationCounts, 2, 3);
		
		if (boundaryPairs.isEmpty()) {
			return Double.NEGATIVE_INFINITY; // no pairs to remove so must stay in class 0 or 1
		}
		
		int[] pair = MutationMoveController.pickPairWeightedByBranchLength(boundaryPairs, tree);
		int nodeId = pair[0];
		int firstIndex = pair[1], secondIndex = pair[2];
		double branchLength = tree.getNode(nodeId).getLength();
		int site = mutationStore.getSiteIndex(nodeId, firstIndex);
		
		mutationStore.markTouchedSite(site);

		int localBoundaryBeforeCount = 0;
		for (int[] p : boundaryPairs) {
			if (p[0] == nodeId && mutationStore.getSiteIndex(p[0], p[1]) == site) localBoundaryBeforeCount++;
		}

		double treeLengthWithBoundaryBefore = MutationMoveController.totalTreeLengthForPairs(boundaryPairs, tree);

		double timeFirst = mutationStore.getMutationTimes(nodeId, firstIndex);
		double timeSecond = mutationStore.getMutationTimes(nodeId, secondIndex);
		
		double gapAnchor = (timeFirst + timeSecond) / 2.0;
		double[] gapAfterRemoval = MutationMoveController.findGapBoundsExcluding(mutationStore,
				nodeId, site, gapAnchor, firstIndex, secondIndex);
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
		
		// site's pair count goes back down to 0 (low site)
		int[] mutationCountsAfter = mutationStore.getMutationCountsPerSiteReadOnly();
		int nLowAfter = 0;
		for (int c : mutationCountsAfter) {
			if (c == 0 || c == 1) nLowAfter++;
		}
		
		double totalTreeLength = MutationMoveController.totalTreeLength(tree);

//		double logQDown = Math.log(1 - pUp) - Math.log(treeLengthWithBoundaryBefore) - Math.log(localBoundaryBeforeCount)
//				+ Math.log(branchLength);
//		double logQUp = Math.log(pUp) - Math.log(totalTreeLength) - Math.log(nLowAfter)
//				+ Math.log(2.0) - Math.log(gapLengthAfterRemoval * branchLength) - Math.log(gapLengthAfterRemoval * branchLength) - Math.log(stateCount - 1);

//		double logQDown = Math.log(1 - pUp) - Math.log(treeLengthWithBoundaryBefore) - Math.log(localBoundaryBeforeCount)
//				+ Math.log(branchLength);
//		double logQUp = Math.log(pUp) - Math.log(totalTreeLength) - Math.log(nLowAfter)
//				+ Math.log(2.0) - Math.log(gapLengthAfterRemoval) - Math.log(gapLengthAfterRemoval) - Math.log(stateCount - 1);

		double logQDown = Math.log(1 - pUp) - Math.log(MutationMoveController.totalPairWeight(boundaryPairs, tree)) + Math.log(branchLength);
		double logQUp   = Math.log(pUp) - Math.log(totalTreeLength) - Math.log(nLowAfter) + Math.log(branchLength)
		                + Math.log(2.0) - Math.log(gapLengthAfterRemoval) - Math.log(stateCount - 1);
		
		return logQUp - logQDown;
	}
	
	@Override
	public List<StateNode> listStateNodes() {
		// populate state nodes
		// for MCMC
		List<StateNode> stateNodes = new ArrayList<>();
		if (mutationStoreInput.get() != null) {
			stateNodes.add(mutationStoreInput.get());
		}
		return stateNodes;
	}
}
