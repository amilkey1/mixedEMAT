package mixedemat.operators;

import java.util.ArrayList;
import java.util.List;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.core.Input.Validate;
import beast.base.inference.Operator;
import beast.base.inference.StateNode;
import beast.base.util.Randomizer;
import beast.base.evolution.tree.Tree;                                                                                                                                                   import beast.base.evolution.tree.TreeInterface;
import mixedemat.mutations.MutationStore;

// this class splits a singleton mutation (ex. A-->C becomes A-->T T-->C)
// also performs the reverse move

@Description("splits a singleton mutation into two mutations through an intermediate state and reverse merge")
public class MutationDetourOperator extends Operator {

	public final Input<Tree> treeInput = new Input<>(
			"tree", "tree containing mutations for the operator", Validate.REQUIRED);
	
	public final Input<MutationStore> mutationStoreInput = new Input<>(
			"mutationStore", "store containing the mutation events", Validate.REQUIRED);
	
	private boolean lastMoveWasSplit = true;
	private boolean debug = false;
	private int splitAttempts = 0, splitAccepts = 0, mergeAttempts = 0, mergeAccepts = 0;
	private int genuineSplitCount = 0, resampleShortcutCount = 0;
	private long totalCandidatesSeen = 0, totalPairedCandidatesSeen = 0;
	private int candidatePoolSamples = 0;

	public void setDebug(boolean debug) {
		this.debug = debug;
	}

	@Override
	public void initAndValidate() {
		// TODO Auto-generated method stub

	}

	@Override
	public double proposal() {
		double pSplit = 0.5; // TODO: hard coding for now
		boolean split = Randomizer.nextDouble() < pSplit;

		mutationStoreInput.get().clearTouchedSites();
		
		if (debug) {
			lastMoveWasSplit = split;
			if (split) splitAttempts++; else mergeAttempts++;

			if ((splitAttempts + mergeAttempts) % 100 == 0) {
				System.err.println("split=" + splitAccepts + "/" + splitAttempts
						+ " merge=" + mergeAccepts + "/" + mergeAttempts);
			}
		}

		return split ? proposeSplit(pSplit) : proposeMerge(pSplit);
	}

	@Override
	public void accept() {
		super.accept();
		if (debug) {
			if (lastMoveWasSplit) splitAccepts++; else mergeAccepts++;
		}
	}
	
	// split class 1 singleton mutation ex. A --> T becomes A --> I, I --> T
	// must be on the same branch
	// resample new intermediate state to keep tip history consistent with mutation history
	private double proposeSplit(double pSplit) {
		int stateCount = 4; // TODO: hard coding for now
		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();

		List <int[]> splitCandidates = MutationMoveController.findDetourSplitCandidates(mutationStore, tree);

		if (splitCandidates.isEmpty()) {
			return Double.NEGATIVE_INFINITY; // no eligible mutations, can't split anything
		}

		if (debug) {
			int pairedCount = 0;
			for (int[] c : splitCandidates) {
				if (mutationStore.getPairPartner(c[0], c[1]) != -1) {
					pairedCount++;
				}
			}
			totalCandidatesSeen += splitCandidates.size();
			totalPairedCandidatesSeen += pairedCount;
			candidatePoolSamples++;
			if (candidatePoolSamples % 100 == 0) {
				System.err.println("candidatePool paired=" + totalPairedCandidatesSeen
						+ "/" + totalCandidatesSeen
						+ " (this call: " + pairedCount + "/" + splitCandidates.size() + ")");
			}
		}

		int nSplitCandidates = splitCandidates.size();
		int[] chosen =  splitCandidates.get(Randomizer.nextInt(nSplitCandidates));
		int nodeId = chosen[0];
		int index = chosen[1];

		int partnerIndex = mutationStore.getPairPartner(nodeId, index);
//		if (partnerIndex != -1) {
//			if (debug) {
//				resampleShortcutCount++;
//				if ((genuineSplitCount + resampleShortcutCount) % 100 == 0) {
//					System.err.println("genuineSplit=" + genuineSplitCount
//							+ " resampleShortcut=" + resampleShortcutCount);
//				}
//			}
//			return resamplePairIntermediateState(nodeId, index, partnerIndex);
//		}
		if (debug) {
			genuineSplitCount++;
			if ((genuineSplitCount + resampleShortcutCount) % 100 == 0) {
				System.err.println("genuineSplit=" + genuineSplitCount
						+ " resampleShortcut=" + resampleShortcutCount);
			}
		}

		int site = mutationStore.getSiteIndex(nodeId, index);
		
		mutationStore.markTouchedSite(site);
		
		byte fromState = mutationStore.getFromState(nodeId, index);
		byte toState = mutationStore.getToState(nodeId, index);
		
		double anchorTime = mutationStore.getMutationTimes(nodeId, index);
		
		// pick an intermediate state different from both endpoints
		int draw = Randomizer.nextInt(stateCount - 2);
		byte intermediateState = -1;
		int seen = 0;
		
		for (byte s = 0; s < stateCount; s++) {
			if (s == fromState || s == toState) {
				continue;
			}
			if (seen == draw) {
				intermediateState = s;
				break;
			}
			seen++;
		}
		
		// gap bounded by other mutations at this site on this branch
		double[] gap = MutationMoveController.findGapBoundsExcluding(mutationStore, nodeId, site,
				anchorTime, index, -1);
		double gapStart = gap[0];
		double gapLength = gap[1] - gapStart;
		
		double a = gapStart + Randomizer.nextDouble() * gapLength;
		double b = gapStart + Randomizer.nextDouble() * gapLength;
		
		double t1 = Math.min(a, b);
		double t2 = Math.max(a,  b);
		
		// release root flip and cross pair tags
		// pairPartner links don't need this since removeMutation clears those automatically
		mutationStore.releaseRootFlipCompensation(nodeId, index);
		mutationStore.releaseCrossPair(nodeId, index);
		mutationStore.removeMutation(nodeId, index);
		
		mutationStore.addMutationToNode(nodeId, site, fromState, intermediateState, t1);
		int newIndex1 = mutationStore.getMutationCount(nodeId) - 1;
		
		mutationStore.addMutationToNode(nodeId, site, intermediateState, toState, t2);
		int newIndex2 = mutationStore.getMutationCount(nodeId) - 1;
		
		MutationMoveController.tagIfFormsRoundTrip(mutationStore, nodeId, site, fromState, intermediateState, t1, newIndex1);
		
		MutationMoveController.tagIfFormsRoundTrip(mutationStore, nodeId, site, intermediateState, toState, t2, newIndex2);
		
		int chainsAfter = MutationMoveController.findDetourChainCandidates(mutationStore, tree).size();
		
		double branchLength = tree.getNode(nodeId).getLength();
		
		// Q(split) = 
		// prob choosing to split (pSplit)
		// prob choosing that mutation to split (1 / n split candidates)
		// prob choosing new state that's different from start and end state (1 / 2)
		// prob choosing two new times and ordering them (1 / gap len ^2)
		// gap len must be multiplied by branch len because gap len is relative ~ [0,1]
		
		// Q(merge) =
		// prob choosing to merge (1 - pSplit)
		// prob choosing 1 new time (1 / gap len)
		// prob choosing the pair to merge (1 / chains after)
		// gap len must be multiplied by branch len because gap len is relative ~ [0,1]
		
//		double logQsplit = Math.log(pSplit) - Math.log(nSplitCandidates) - Math.log(stateCount - 2)
//				+ Math.log(2.0) - Math.log(gapLength * branchLength) - Math.log(gapLength * branchLength);
//		
//		double logQMerge = Math.log(1 - pSplit) - Math.log(chainsAfter) - Math.log(gapLength * branchLength);
		
		double logQsplit = Math.log(pSplit) - Math.log(nSplitCandidates) - Math.log(stateCount - 2)
				+ Math.log(2.0) - Math.log(gapLength) - Math.log(gapLength); // log 2.0 because it's prob(a at x, b at y) + prob(a at y, b at x)
		
		double logQMerge = Math.log(1 - pSplit) - Math.log(chainsAfter) - Math.log(gapLength);
	
//		
		double logHastingsRatio = logQMerge - logQsplit;
		return logHastingsRatio;
	}

	// resample round trip pair's intermediate state
	// ex. A --> C --> A becomes A --> T -> A
	// keeping same times
	// only changes the state
	// proposal is symmetrical in both directions, so hastings ratio = 1
	private double resamplePairIntermediateState(int nodeId, int index, int partnerIndex) {
		int stateCount = 4;
		MutationStore mutationStore = mutationStoreInput.get();

		int site = mutationStore.getSiteIndex(nodeId, index);
		double timeA = mutationStore.getMutationTimes(nodeId, index);
		double timeB = mutationStore.getMutationTimes(nodeId, partnerIndex);

		int earlyIndex = timeA < timeB ? index : partnerIndex;
		int lateIndex = timeA < timeB ? partnerIndex : index;
		double earlyTime = Math.min(timeA, timeB);
		double lateTime = Math.max(timeA, timeB);

		byte baseState = mutationStore.getFromState(nodeId, earlyIndex); // == getToState(lateIndex)
		byte oldMidState = mutationStore.getToState(nodeId, earlyIndex); // == getFromState(lateIndex)

		// TODO: if keeping this add tag if forms round trip pair
		
		// pick a new intermediate state different from both baseState and oldMidState, so this
		// proposal always represents a genuine change
		int draw = Randomizer.nextInt(stateCount - 2);
		byte newMidState = -1;
		int seen = 0;
		for (byte s = 0; s < stateCount; s++) {
			if (s == baseState || s == oldMidState) {
				continue;
			}
			if (seen == draw) {
				newMidState = s;
				break;
			}
			seen++;
		}

		int hi = Math.max(earlyIndex, lateIndex);
		int lo = Math.min(earlyIndex, lateIndex);
		mutationStore.removeMutation(nodeId, hi);
		mutationStore.removeMutation(nodeId, lo);

		mutationStore.addMutationPair(nodeId, site, baseState, newMidState, earlyTime, lateTime);

		return 0.0;
	}

	// merge an unpaired chain (ex. A --> I, I --> T becomes A --> T) back into a single mutation
	private double proposeMerge(double pSplit) {
		int stateCount = 4;
		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();
		
		List<int[]> chains = MutationMoveController.findDetourChainCandidates(mutationStore, tree);
		
		if (chains.isEmpty()) {
			return Double.NEGATIVE_INFINITY; // can't merge anything if no chains to merge
		}
		
		int[] chosen = chains.get(Randomizer.nextInt(chains.size()));
		int nodeId = chosen[0];
		int firstIndex = chosen[1];
		int secondIndex = chosen[2];
		
		int site = mutationStore.getSiteIndex(nodeId, firstIndex);
		
		mutationStore.markTouchedSite(site);
		
		byte fromState = mutationStore.getFromState(nodeId, firstIndex);
		byte toState = mutationStore.getToState(nodeId, secondIndex);
		
		double timeFirst = mutationStore.getMutationTimes(nodeId, firstIndex);
		double timeSecond = mutationStore.getMutationTimes(nodeId, secondIndex);
		double gapAnchor = (timeFirst + timeSecond) / 2.0;
		
		double[] gapAfterRemoval = MutationMoveController.findGapBoundsExcluding(
				mutationStore, nodeId, site, gapAnchor, firstIndex, secondIndex);
		double gapLength = gapAfterRemoval[1] - gapAfterRemoval[0];

		double newTime = gapAfterRemoval[0] + Randomizer.nextDouble() * gapLength;

		// release root flip and cross pair ids
		// pair partners get removed in removeMutation
		mutationStore.releaseRootFlipCompensation(nodeId, firstIndex);
		mutationStore.releaseRootFlipCompensation(nodeId, secondIndex);
		
		mutationStore.releaseCrossPair(nodeId, firstIndex);
		mutationStore.releaseCrossPair(nodeId, secondIndex);

		// remove higher time mutation first so the lower time isn't shifted
		int hi = Math.max(firstIndex, secondIndex);
		int lo = Math.min(firstIndex, secondIndex);
		mutationStore.removeMutation(nodeId, hi);
		mutationStore.removeMutation(nodeId, lo);
		
		mutationStore.addMutationToNode(nodeId, site, fromState, toState, newTime);

		int newIndex = mutationStore.getMutationCount(nodeId) - 1;
		MutationMoveController.tagIfFormsRoundTrip(mutationStore, nodeId, site, fromState, toState, newTime, newIndex);

		
		int nSplitCandidatesAfter = MutationMoveController.findDetourSplitCandidates(mutationStore, tree).size();
		double branchLength = tree.getNode(nodeId).getLength();
		
		// Q(split) = 
		// prob choosing to split (pSplit)
		// prob choosing that mutation to split (1 / n split candidates)
		// prob choosing new state that's different from start and end state (1 / 2)
		// prob choosing two new times and ordering them (1 / gap len ^2)
		// gap len must be multiplied by branch len because gap len is relative ~ [0,1]
		
		// Q(merge) =
		// prob choosing to merge (1 - pSplit)
		// prob choosing 1 new time (1 / gap len)
		// prob choosing the pair to merge (1 / n chains)
		// gap len must be multiplied by branch len because gap len is relative ~ [0,1]

//		double logQMerge = Math.log(1 - pSplit) - Math.log(chains.size()) - Math.log(gapLength);
//		
//		double logQSplit = Math.log(pSplit) - Math.log(nSplitCandidatesAfter) - Math.log(stateCount - 2)
//				+ Math.log(2.0) - Math.log(gapLength * branchLength) - Math.log(gapLength * branchLength);
		
		double logQMerge = Math.log(1 - pSplit) - Math.log(chains.size()) - Math.log(gapLength);
		
		double logQSplit = Math.log(pSplit) - Math.log(nSplitCandidatesAfter) - Math.log(stateCount - 2)
				+ Math.log(2.0) - Math.log(gapLength) - Math.log(gapLength);


		return logQSplit - logQMerge;
	}
		
	@Override
	public List<StateNode> listStateNodes() {
		List<StateNode> stateNodes = new ArrayList<>();
		if (mutationStoreInput.get() != null) {
			stateNodes.add(mutationStoreInput.get());
		}
		return stateNodes;
	}	

}
