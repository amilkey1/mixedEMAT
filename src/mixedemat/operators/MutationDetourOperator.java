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

// this class will split a singleton mutation (ex. A-->C becomes A-->T T-->C)
// also performs the reverse move

@Description("splits a singleton mutation into two mutations through an intermediate state and reverse merge")
public class MutationDetourOperator extends Operator {

	public final Input<Tree> treeInput = new Input<>(
			"tree", "tree containing mutations for the operator", Validate.REQUIRED);
	
	public final Input<MutationStore> mutationStoreInput = new Input<>(
			"mutationStore", "store containing the mutation events", Validate.REQUIRED);
	
	private boolean lastMoveWasSplit;
	private boolean debug = false;
	private int splitAttempts = 0, splitAccepts = 0, mergeAttempts = 0, mergeAccepts = 0;

	@Override
	public void initAndValidate() {
		// TODO Auto-generated method stub

	}

	@Override
	public double proposal() {
		double pSplit = 0.5; // TODO: hard coding for now
		boolean split = Randomizer.nextDouble() < pSplit;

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
	// TODO: does it have to be on the same branch?
	private double proposeSplit(double pSplit) {
		int stateCount = 4; // TODO: hard coding for now
		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();
		
		List <int[]> unpaired = MutationMoveController.findUnpairedMutations(mutationStore, tree);
		
		if (unpaired.isEmpty()) {
			return Double.NEGATIVE_INFINITY; // no unpaired mutations, can't split anything
		}
		
		int nUnpaired = unpaired.size();
		int[] chosen =  unpaired.get(Randomizer.nextInt(nUnpaired));
		int nodeId = chosen[0];
		int index = chosen[1];
		
		int site = mutationStore.getSiteIndex(nodeId, index);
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
		
		mutationStore.removeMutation(nodeId, index);
		mutationStore.addMutationToNode(nodeId, site, fromState, intermediateState, t1);
		mutationStore.addMutationToNode(nodeId, site, intermediateState, toState, t2);
		
		int chainsAfter = MutationMoveController.findDetourChainCandidates(mutationStore, tree).size();
		
		double branchLength = tree.getNode(nodeId).getLength();
		// q(split) = p(split) * 1 / n eligible mutations * 1 / nstates - 2 * 2 / gap length ^ 2
		double logQsplit = Math.log(pSplit) - Math.log(nUnpaired) - Math.log(stateCount - 2)
				+ Math.log(2.0) - Math.log(gapLength * branchLength) - Math.log(gapLength * branchLength);
		
		// q(merge) = 1 - p(split) * 1 / nchains after * 1 / gap length
		double logQMerge = Math.log(1 - pSplit) - Math.log(chainsAfter) - Math.log(gapLength * branchLength);
		
		double logHastingsRatio = logQMerge - logQsplit;
		return logHastingsRatio;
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
		
		byte fromState = mutationStore.getFromState(nodeId, firstIndex);
		byte toState = mutationStore.getToState(nodeId, secondIndex);
		
		double timeFirst = mutationStore.getMutationTimes(nodeId, firstIndex);
		double timeSecond = mutationStore.getMutationTimes(nodeId, secondIndex);
		double gapAnchor = (timeFirst + timeSecond) / 2.0;
		
		double[] gapAfterRemoval = MutationMoveController.findGapBoundsExcluding(
				mutationStore, nodeId, site, gapAnchor, firstIndex, secondIndex);
		double gapLength = gapAfterRemoval[1] - gapAfterRemoval[0];

		double newTime = gapAfterRemoval[0] + Randomizer.nextDouble() * gapLength;

		// remove higher time mutation first so the lower time isn't shifted
		int hi = Math.max(firstIndex, secondIndex);
		int lo = Math.min(firstIndex, secondIndex);
		mutationStore.removeMutation(nodeId, hi);
		mutationStore.removeMutation(nodeId, lo);
		
		mutationStore.addMutationToNode(nodeId, site, fromState, toState, newTime);

		int nUnpairedAfter = MutationMoveController.findUnpairedMutations(mutationStore, tree).size();
		double branchLength = tree.getNode(nodeId).getLength();

		// q(merge) = 1 - p(split) * 1 / nchains after * 1 / gap length
		double logQMerge = Math.log(1 - pSplit) - Math.log(chains.size()) - Math.log(gapLength);
		
		// q(split) = p(split) * 1 / n eligible mutations * 1 / nstates - 2 * 2 / gap length ^ 2
		double logQSplit = Math.log(pSplit) - Math.log(nUnpairedAfter) - Math.log(stateCount - 2)
				+ Math.log(2.0) - Math.log(gapLength * branchLength) - Math.log(gapLength * branchLength);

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
