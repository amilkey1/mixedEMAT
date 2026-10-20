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
import mixedemat.mutations.MutationStore;
import mixedemat.likelihood.EmatLikelihood;

// this class checks if a root child has a mutation
// if so, it changes the root state and moves the flipped child mutation to the other child

@Description("moves root child mutation to other child")
public class RootUniformOperator extends Operator {

	public final Input<Tree> treeInput = new Input<>(
			"tree", "tree containing mutations for the operator", Validate.REQUIRED);

	public final Input<MutationStore> mutationStoreInput = new Input<>(
			"mutationStore", "store containing the mutation events", Validate.REQUIRED);
	
	public final Input<EmatLikelihood> likelihoodInput = new Input<>("likelihood", "emat likelihood for unknown branch tracking", Validate.REQUIRED);

	private boolean lastMoveWasLeftFlip;
	private boolean debug = false;
	private int leftFlipAttempts = 0, leftFlipAccepts = 0, rightFlipAttempts = 0, rightFlipAccepts = 0;

	// lets diagnostic tests turn on accept-tally logging without needing an XML Input
	// for what is otherwise a pure debugging aid
	public void setDebug(boolean debug) {
		this.debug = debug;
	}

	@Override
	public void initAndValidate() {
		// TODO Auto-generated method stub

	}

	@Override
	public double proposal() {
		if (mutationStoreInput.get().dataInput.get().getSiteCount() == 0) {
			return Double.NEGATIVE_INFINITY;
		}
		
		MutationStore mutationStore = mutationStoreInput.get();
		Tree tree = treeInput.get();
		
		// for caching
		mutationStore.clearTouchedSites(); 
		
		double logHastingsRatio = 0.0;
		List<Integer> eligibleBranches = new ArrayList<>();
		List<Integer> eligibleSites = new ArrayList<>();
				
		int leftId = -1;
		int rightId = -1;
		
		// check if either child of root has a mutation and is eligible for this move, across sites
		leftId = tree.getRoot().getLeft().getNr();
		rightId = tree.getRoot().getRight().getNr();
		
		// only loop over sites that are eligible
		// keep them in increasing order to keep consistent with seed
		java.util.TreeSet<Integer> candidateSites = new java.util.TreeSet<>();
		
		int mutationCountLeft = mutationStore.getMutationCount(leftId);
		int mutationCountRight = mutationStore.getMutationCount(rightId);
		
		for (int i = 0; i < mutationCountLeft; i++) {
			candidateSites.add(mutationStore.getSiteIndex(leftId, i));
		}
		
		for (int i = 0; i < mutationCountRight; i++) {
			candidateSites.add(mutationStore.getSiteIndex(rightId, i));
		}
		
		for (int site : candidateSites) {
						
			boolean leftEligible = MutationMoveController.isEligibleForUniformRoot(mutationStore, leftId, rightId,  site);
			boolean rightEligible = MutationMoveController.isEligibleForUniformRoot(mutationStore, rightId, leftId, site);
			
			if (!leftEligible && !rightEligible) {
				continue; // site is not eligible
			}
			if (leftEligible) {
				eligibleBranches.add(leftId);
				eligibleSites.add(site);
				
			}
			if (rightEligible) {
				eligibleBranches.add(rightId);
				eligibleSites.add(site);
			}
		}
		
		if (eligibleBranches.size() == 0) {
			return Double.NEGATIVE_INFINITY; // move is invalid
		}
		
		// choose a random candidate
		int rand = Randomizer.nextInt(eligibleBranches.size()); // randomizer goes up to but not including the boundary
		int candidateId = eligibleBranches.get(rand);
		int otherId = (candidateId == leftId) ? rightId : leftId;

		int site = eligibleSites.get(rand);
		mutationStore.markTouchedSite(site);

		if (debug) {
			lastMoveWasLeftFlip = (candidateId == leftId);
			if (lastMoveWasLeftFlip) leftFlipAttempts++; else rightFlipAttempts++;

			if ((leftFlipAttempts + rightFlipAttempts) % 100 == 0) {
				System.err.println("leftFlip=" + leftFlipAccepts + "/" + leftFlipAttempts
						+ " rightFlip=" + rightFlipAccepts + "/" + rightFlipAttempts);
			}
		}
		
		// before making the move, record how many mutations are eligible on each site
		boolean chosenSiteLeftEligibleBefore = MutationMoveController.isEligibleForUniformRoot(mutationStore, leftId, rightId, site);
		boolean chosenSiteRightEligibleBefore = MutationMoveController.isEligibleForUniformRoot(mutationStore, rightId, leftId, site);
		int siteEligibleCountBefore = (chosenSiteLeftEligibleBefore ? 1 : 0) + (chosenSiteRightEligibleBefore ? 1 : 0);

		// find the earliest mutation on the branch
		int mutationIndex = MutationMoveController.earliestMutationIndex(mutationStore, candidateId, site);
		
		// get mutation start and end state
		byte startState = mutationStore.getRootState(site); // use actual root not the potentially stale fromState
		byte endState = mutationStore.getToState(candidateId, mutationIndex);
		
		// change root state to that start state
		mutationStore.setRootState(site, endState);
		
		// delete mutation
		mutationStore.removeMutation(candidateId, mutationIndex);
		
		// add reverse mutation to the other child (endState and startState are now reversed)
		// gap may be bounded by other mutations at this site on this branch
		double gapEnd = MutationMoveController.gapBeforeEarliestMutation(mutationStore, otherId, site, -1);
		double t1 = Randomizer.nextDouble() * gapEnd;
		
		double gapEndBackward = MutationMoveController.gapBeforeEarliestMutation(mutationStore, candidateId, site, -1);
		
		// check if proposal is on an unknown branch
		if (likelihoodInput.get().isUnknownBranch(otherId, site)) {
			return Double.NEGATIVE_INFINITY;
		}
		
		mutationStore.addMutationToNode(otherId, site, endState, startState, t1);
		
		int newIndex = mutationStore.getMutationCount(otherId) - 1; // subtract 1 because array starts at 0
		
		// qforward =
		// 1 / num eligible mutations forward - should be max of 2
		// 1 / gap length of target branch
		
		// qbackward =
		// 1 / num eligible mutations backward - should be max of 2
		// 1 / gap length of target branch
		
		// check how many sites are eligible on each child now
		boolean chosenSiteLeftEligibleAfter = MutationMoveController.isEligibleForUniformRoot(mutationStore, leftId, rightId, site);
		boolean chosenSiteRightEligibleAfter = MutationMoveController.isEligibleForUniformRoot(mutationStore, rightId, leftId, site);
		int siteEligibleCountAfter = (chosenSiteLeftEligibleAfter ? 1 : 0) + (chosenSiteRightEligibleAfter ? 1 : 0);
		int nEligibleAfter = eligibleBranches.size() - siteEligibleCountBefore + siteEligibleCountAfter;
		
		double logQForward = -Math.log(eligibleBranches.size()) - Math.log(gapEnd);
		double logQBackward = -Math.log(nEligibleAfter) - Math.log(gapEndBackward);
		
		logHastingsRatio = logQBackward - logQForward;
		
		return logHastingsRatio;
	}

// count-change tally (debugging) disabled; uncomment this method and the CountDeltaTally calls to re-enable
//	@Override
//	public void reject(final int reason) {
//		CountDeltaTally.record("RootUniform", false, mutationStoreInput.get());
//		super.reject(reason);
//	}

	@Override
	public void accept() {
		super.accept();
//		CountDeltaTally.record("RootUniform", true, mutationStoreInput.get());
		if (debug) {
			if (lastMoveWasLeftFlip) {
				leftFlipAccepts++;
			}
			else {
				rightFlipAccepts++;
			}
		}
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
