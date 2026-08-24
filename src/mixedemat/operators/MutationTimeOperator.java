package mixedemat.operators;

import java.util.ArrayList;
import java.util.List;

import beast.base.core.Input;
import beast.base.core.Input.Validate;
import beast.base.inference.Operator;
import beast.base.inference.StateNode;
import beast.base.util.Randomizer;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.Tree;
import beast.base.evolution.tree.TreeInterface;
import beast.base.core.Description;
import mixedemat.mutations.*;

@Description("Proposes moving a mutation on its current branch.")
public class MutationTimeOperator extends Operator {
	
	// inputs for XML parsing
	public final Input<Tree> treeInput = new Input<> (
			"tree", "Tree containing mutations for operator", Validate.REQUIRED);
	
	public final Input<MutationStore> mutationStoreInput = new Input<> (
			"mutationStore", "store containing mutation events", Validate.REQUIRED);
	
	private boolean debug = false;
	private int attempts = 0, accepts = 0;

	@Override
	public void initAndValidate() {
	}

	@Override
	public double proposal() {
		if (debug) {
			attempts++;
			if (attempts % 100 == 0) {
				System.err.println("mutationTime=" + accepts + "/" + attempts);
			}
		}

		// function shifts mutation's time along its branch
		double logHastingsRatio = 0.0;
		
		// randomly choose a branch with a mutation
		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();
		
//		System.out.println("Before proposal, mutation time is " + mutationStore.getMutationTimes(0,0));
		
		int[] mutationCounts = mutationStore.getAllMutationCounts();
		List<Integer> mutatedBranches = new ArrayList<>();
				
		for (int m=0; m<mutationCounts.length; m++) {
			if (mutationCounts[m] > 0) {
				mutatedBranches.add(m);
			}
		}
		
		if (mutatedBranches.isEmpty()) {
			return Double.NEGATIVE_INFINITY; // reject move if no mutations exist (need to propose a move to add a mutation not move one)
		}
		
		int randInt = Randomizer.nextInt(mutatedBranches.size());
		int nodeNumber = mutatedBranches.get(randInt);
		Node node = tree.getNode(nodeNumber);
		
		// access all the mutations on that branch
		double[] mutationTimesOnChosenBranch = mutationStore.getAllMutationTimesOnBranch(nodeNumber);
		int nMutationsOnChosenBranch = mutationStore.getMutationCount(nodeNumber);
		
		// pick a random mutation on the chosen branch
		// only consider existing mutation times, not any extra 0's pre allocated in the array
		// mutationIndex is the mutation event in question
		int mutationIndex = Randomizer.nextInt(nMutationsOnChosenBranch); // randomizer goes up to but not including the boundary
		
		double timeOfChosenMutation = mutationTimesOnChosenBranch[mutationIndex];
		
		// now we have mutation: node number, mutation time, can get site number and to and from state
		int siteNumber = mutationStore.getSiteIndex(nodeNumber, mutationIndex);
		
		double branchLength = node.getLength();
		
		// find the boundaries of the branch
		double tMin = 0.0; // mutation times are relative, so minimum is 0.0
		double tMax = branchLength; // maximum time is length of the branch
		
		// check for other mutations on the same branch at the same site
		for (int i = 0; i < nMutationsOnChosenBranch; i++) {
			// get the site of the mutation
			int tempSiteNumber = mutationStore.getSiteIndex(nodeNumber, i);
			if (i == mutationIndex) continue; // don't compare mutation to itself
			
			if (tempSiteNumber == siteNumber) {
				double tempTime = mutationStore.getMutationTimes(nodeNumber, i);
				// update upper and lower bounds
				if (tempTime < timeOfChosenMutation && tempTime > tMin) {
					tMin = tempTime;
				} else if (tempTime > timeOfChosenMutation && tempTime < tMax) {
					tMax = tempTime;
				}
			}
		}
		
		// propose a new time uniformly within the bounds
		double newTime = tMin + Randomizer.nextDouble() * (tMax - tMin);
		
		// update the mutation state
		mutationStore.startEditing(this); // save previous state in case proposal is rejected
		mutationStore.setNewTime(nodeNumber, mutationIndex, newTime);

		assert (logHastingsRatio == 0.0);
		
//		System.out.println("after proposal, mutation time is " + mutationStore.getMutationTimes(0,0));
		return logHastingsRatio;
	}
	
	@Override
	public void accept() {
		super.accept();
		if (debug) {
			accepts++;
		}
	}

	@Override
	public List<StateNode> listStateNodes() {
		// populate state nodes
		// for beast2 MCMC code
		List<StateNode> stateNodes = new ArrayList<>();
		if (mutationStoreInput.get() != null) {
			stateNodes.add(mutationStoreInput.get());
		}
		return stateNodes;
	}

}
