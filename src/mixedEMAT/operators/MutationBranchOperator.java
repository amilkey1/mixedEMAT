package mixedEMAT.operators;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ThreadLocalRandom;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.core.Input.Validate;
import beast.base.inference.Operator;
import beast.base.inference.StateNode;
import beast.base.util.Randomizer;
import beast.base.evolution.tree.Tree;
import beast.base.evolution.tree.TreeInterface;
import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.tree.Node;
import beast.base.core.Description;
import mixedEMAT.mutations.*;


// this class proposes new mutations and deletes old mutations
@Description("Proposes adding and deleting mutations.")
public class MutationBranchOperator extends Operator {
	// inputs for XML parsing
	public final Input<Tree> treeInput = new Input<> (
			"tree", "Tree containing mutations for operator", Validate.REQUIRED);
	
	public final Input<MutationStore> mutationStoreInput = new Input<> (
			"mutationStore", "store containing mutation events", Validate.REQUIRED);
	
    public final Input<Alignment> dataInput = new Input<>(
            "alignment", 
            "uninformative sites only", 
            Input.Validate.REQUIRED);
	
	private double pAdd;
	
	@Override
	public void initAndValidate() {
	}

	@Override
	public double proposal() {
		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();
		
		pAdd = 0.5; // TODO: hard coding for now - probability of adding
		int nodeCount = tree.getNodeCount();
		
		// get total mutation count and total tree length
		int totalMutations = 0;
		double totalTreeLength = 0.0;
		
		for (int i = 0; i < nodeCount; i++) {
			Node node = tree.getNode(i);
			if (!node.isRoot()) {
				totalMutations += mutationStore.getMutationCount(i);
				totalTreeLength += node.getLength();
			}
		}
		
		boolean add = false;
		
		if (totalMutations == 0) {
			// if 0 mutations, must add
			add = true;
		} else {
			double rand = Randomizer.nextDouble();
			add = rand < pAdd;
		}
		
		if (add) {
			return proposeAddMutation(totalMutations, totalTreeLength, pAdd);
		}
		else {
			return proposeRemoveMutation(totalMutations, totalTreeLength, pAdd);
		}
	}

	// add new mutation to random branch and return log-Hastings ratio (prob move / prob reverse move)
	private double proposeAddMutation(int totalMutations, double totalTreeLength, double pAdd) {
		int stateCount = 4; // TODO: hard coding for now
		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();
		int nSites = dataInput.get().getSiteCount();
		
		// choose a non-root branch, weighted by tree length
		Node selectedNode = sampleBranchByLength(totalTreeLength);
		int nodeId = selectedNode.getNr();
		double branchLength = selectedNode.getLength();
		
		// pick a mutation time along the branch
		double newTime = ThreadLocalRandom.current().nextDouble(0.0, branchLength);
		
		// get a random site and toState
		int site = Randomizer.nextInt(nSites);
		byte toState = (byte) Randomizer.nextInt(4);
		byte fromState = mutationStore.getStateAtTime(nodeId, site, newTime);
		// toState cannot equal fromState
		if (toState == fromState) {
			if (toState == stateCount - 1) {
				toState--;
			}
			else {
				toState++;
			}
		}
		
		// add the mutation
		mutationStore.addMutationToNode(nodeId, site, fromState, toState, newTime);
		
		// calculate log Hastings ratio to account for dimension change
		// log hastings ratio is log(q(reverse aka delete proposal)) - log(q(forward aka add proposal))
		double pDeleteReverse = 1 - pAdd;
        double pAddForward = (totalMutations == 0) ? 1.0 : pAdd; // if 0 mutations, must add, can't delete

        // account for prob choosing this branch and site and toState
        double logQAdd = Math.log(pAddForward) - Math.log(totalTreeLength) 
                       - Math.log(nSites) - Math.log(stateCount - 1);
        
        // account for selecting that specific mutation if you were going to delete
        double logQDelete = Math.log(pDeleteReverse) - Math.log(totalMutations + 1);

        return logQDelete - logQAdd;
	}
	
	// add new mutation to random branch and return log-Hastings ratio (prob move / prob reverse move)
	private double proposeRemoveMutation(int totalMutations, double totalTreeLength, double pAdd) {
		int stateCount = 4; // TODO: hard coding for now
		TreeInterface tree = treeInput.get();
		MutationStore mutationStore = mutationStoreInput.get();
		int nSites = dataInput.get().getSiteCount();
		
		// pick an existing mutation to remove
		int targetIndex = Randomizer.nextInt(totalMutations);
		
		int accumulated = 0;
		int targetNodeId = -1;
		int targetMutationIndex = -1;
		
		for (int i = 0; i < tree.getNodeCount(); i++) {
			int count = mutationStore.getMutationCount(i);
			if (accumulated + count > targetIndex) {
				targetNodeId = i;
				targetMutationIndex = targetIndex - accumulated;
				break;
			}
			accumulated += count;
		}
		
		// choose a branch
		Node selectedNode = tree.getNode(targetNodeId);
		
		// remove the mutation
		mutationStore.removeMutation(targetNodeId, targetMutationIndex);
		
		// calculate log Hastings ratio: log(q(reverse proposal)) - log(q(forward proposal))
		// where reverse proposal is adding and forward proposal is deleting
		
		double forwardPDelete = 1.0 - pAdd; // delete proposals only happen if nmutations > 0
		double reversePAdd = (totalMutations - 1 == 0) ? 1.0 : pAdd;

        double logQDelete = Math.log(forwardPDelete) - Math.log(totalMutations); // scale probability by total number of mutations
        
        double logQAdd = Math.log(reversePAdd) - Math.log(totalTreeLength) 
                       - Math.log(nSites) - Math.log(stateCount - 1); // state counts include prob of picking new states
        // totalTreeLength accounts for prob of picking exact branch and time and state if reversing move
        // siteCount includes picking exact site

        return logQAdd - logQDelete;
	}
	
	private Node sampleBranchByLength(double totalTreeLength) {
		TreeInterface tree = treeInput.get();
		double rand = Randomizer.nextDouble();
		double r = rand * totalTreeLength;
		double accumulated = 0.0;
		
		for (int i = 0; i < tree.getNodeCount(); i++) {
			Node node = tree.getNode(i);
			if (!node.isRoot()) {
				accumulated += node.getLength();
				if (accumulated >= r) {
					return node;
				}
			}
		}
		// fallback safety
		return tree.getRoot().getChild(0);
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
