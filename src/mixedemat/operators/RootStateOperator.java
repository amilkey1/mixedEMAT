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

// proposes a new ancestral root state for a site
// works for any site, not just constant ones: traverse() only ever cares about the state
// flowing into a mutation, not the root value itself, once any mutation has fired - so a
// compensating mutation placed before whatever else already exists on a root child branch
// shields everything downstream regardless of how many real mutations exist further down

// to keep the move valid without touching tip data, the forward move adds one compensating
// mutation (newRoot --> oldRoot) on each of root's two child branches, timed uniformly within
// the gap before that branch's earliest existing mutation for the site (the whole branch if
// there isn't one yet). the reverse move collapses that pattern back.

@Description("Proposes updates to root state and adds a compensating mutation as needed to keep tip history consistent with mutation history")
public class RootStateOperator extends Operator {
	
    public final Input<Tree> treeInput = new Input<>(
            "tree", "tree containing mutations for the operator", Validate.REQUIRED);

    public final Input<MutationStore> mutationStoreInput = new Input<>(
            "mutationStore", "store containing the mutation events", Validate.REQUIRED);
    
	private boolean lastMoveWasUp;
	private boolean debug = true;
	private int upAttempts = 0, upAccepts = 0, downAttempts = 0, downAccepts = 0;

	@Override
	public void initAndValidate() {
		// TODO Auto-generated method stub
		
	}

	@Override
	public double proposal() {
		double pUp = 0.5; // TODO: hard coding for now
		// pUp is prob of adding a compensating mutation
		// pDown is prob of removing
		
		boolean up = Randomizer.nextDouble() < pUp;

		if (debug) {
			lastMoveWasUp = up;
			if (up) upAttempts++; else downAttempts++;

			if ((upAttempts + downAttempts) % 100 == 0) {
				System.err.println("rootFlipUp=" + upAccepts + "/" + upAttempts
						+ " rootFlipDown=" + downAccepts + "/" + downAttempts);
			}
		}

		return up ? proposeUp(pUp) : proposeDown(pUp);
	}
	
	@Override
	public void accept() {
		super.accept();
		if (debug) {
			if (lastMoveWasUp) {
				upAccepts++;
			}
			else {
				downAccepts++;
			}
		}
	}
	
	// resample ancestral state for a site and add compensating mutations on root's two children
	// (timed before whatever already exists there) so every existing tip state still works
	private double proposeUp(double pUp) {
		int stateCount = 4; // TODO: hard coding for now
		MutationStore mutationStore = mutationStoreInput.get();
		TreeInterface tree = treeInput.get();

		List<Integer> eligibleSites = MutationMoveController.findRootFlipUpEligibleSites(mutationStore, tree);

		if (eligibleSites.isEmpty()) {
			return Double.NEGATIVE_INFINITY; // no sites have room to insert a compensating mutation
		}

		int nEligible = eligibleSites.size();
		int site = eligibleSites.get(Randomizer.nextInt(nEligible));

		byte oldRoot = mutationStore.getRootState(site);
		int draw = Randomizer.nextInt(stateCount - 1);
		byte newRoot = (byte) (draw < oldRoot ? draw : draw + 1); // draw a new state uniformly among 3 other states

		Node root = tree.getRoot();
		Node leftChild = root.getLeft();
		Node rightChild = root.getRight();
		int leftId = leftChild.getNr();
		int rightId = rightChild.getNr();

		// gap available before whatever already exists on each branch for this site
		// (the full branch length if nothing does yet)
		double gapEndLeft = MutationMoveController.gapBeforeEarliestMutation(
				mutationStore, leftId, site, leftChild.getLength(), -1);
		double gapEndRight = MutationMoveController.gapBeforeEarliestMutation(
				mutationStore, rightId, site, rightChild.getLength(), -1);

		double tLeft = Randomizer.nextDouble() * gapEndLeft;
		double tRight = Randomizer.nextDouble() * gapEndRight;

		mutationStore.setRootState(site, newRoot);
		mutationStore.addMutationToNode(leftId, site, newRoot, oldRoot, tLeft);
		mutationStore.addMutationToNode(rightId, site, newRoot, oldRoot, tRight);

		// tag both new mutations so the down-move can find this pair by id later,
		// regardless of whether these branches are still the root's children by then
		long flipId = mutationStore.newRootFlipId();
		mutationStore.tagRootFlipCompensation(leftId, mutationStore.getMutationCount(leftId) - 1, flipId);
		mutationStore.tagRootFlipCompensation(rightId, mutationStore.getMutationCount(rightId) - 1, flipId);

		int nEligibleDownAfter = MutationMoveController.findRootFlipDownEligibleSites(mutationStore, tree).size();

		double logQUp = Math.log(pUp) - Math.log(nEligible) - Math.log(stateCount - 1)
				- Math.log(gapEndLeft) - Math.log(gapEndRight);
		double logQDown = Math.log(1 - pUp) - Math.log(nEligibleDownAfter);

		return logQDown - logQUp;
	}

	// reverse move: collapse a root flip site back into the original root state assignment
	// remove the two compensating mutations on root's children
	private double proposeDown(double pUp) {
		int stateCount = 4; // TODO: hard coding for now
        MutationStore mutationStore = mutationStoreInput.get();
        TreeInterface tree = treeInput.get();

        List<int[]> eligible = MutationMoveController.findRootFlipDownEligibleSites(mutationStore, tree);

        if (eligible.isEmpty()) {
            return Double.NEGATIVE_INFINITY; // no root-flip-pattern sites available to collapse
        }

        int nEligible = eligible.size();
        int[] chosen = eligible.get(Randomizer.nextInt(nEligible));
        int site = chosen[0];
        int nodeIdA = chosen[1];
        int indexA = chosen[2];
        int nodeIdB = chosen[3];
        int indexB = chosen[4];

        byte restoredRoot = mutationStore.getToState(nodeIdA, indexA); // shared toState of both compensating mutations

        // gap bounds as they'll be AFTER removal - needed for the reverse move's Hastings term
        double gapAAfter = MutationMoveController.gapBeforeEarliestMutation(
                mutationStore, nodeIdA, site, tree.getNode(nodeIdA).getLength(), indexA);
        double gapBAfter = MutationMoveController.gapBeforeEarliestMutation(
                mutationStore, nodeIdB, site, tree.getNode(nodeIdB).getLength(), indexB);

        mutationStore.removeMutation(nodeIdA, indexA);
        mutationStore.removeMutation(nodeIdB, indexB);
        mutationStore.setRootState(site, restoredRoot);

        int nEligibleUpAfter = MutationMoveController.findRootFlipUpEligibleSites(mutationStore, tree).size();

        double logQDown = Math.log(1 - pUp) - Math.log(nEligible);
        double logQUp = Math.log(pUp) - Math.log(nEligibleUpAfter) - Math.log(stateCount - 1)
                - Math.log(gapAAfter) - Math.log(gapBAfter);

        return logQUp - logQDown;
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
