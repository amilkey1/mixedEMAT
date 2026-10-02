package mixedemat.operators;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Set;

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

// proposes a new ancestral root state for a site
// to keep sampled tips consistent with mutation history,
// adds compensating mutations on root's child branches,
// timing of new compensatory mutations is uniform

@Description("Proposes updates to root state and adds a compensating mutation as needed to keep tip history consistent with mutation history")
public class RootStateOperator extends Operator {
	
    public final Input<Tree> treeInput = new Input<>(
            "tree", "tree containing mutations for the operator", Validate.REQUIRED);

    public final Input<MutationStore> mutationStoreInput = new Input<>(
            "mutationStore", "store containing the mutation events", Validate.REQUIRED);
    
	public final Input<EmatLikelihood> likelihoodInput = new Input<>("likelihood", "emat likelihood for unknown branch tracking", Validate.REQUIRED);
    
	private boolean lastMoveWasUp;
	private boolean debug = false;
	private int upAttempts = 0, upAccepts = 0, downAttempts = 0, downAccepts = 0;

	// lets diagnostic tests (e.g. RootFlipStrandingCheckTest, RootFlipImbalanceByOperatorGroupTest)
	// turn on the rootFlipUp/rootFlipDown accept-tally logging without needing an XML Input for
	// what is otherwise a pure debugging aid
	public void setDebug(boolean debug) {
		this.debug = debug;
	}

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
		
		mutationStoreInput.get().clearTouchedSites();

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
	double proposeUp(double pUp) {
		int stateCount = 4; // TODO: hard coding for now
		MutationStore mutationStore = mutationStoreInput.get();
		TreeInterface tree = treeInput.get();

		int nSites = mutationStore.getMutationCountsPerSiteReadOnly().length;
		
		// almost every site is eligible
		// only sites not available are ones with a mutation at exactly time 0
		// build list of non eligible sites only to save time
		Set<Integer> inEligibleSites = MutationMoveController.findRootFlipUpNonEligibleSites(mutationStore, tree); // returns sorted set
		int nEligibleSites = nSites - inEligibleSites.size();
		
		if (nEligibleSites == 0) {
			return Double.NEGATIVE_INFINITY; // no sites have room to insert a compensating mutation
		}

		int site = Randomizer.nextInt(nEligibleSites);
		
		for (int i : inEligibleSites) {
			if (i <= site) {
				site++; // skip over an ineligible site
			}
			else {
				break;
			}
		}
		mutationStore.markTouchedSite(site);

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
				mutationStore, leftId, site, -1);
		double gapEndRight = MutationMoveController.gapBeforeEarliestMutation(
				mutationStore, rightId, site, -1);

		double tLeft = Randomizer.nextDouble() * gapEndLeft;
		double tRight = Randomizer.nextDouble() * gapEndRight;
		
		// check if proposal is on an unknown branch
		if (likelihoodInput.get().isUnknownBranch(leftId, site) || (likelihoodInput.get().isUnknownBranch(rightId, site))) {
			return Double.NEGATIVE_INFINITY;
		}

		mutationStore.setRootState(site, newRoot);
		mutationStore.addMutationToNode(leftId, site, newRoot, oldRoot, tLeft);
		mutationStore.addMutationToNode(rightId, site, newRoot, oldRoot, tRight);
		
		int leftNewIndex = mutationStore.getMutationCount(leftId) - 1;
		int rightNewIndex = mutationStore.getMutationCount(rightId) - 1;
		
		MutationMoveController.tagIfFormsRoundTrip(mutationStore, leftId, site, newRoot, oldRoot, tLeft, leftNewIndex);
		MutationMoveController.tagIfFormsRoundTrip(mutationStore, rightId, site, newRoot, oldRoot, tRight, rightNewIndex);


		// tag both new mutations so the down-move can find this pair by id later,
		// regardless of whether these branches are still the root's children by then
		long flipId = mutationStore.newRootFlipId();
		mutationStore.tagRootFlipCompensation(leftId, mutationStore.getMutationCount(leftId) - 1, flipId);
		mutationStore.tagRootFlipCompensation(rightId, mutationStore.getMutationCount(rightId) - 1, flipId);

		int nEligibleDownAfter = MutationMoveController.findRootFlipDownEligibleSites(mutationStore, tree).size();
		if (debug) System.err.println("DIAG nEligibleDownAfter=" + nEligibleDownAfter);
		
		// Qup = 
		// prob choosing to move up (pUp)
		// prob choosing that site (1 / n Eligible)
		// prob choosing a new state (1 / n states - 1)
		// prob choosing new times (1 / gap len) * (1 / gap len)
		// gap len must be multiplied by branch length to get absolute mutation time
		
		// Qdown =
		// prob choosing to move down (1 - pUp)
		// prob choosing that site (1 / n eligible)
		// everything else is known once the site is chosen because there is only ever 1 possible root flip down
		

//		double logQUp = Math.log(pUp) - Math.log(nEligible) - Math.log(stateCount - 1)
//				- Math.log(gapEndLeft * leftChild.getLength()) - Math.log(gapEndRight * rightChild.getLength());
//		double logQDown = Math.log(1 - pUp) - Math.log(nEligibleDownAfter);
		
		double logQUp = Math.log(pUp) - Math.log(nEligibleSites) - Math.log(stateCount - 1)
				- Math.log(gapEndLeft) - Math.log(gapEndRight);
		double logQDown = Math.log(1 - pUp) - Math.log(nEligibleDownAfter);

		return logQDown - logQUp;
	}

	// reverse move: collapse a root flip site back into the original root state assignment
	// remove the two compensating mutations on root's children
	double proposeDown(double pUp) {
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
        
        mutationStore.markTouchedSite(site);

        byte restoredRoot = mutationStore.getToState(nodeIdA, indexA); // shared toState of both compensating mutations

        if (debug) {
            long flipA = mutationStore.getRootFlipId(nodeIdA, indexA);
            long flipB = mutationStore.getRootFlipId(nodeIdB, indexB);
            boolean genuine = flipA != -1 && flipA == flipB;
            System.err.println("DIAG proposeDown nEligible=" + nEligible + " genuineTagMatch=" + genuine
                    + " flipA=" + flipA + " flipB=" + flipB);
        }

        // gap bounds as they'll be AFTER removal - needed for the reverse move's Hastings term
        double gapAAfter = MutationMoveController.gapBeforeEarliestMutation(
                mutationStore, nodeIdA, site, indexA);
        double gapBAfter = MutationMoveController.gapBeforeEarliestMutation(
                mutationStore, nodeIdB, site, indexB);

        mutationStore.removeMutation(nodeIdA, indexA);
        mutationStore.removeMutation(nodeIdB, indexB);
        mutationStore.setRootState(site, restoredRoot);

        int nEligibleUpAfter = MutationMoveController.findRootFlipUpEligibleSites(mutationStore, tree).size();

		// Qup = 
		// prob choosing to move up (pUp)
		// prob choosing that site (1 / n Eligible)
		// prob choosing a new state (1 / n states - 1)
		// prob choosing new times (1 / gap len) * (1 / gap len)
		// gap len must be multiplied by branch length to get absolute mutation time
		
		// Qdown =
		// prob choosing to move down (1 - pUp)
		// prob choosing that site (1 / n eligible)
		// everything else is known once the site is chosen because there is only ever 1 possible root flip down
        
//        double logQDown = Math.log(1 - pUp) - Math.log(nEligible);
//        double logQUp = Math.log(pUp) - Math.log(nEligibleUpAfter) - Math.log(stateCount - 1)
//                - Math.log(gapAAfter * tree.getNode(nodeIdA).getLength()) - Math.log(gapBAfter * tree.getNode(nodeIdB).getLength());
        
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
