package mixedemat.operators;

import java.util.ArrayList;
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

// proposes a new ancestral I root state for a site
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
		if (mutationStoreInput.get().dataInput.get().getSiteCount() == 0) {
			return Double.NEGATIVE_INFINITY;
		}
		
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
	
// count-change tally (debugging) disabled; uncomment this method and the CountDeltaTally calls to re-enable
//	@Override
//	public void reject(final int reason) {
//		CountDeltaTally.record("RootState", false, mutationStoreInput.get());
//		super.reject(reason);
//	}

	@Override
	public void accept() {
		super.accept();
//		CountDeltaTally.record("RootState", true, mutationStoreInput.get());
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
		// only sites not available are ones with a mutation at exactly time 0 and BOTH children unknown
		// build list of non eligible sites only to save time
		Set<Integer> inEligibleSites = MutationMoveController.findRootFlipUpNonEligibleSites(mutationStore, tree, likelihoodInput); // returns sorted set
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
		
//		kappa-aware new root state (uses the rate matrix):
//		double[] probs = MutationMoveController.stateProposalProbs(likelihoodInput.get(), oldRoot);
//		byte newRoot = MutationMoveController.drawState(probs);

		int draw = Randomizer.nextInt(stateCount - 1);
		byte newRoot = (byte) (draw < oldRoot ? draw : draw + 1); // draw a new state uniformly among 3 other states
//		if (CountDeltaTally.ENABLED) CountDeltaTally.notePath3(oldRoot, newRoot, oldRoot);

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

		mutationStore.setRootState(site, newRoot);
		
		// only add the root flip if the branch is not unknown
		if (!likelihoodInput.get().isUnknownBranch(leftId, site)) {
			mutationStore.addMutationToNode(leftId, site, newRoot, oldRoot, tLeft);
		} else {
			gapEndLeft = 1.0;
		}
		if (!likelihoodInput.get().isUnknownBranch(rightId, site)) {
			mutationStore.addMutationToNode(rightId, site, newRoot, oldRoot, tRight);
		} else {
			gapEndRight = 1.0;
		}

		int nEligibleDownAfter = MutationMoveController.findRootFlipDownEligibleSites(mutationStore, tree, likelihoodInput).size();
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
		
//		double logQUp = Math.log(pUp) - Math.log(nEligibleSites) - Math.log(stateCount - 1)
//				- Math.log(gapEndLeft) - Math.log(gapEndRight);
//		double logQDown = Math.log(1 - pUp) - Math.log(nEligibleDownAfter);

		double logQUp = Math.log(pUp) - Math.log(nEligibleSites) - Math.log(stateCount - 1)
				- Math.log(gapEndLeft) - Math.log(gapEndRight);
//		kappa-aware version of logQUp:
//		double logQUp = Math.log(pUp) - Math.log(nEligibleSites) + Math.log(probs[newRoot])
//				- Math.log(gapEndLeft) - Math.log(gapEndRight);
		double logQDown = Math.log(1 - pUp) - Math.log(nEligibleDownAfter);

		
		return logQDown - logQUp;
	}

	// reverse move: collapse a root flip site back into the original root state assignment
	// remove the two compensating mutations on root's children
	double proposeDown(double pUp) {
		int stateCount = 4; // TODO: hard coding for now
        MutationStore mutationStore = mutationStoreInput.get();
        TreeInterface tree = treeInput.get();

        List<int[]> eligible = MutationMoveController.findRootFlipDownEligibleSites(mutationStore, tree, likelihoodInput);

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
//        kappa-aware only: root state before the collapse
//        byte flippedRoot = mutationStore.getRootState(site);

        if (debug) {
            System.err.println("DIAG proposeDown nEligible=" + nEligible);
        }

        // gap bounds as they'll be AFTER removal - needed for the reverse move's Hastings term
        double gapBAfter = 1.0;
   
        double gapAAfter = MutationMoveController.gapBeforeEarliestMutation(
                mutationStore, nodeIdA, site, indexA);
        
        // guard against B being unknown
        if (nodeIdB >= 0) {
        	gapBAfter = MutationMoveController.gapBeforeEarliestMutation(
                mutationStore, nodeIdB, site, indexB);
        }
		
        mutationStore.removeMutation(nodeIdA, indexA);
        
        if (nodeIdB >= 0) {
        	mutationStore.removeMutation(nodeIdB, indexB);
        }
        mutationStore.setRootState(site, restoredRoot);

        // TODO: why use this and not just reuse root flip non eligible?
        int nEligibleUpAfter = MutationMoveController.findRootFlipUpEligibleSites(mutationStore, tree, likelihoodInput).size();

//		double[] probs = MutationMoveController.stateProposalProbs(likelihoodInput.get(), restoredRoot);
		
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
//                - Math.log(gapAAfter) - Math.log(gapBAfter);

        double logQDown = Math.log(1 - pUp) - Math.log(nEligible);
        double logQUp = Math.log(pUp) - Math.log(nEligibleUpAfter) - Math.log(stateCount - 1)
                - Math.log(gapAAfter) - Math.log(gapBAfter);
//        kappa-aware version of logQUp:
//        double logQUp = Math.log(pUp) - Math.log(nEligibleUpAfter) + Math.log(probs[flippedRoot])
//                - Math.log(gapAAfter) - Math.log(gapBAfter);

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
