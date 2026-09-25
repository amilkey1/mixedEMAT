package mixedemat.operators;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.util.List;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.JukesCantor;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.likelihood.EmatLikelihood;
import mixedemat.mutations.MutationStore;

/**
 * Tests the {@code MutationMoveController} helpers added for {@code RootStateOperator}'s
 * general (any-site) design: {@code findRootFlipUpEligibleSites}/{@code findRootFlipDownEligibleSites},
 * and {@code MutationStore.releaseRootFlipCompensation}.
 *
 * <p>An earlier design let {@code findRootFlipDownEligibleSites} match a compensating pair by
 * {@code rootFlipId}/{@code toState} anywhere in the tree, not just among the root's <em>current</em>
 * children -- meant to survive WilsonBalding/SubtreeSlide moving a compensating mutation's branch
 * away from the root. That was found unsafe: matching by tag/toState alone, without requiring the
 * candidate's parent to actually be root, could collapse a pair that only *looks* like a genuine
 * flip pair into a tip-inconsistent history (see {@code rootstateoperator_proposedown_
 * noncchildren_collapse_bug} in memory -- the fix now requires each candidate's parent to be root).
 * {@code findRootFlipDownEligibleSitesExcludesNonRootChildren} and {@code
 * rootFlipDownExcludesGenuineLookingNonSisterPair} below test that current, safer contract.
 *
 * <p>Detour and Triangle are both now allowed to touch root-flip-tagged mutations (see
 * {@code findDetourSplitCandidatesIncludesRootFlipTaggedMutations} below, and the matching
 * checks in {@code MutationTriangleOperator}). This used to be unsafe: {@code
 * releaseRootFlipCompensation} frees both tags the instant either side is touched, and the
 * root-state change that created the pair had no other way to be reversed, producing an
 * irreversible, monotonically growing mutation count (confirmed via a real MCMC run). That's no
 * longer true because {@code findRootFlipDownEligibleSites} no longer depends on the tag
 * surviving -- it rediscovers a removable pair structurally (matching {@code toState}, each side
 * independently the earliest mutation for its own {@code (nodeId, site)}), so a pair split apart
 * by Detour and later merged back together becomes eligible again on its own, tag or no tag.
 */
public class MutationMoveControllerRootFlipTest {
    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment here is padded with an all-A, all-C, all-G and all-T column. Nothing in this
     * class asserts a likelihood value, so the padding only has to exist.
     */
    private static final String PAD = "ACGT";


    private Alignment alignment(String s1, String s2, String s3, String s4) {
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("t1", s1 + PAD),
                "sequence", new Sequence("t2", s2 + PAD),
                "sequence", new Sequence("t3", s3 + PAD),
                "sequence", new Sequence("t4", s4 + PAD),
                "dataType", "nucleotide");
        return data;
    }

    private TreeParser tree(String newick, Alignment data) {
        TreeParser tree = new TreeParser();
        tree.initByName(
                "taxa", data,
                "newick", newick,
                "IsLabelledNewick", true,
                "adjustTipHeights", false);
        return tree;
    }

    private MutationStore mutationStore(Alignment data, TreeParser tree) {
        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);
        return store;
    }

    private int nodeIdByLabel(TreeParser tree, String label) {
        for (Node leaf : tree.getExternalNodes()) {
            if (leaf.getID().equals(label)) {
                return leaf.getNr();
            }
        }
        throw new IllegalArgumentException("no such tip: " + label);
    }

    private boolean containsNodeIndex(List<int[]> candidates, int nodeId, int index) {
        for (int[] c : candidates) {
            if (c[0] == nodeId && c[1] == index) {
                return true;
            }
        }
        return false;
    }

    // eligible entries are {site, nodeIdA, indexA, nodeIdB, indexB}; order between A/B is
    // unspecified, so check both orderings
    private boolean containsPair(List<int[]> eligible, int nodeIdA, int indexA, int nodeIdB, int indexB) {
        for (int[] pair : eligible) {
            boolean forward = pair[1] == nodeIdA && pair[2] == indexA && pair[3] == nodeIdB && pair[4] == indexB;
            boolean backward = pair[1] == nodeIdB && pair[2] == indexB && pair[3] == nodeIdA && pair[4] == indexA;
            if (forward || backward) {
                return true;
            }
        }
        return false;
    }

    @Test
    public void findRootFlipDownEligibleSitesExcludesNonRootChildren() {
        Alignment data = alignment("A", "A", "A", "A");
        // t1 and t3 are tip branches, neither of which is a child of the root (i12/i34 are) --
        // even though they carry a genuinely matching, correctly-tagged compensating pair, they
        // must NOT be found eligible: collapsing a pair whose parent isn't literally root could
        // produce a tip-inconsistent history (rootstateoperator_proposedown_noncchildren_collapse_bug).
        TreeParser tree = tree("((t1:0.1,t2:0.1):0.1,(t3:0.1,t4:0.1):0.1):0.0", data);
        MutationStore store = mutationStore(data, tree);

        int t1 = nodeIdByLabel(tree, "t1");
        int t3 = nodeIdByLabel(tree, "t3");

        store.addMutationToNode(t1, 0, (byte) 1, (byte) 0, 0.02);
        store.addMutationToNode(t3, 0, (byte) 1, (byte) 0, 0.03);
        long flipId = store.newRootFlipId();
        store.tagRootFlipCompensation(t1, 0, flipId);
        store.tagRootFlipCompensation(t3, 0, flipId);

        List<int[]> eligible = MutationMoveController.findRootFlipDownEligibleSites(store, tree);

        assertFalse("t1/t3 are not root's current children, so they must not be found eligible "
                        + "even though they carry a matching tagged pair",
                containsPair(eligible, t1, 0, t3, 0));
    }

    @Test
    public void findRootFlipDownEligibleSitesRejectsMismatchedToStates() {
        Alignment data = alignment("A", "A", "A", "A");
        TreeParser tree = tree("((t1:0.1,t2:0.1):0.1,(t3:0.1,t4:0.1):0.1):0.0", data);
        MutationStore store = mutationStore(data, tree);

        int t1 = nodeIdByLabel(tree, "t1");
        int t3 = nodeIdByLabel(tree, "t3");

        store.addMutationToNode(t1, 0, (byte) 1, (byte) 0, 0.02); // toState A
        store.addMutationToNode(t3, 0, (byte) 1, (byte) 2, 0.03); // toState G - mismatched
        
        // no eligible root sites to flip down (combine into one new ancestral state) b/c child mutations don't match
        long flipId = store.newRootFlipId();
        store.tagRootFlipCompensation(t1, 0, flipId);
        store.tagRootFlipCompensation(t3, 0, flipId);

        assertTrue(MutationMoveController.findRootFlipDownEligibleSites(store, tree).isEmpty());
    }

    @Test
    public void findRootFlipUpEligibleSitesExcludesSiteWithMutationExactlyAtTimeZero() {
        // 6 constant sites so multiple valid site indices exist
        Alignment data = alignment("AAAAAA", "AAAAAA", "AAAAAA", "AAAAAA");
        TreeParser tree = tree("((t1:0.1,t2:0.1):0.1,(t3:0.1,t4:0.1):0.1):0.0", data);
        MutationStore store = mutationStore(data, tree);

        int leftId = tree.getRoot().getLeft().getNr();
        store.addMutationToNode(leftId, 3, (byte) 0, (byte) 1, 0.0); // blocks site 3 specifically b/c time is exactly 0

        List<Integer> eligible = MutationMoveController.findRootFlipUpEligibleSites(store, tree);
        assertFalse(eligible.contains(3));
        assertTrue(eligible.contains(0)); // untouched sites remain eligible
    }

    @Test
    public void findDetourSplitCandidatesIncludesRootFlipTaggedMutations() {
        // root-flip compensations ARE now eligible for Detour: findRootFlipDownEligibleSites no
        // longer depends on the rootFlipId tag surviving to find a removable pair -- it matches
        // structurally (same toState, each side independently the earliest mutation for its own
        // (nodeId, site)) -- so releaseRootFlipCompensation freeing both tags when Detour splits
        // one side no longer strands the other: a pair split apart and later merged back together
        // is rediscovered on its own, tag or no tag. see the class-level javadoc above.
        Alignment data = alignment("A", "A", "A", "A");
        TreeParser tree = tree("((t1:0.1,t2:0.1):0.1,(t3:0.1,t4:0.1):0.1):0.0", data);
        MutationStore store = mutationStore(data, tree);

        int t1 = nodeIdByLabel(tree, "t1");
        store.addMutationToNode(t1, 0, (byte) 1, (byte) 0, 0.02);

        long flipId = store.newRootFlipId();
        store.tagRootFlipCompensation(t1, 0, flipId);

        assertTrue(containsNodeIndex(MutationMoveController.findDetourSplitCandidates(store, tree), t1, 0));
    }

    @Test
    public void releaseRootFlipCompensationFreesBothSidesOfATaggedPair() {
        Alignment data = alignment("A", "A", "A", "A");
        TreeParser tree = tree("((t1:0.1,t2:0.1):0.1,(t3:0.1,t4:0.1):0.1):0.0", data);
        MutationStore store = mutationStore(data, tree);

        int t1 = nodeIdByLabel(tree, "t1");
        int t3 = nodeIdByLabel(tree, "t3");
        store.addMutationToNode(t1, 0, (byte) 1, (byte) 0, 0.02);
        store.addMutationToNode(t3, 0, (byte) 1, (byte) 0, 0.03);
        long flipId = store.newRootFlipId();
        store.tagRootFlipCompensation(t1, 0, flipId);
        store.tagRootFlipCompensation(t3, 0, flipId);

        // releasing via t1's side must also free t3's side (the cross-branch partner) --
        // otherwise t3's mutation would be permanently stranded once t1's is consumed elsewhere
        store.releaseRootFlipCompensation(t1, 0);

        assertEquals(-1, store.getRootFlipId(t1, 0));
        assertEquals(-1, store.getRootFlipId(t3, 0));
    }

    private double calculateLogP(Alignment data, TreeParser tree, MutationStore store) {
        JukesCantor jc = new JukesCantor();
        jc.initAndValidate();
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", jc);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data,
                "tree", tree,
                "siteModel", siteModel,
                "branchRateModel", clock,
                "mutationStore", store,
                "substitutionModel", jc);
        return likelihood.calculateLogP();
    }

    @Test
    public void rootFlipDownExcludesGenuineLookingNonSisterPair() {
        // a genuine (not hand-waved) root-flip pair on t1/t3, which are NOT siblings (t1's
        // sibling is t2, t3's sibling is t4) and NOT the root's current children (i12/i34 are).
        // the alignment stays fully constant (all A) throughout -- t1/t3's mutations flip back
        // to the TRUE observed value (A), not to some other derived state, which is what keeps
        // this site parsimony-uninformative (the kind MutationStore/EmatLikelihood actually
        // handles) rather than the informative 2/2 split an earlier, wrong version of this
        // scenario produced by mistakenly using a different toState for t1/t3 than for t2/t4.
        // t2/t4 each carry their own "insulating" mutation (toState=A) so their observed state
        // doesn't depend on rootStates[0] at all -- realistic in that ordinary operators
        // routinely add invisible mutation history to constant sites over a real MCMC run.
        //
        // Even though this t1/t3 pair matches perfectly on every structural criterion
        // (rootFlipId tag, toState, each independently the earliest mutation on its own branch)
        // and even looks like a real flip pair by eye, it must still be EXCLUDED from
        // findRootFlipDownEligibleSites, because neither t1 nor t3 is root's current child --
        // exactly the rootstateoperator_proposedown_noncchildren_collapse_bug case this fix
        // guards against.
        Alignment data = alignment("A", "A", "A", "A");
        TreeParser tree = tree("((t1:0.1,t2:0.1):0.1,(t3:0.1,t4:0.1):0.1):0.0", data);
        MutationStore store = mutationStore(data, tree);

        int t1 = nodeIdByLabel(tree, "t1");
        int t2 = nodeIdByLabel(tree, "t2");
        int t3 = nodeIdByLabel(tree, "t3");
        int t4 = nodeIdByLabel(tree, "t4");

        store.setRootState(0, (byte) 1); // C -- the hypothetical "flipped" root state

        store.addMutationToNode(t1, 0, (byte) 1, (byte) 0, 0.5); // C -> A
        store.addMutationToNode(t3, 0, (byte) 1, (byte) 0, 0.5); // C -> A
        // t2/t4 need to stay insulated from rootStates[0] regardless of whether it's currently
        // C (before) or A (after) -- a single mutation straight to A would become a degenerate
        // A->A self-transition once rootStates[0] itself becomes A (found via the
        // rejectedImpossibleSubstitution counter: a single-mutation version of this test failed
        // with exactly that). A two-step chain through a third state (G, matching neither C nor
        // A) keeps every step valid regardless of what's upstream.
        store.addMutationToNode(t2, 0, (byte) 0, (byte) 2, 0.05); // (anything) -> G, always valid
        store.addMutationToNode(t2, 0, (byte) 2, (byte) 0, 0.15); // G -> A, always valid
        store.addMutationToNode(t4, 0, (byte) 0, (byte) 2, 0.05);
        store.addMutationToNode(t4, 0, (byte) 2, (byte) 0, 0.15);

        long flipId = store.newRootFlipId();
        store.tagRootFlipCompensation(t1, 0, flipId);
        store.tagRootFlipCompensation(t3, 0, flipId);

        double logPBefore = calculateLogP(data, tree, store);
        assertTrue("expected a finite logP before any down-move", Double.isFinite(logPBefore));

        List<int[]> eligible = MutationMoveController.findRootFlipDownEligibleSites(store, tree);
        assertFalse("t1/t3 must not be eligible -- neither is root's current child, even though "
                        + "the pair matches on every other criterion",
                containsPair(eligible, t1, 0, t3, 0));
    }

    @Test
    public void releaseRootFlipCompensationIsNoOpForUntaggedMutations() {
        Alignment data = alignment("A", "A", "A", "A");
        TreeParser tree = tree("((t1:0.1,t2:0.1):0.1,(t3:0.1,t4:0.1):0.1):0.0", data);
        MutationStore store = mutationStore(data, tree);

        int t1 = nodeIdByLabel(tree, "t1");
        store.addMutationToNode(t1, 0, (byte) 1, (byte) 0, 0.02);

        store.releaseRootFlipCompensation(t1, 0); // should not throw, no-op
        assertEquals(-1, store.getRootFlipId(t1, 0));
    }
}
