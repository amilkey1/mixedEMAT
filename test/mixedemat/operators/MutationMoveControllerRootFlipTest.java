package mixedemat.operators;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.util.List;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import mixedemat.mutations.MutationStore;

/**
 * Tests the {@code MutationMoveController} helpers added for {@code RootStateOperator}'s
 * general (any-site) design: {@code findRootFlipUpEligibleSites}/{@code findRootFlipDownEligibleSites},
 * and {@code MutationStore.releaseRootFlipCompensation}.
 *
 * <p>The key property under test in {@code findRootFlipDownEligibleSitesFindsTaggedPairRegardlessOfTreePosition}
 * is that a compensating pair is found by matching {@code rootFlipId} anywhere in the tree,
 * not by asking which nodes are the root's <em>current</em> children - the fix for the bug where
 * a compensating mutation became permanently unreachable once WilsonBalding/SubtreeSlide moved
 * its branch away from the root.
 *
 * <p>Detour and Triangle both exclude root-flip-tagged mutations from their own eligible-move
 * candidates entirely (see {@code findDetourSplitCandidatesExcludesRootFlipTaggedMutations}
 * below, and the matching checks in {@code MutationTriangleOperator}) -- confirmed, via a real
 * MCMC run, that letting them touch one side of a tagged pair permanently strands the other
 * side (releaseRootFlipCompensation frees both tags, but the root-state change that created the
 * pair has no other way to be reversed), producing an irreversible, monotonically growing
 * mutation count.
 */
public class MutationMoveControllerRootFlipTest {

    private Alignment alignment(String s1, String s2, String s3, String s4) {
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("t1", s1),
                "sequence", new Sequence("t2", s2),
                "sequence", new Sequence("t3", s3),
                "sequence", new Sequence("t4", s4),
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

    @Test
    public void findRootFlipDownEligibleSitesFindsTaggedPairRegardlessOfTreePosition() {
        Alignment data = alignment("A", "A", "A", "A");
        // t1 and t3 are tip branches, neither of which is a child of the root
        // assign them compensatory mutations
        // this test should flag both as eligible sites even though t1 and t3 are not children of the root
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

        assertEquals(1, eligible.size());
        int[] found = eligible.get(0);
        assertEquals(0, found[0]); // site
        boolean matchesForward = found[1] == t1 && found[2] == 0 && found[3] == t3 && found[4] == 0;
        boolean matchesBackward = found[1] == t3 && found[2] == 0 && found[3] == t1 && found[4] == 0;
        assertTrue(matchesForward || matchesBackward);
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
    public void findDetourSplitCandidatesExcludesRootFlipTaggedMutations() {
        // root-flip compensations are NOT eligible for Detour: releaseRootFlipCompensation()
        // frees BOTH sides of the tag when only one side is touched, but the root-state change
        // that created the pair (MutationStore.setRootState) has no other path back once that
        // happens -- unlike a round-trip pair, a root-flip pair carries state outside the two
        // mutation events themselves, so breaking it silently strands the other side forever
        Alignment data = alignment("A", "A", "A", "A");
        TreeParser tree = tree("((t1:0.1,t2:0.1):0.1,(t3:0.1,t4:0.1):0.1):0.0", data);
        MutationStore store = mutationStore(data, tree);

        int t1 = nodeIdByLabel(tree, "t1");
        store.addMutationToNode(t1, 0, (byte) 1, (byte) 0, 0.02);

        long flipId = store.newRootFlipId();
        store.tagRootFlipCompensation(t1, 0, flipId);

        assertFalse(containsNodeIndex(MutationMoveController.findDetourSplitCandidates(store, tree), t1, 0));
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
