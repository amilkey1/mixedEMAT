package mixedemat.mutations;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotEquals;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.tree.TreeParser;

/**
 * Tests {@link MutationStore}'s root-flip tagging primitives added for
 * {@code RootStateOperator}: {@code newRootFlipId}/{@code tagRootFlipCompensation}/
 * {@code getRootFlipId}. The tag is a stable label (unlike {@code pairPartner}, which is a
 * positional index), so it must survive array growth and the index shift in
 * {@code removeMutation} without any special cross-referencing.
 */
public class MutationStoreRootFlipTest {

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

    private TreeParser tree(Alignment data) {
        TreeParser tree = new TreeParser();
        tree.initByName(
                "taxa", data,
                "newick", "((t1:0.1,t2:0.2):0.3,(t3:0.4,t4:0.5):0.6):0.0",
                "IsLabelledNewick", true,
                "adjustTipHeights", false);
        return tree;
    }

    private MutationStore mutationStore(Alignment data, TreeParser tree) {
        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);
        return store;
    }

    @Test
    public void newRootFlipIdMintsDistinctValues() {
    	// flipping the root to a new state should result in a new object
        MutationStore store = mutationStore(alignment("A", "A", "A", "A"), tree(alignment("A", "A", "A", "A")));
        long first = store.newRootFlipId();
        long second = store.newRootFlipId();
        assertNotEquals(first, second);
    }

    @Test
    public void untaggedMutationsDefaultToMinusOne() {
    	// if a mutation is not tagged, should return -1
        Alignment data = alignment("A", "A", "A", "A");
        TreeParser tree = tree(data);
        MutationStore store = mutationStore(data, tree);

        int leftId = tree.getRoot().getLeft().getNr();
        store.addMutationToNode(leftId, 0, (byte) 1, (byte) 0, 0.05);

        assertEquals(-1, store.getRootFlipId(leftId, 0));
    }

    @Test
    public void tagRootFlipCompensationIsReadableAfterTagging() {
        Alignment data = alignment("A", "A", "A", "A");
        TreeParser tree = tree(data);
        MutationStore store = mutationStore(data, tree);

        int leftId = tree.getRoot().getLeft().getNr();
        store.addMutationToNode(leftId, 0, (byte) 1, (byte) 0, 0.05);
        long flipId = store.newRootFlipId();
        store.tagRootFlipCompensation(leftId, 0, flipId);

        assertEquals(flipId, store.getRootFlipId(leftId, 0));
    }

    @Test
    public void removeMutationShiftsRootFlipIdLikeOtherPerMutationFields() {
        Alignment data = alignment("A", "A", "A", "A");
        TreeParser tree = tree(data);
        MutationStore store = mutationStore(data, tree);

        int leftId = tree.getRoot().getLeft().getNr();
        // three mutations on the same branch/site, chronologically ordered
        store.addMutationToNode(leftId, 0, (byte) 0, (byte) 1, 0.10);
        store.addMutationToNode(leftId, 0, (byte) 1, (byte) 2, 0.20);
        store.addMutationToNode(leftId, 0, (byte) 2, (byte) 3, 0.30);

        long tagForThird = store.newRootFlipId();
        store.tagRootFlipCompensation(leftId, 2, tagForThird);

        // remove the FIRST mutation (index 0); the tagged one should shift from index 2 -> 1
        store.removeMutation(leftId, 0);

        assertEquals(2, store.getMutationCount(leftId));
        assertEquals(tagForThird, store.getRootFlipId(leftId, 1));
        assertEquals(-1, store.getRootFlipId(leftId, 0));
    }

    @Test
    public void arrayGrowsPastInitialCapacityWithoutLosingTags() {
        Alignment data = alignment("A", "A", "A", "A");
        TreeParser tree = tree(data);
        MutationStore store = mutationStore(data, tree);
        int leftId = tree.getRoot().getLeft().getNr();

        // initial per-branch capacity is 16; push well past it to force at least one grow
        long[] ids = new long[20];
        for (int i = 0; i < 20; i++) {
            store.addMutationToNode(leftId, 0, (byte) 0, (byte) 1, i / 100.0);
            ids[i] = store.newRootFlipId();
            store.tagRootFlipCompensation(leftId, i, ids[i]);
        }

        assertEquals(20, store.getMutationCount(leftId));
        for (int i = 0; i < 20; i++) {
            assertEquals(ids[i], store.getRootFlipId(leftId, i));
        }
    }
}
