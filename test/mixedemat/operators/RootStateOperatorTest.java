package mixedemat.operators;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.JukesCantor;
import beast.base.inference.parameter.RealParameter;
import mixedemat.likelihood.EmatLikelihood;
import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.util.Randomizer;
import mixedemat.mutations.MutationStore;

/**
 * Tests {@link RootStateOperator}'s {@code proposeUp}/{@code proposeDown} directly (package-
 * private for testability, matching {@code MutationMoveController}'s helper visibility).
 *
 * <p>Covers the properties this operator's design depends on:
 * <ul>
 *   <li>a root-state flip never changes any tip's reconstructed state - true both for a
 *       currently-constant site and for a site that already carries a real mutation, which is
 *       the generalization beyond "constant sites only";</li>
 *   <li>a direct up-then-down round trip exactly restores the original mutation store, and the
 *       two returned log-Hastings-ratios are exact negatives of each other;</li>
 *   <li>{@code proposeUp} correctly signals no valid move ({@code NEGATIVE_INFINITY}) when no
 *       site has room to insert a compensating mutation.</li>
 * </ul>
 */
public class RootStateOperatorTest {
    // EmatLikelihood.initCore() no longer requires every state to be present in the alignment
    // (synthesizes an inert zero-weight placeholder for any missing one instead), so these
    // alignments are deliberately NOT padded with extra all-A/all-C/all-G/all-T columns -- most
    // tests in this class check behavior specific to site 0 (the only site), which padding would
    // silently break by giving proposeUp() other, unrelated sites to pick instead.
    private static final double DELTA = 1e-9;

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

    private RootStateOperator operator(Alignment data, TreeParser tree, MutationStore store) {
        RootStateOperator op = new RootStateOperator();
        op.initByName("tree", tree, "mutationStore", store, "weight", 1.0,
                "likelihood", unknownBranchLikelihood(data, tree, store));
        return op;
    }

    private Node tipByLabel(TreeParser tree, String label) {
        for (Node tip : tree.getExternalNodes()) {
            if (tip.getID().equals(label)) {
                return tip;
            }
        }
        throw new IllegalArgumentException("no such tip: " + label);
    }

    @Test
    public void upMovePreservesTipStatesForAConstantSite() {
        // all four tips share state A at site 0 -> a genuinely "constant" site
        // make sure the up move doesn't change tip states
        Alignment data = alignment("A", "A", "A", "A");
        TreeParser tree = tree(data);
        MutationStore store = mutationStore(data, tree);
        RootStateOperator op = operator(data, tree, store);

        byte before = store.getRootState(0);
        Randomizer.setSeed(1);
        double logHastings = op.proposeUp(0.5);

        assertTrue(Double.isFinite(logHastings));
        byte after = store.getRootState(0);
        assertTrue(after != before); // proposeUp always draws a genuinely different state

        for (Node tip : tree.getExternalNodes()) {
            assertEquals(0, store.getStateAtTime(tip.getNr(), 0, 1.0));
        }
    }

    @Test
    public void upThenDownRestoresOriginalStateExactly() {
    	// make sure an up then down move returns mutations to original counts
        Alignment data = alignment("A", "A", "A", "A");
        TreeParser tree = tree(data);
        MutationStore store = mutationStore(data, tree);
        RootStateOperator op = operator(data, tree, store);

        byte originalRoot = store.getRootState(0);
        int leftId = tree.getRoot().getLeft().getNr();
        int rightId = tree.getRoot().getRight().getNr();
        int originalLeftCount = store.getMutationCount(leftId);
        int originalRightCount = store.getMutationCount(rightId);

        Randomizer.setSeed(2);
        double logUp = op.proposeUp(0.5);
        double logDown = op.proposeDown(0.5);

        // a direct round trip's two Hastings ratios must be exact negatives of each other
        assertEquals(-logUp, logDown, DELTA);

        assertEquals(originalRoot, store.getRootState(0));
        assertEquals(originalLeftCount, store.getMutationCount(leftId));
        assertEquals(originalRightCount, store.getMutationCount(rightId));
    }

    @Test
    public void upMoveWorksOnAnAlreadyActiveSiteNotJustConstantOnes() {
        // t2 has a derived state at site 0 -> site 0 already carries one real mutation
        Alignment data = alignment("A", "C", "A", "A");
        TreeParser tree = tree(data);
        MutationStore store = mutationStore(data, tree);
        RootStateOperator op = operator(data, tree, store);

        Randomizer.setSeed(3);
        double logHastings = op.proposeUp(0.5);
        assertTrue(Double.isFinite(logHastings));

        Node t2 = tipByLabel(tree, "t2");
        assertEquals(1, store.getStateAtTime(t2.getNr(), 0, 1.0)); // still C

		// make sure tip states don't change after an up move
        for (Node tip : tree.getExternalNodes()) {
            if (!tip.getID().equals("t2")) {
                assertEquals(0, store.getStateAtTime(tip.getNr(), 0, 1.0)); // still A
            }
        }
    }

    @Test
    public void proposeUpReturnsNegativeInfinityWhenNoSiteHasRoom() {
        Alignment data = alignment("A", "A", "A", "A"); // single site
        TreeParser tree = tree(data);
        MutationStore store = mutationStore(data, tree);
        RootStateOperator op = operator(data, tree, store);

        // block both of the root's children at t=0 for the only site -> nothing eligible
        int leftId = tree.getRoot().getLeft().getNr();
        int rightId = tree.getRoot().getRight().getNr();
        store.addMutationToNode(leftId, 0, (byte) 0, (byte) 1, 0.0);
        store.addMutationToNode(rightId, 0, (byte) 0, (byte) 1, 0.0);

		// move is invalid when the children have mutations at time 0s
        assertEquals(Double.NEGATIVE_INFINITY, op.proposeUp(0.5), DELTA);
    }

    /**
     * The mutation operators consult the likelihood to avoid placing mutations on branches
     * where the site is unknown, so one has to exist even where the test does not score
     * anything. Its log likelihood is never evaluated here.
     */
    private static EmatLikelihood unknownBranchLikelihood(Alignment data, TreeParser tree,
            MutationStore store) {
        JukesCantor jc = new JukesCantor();
        jc.initAndValidate();
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", jc);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));
        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName("data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", store, "substitutionModel", jc);
        return likelihood;
    }
}
