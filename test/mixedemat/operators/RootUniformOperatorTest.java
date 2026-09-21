package mixedemat.operators;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotEquals;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.HKY;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;
import mixedemat.likelihood.EmatLikelihood;
import mixedemat.mutations.MutationStore;

/**
 * Deterministic (single-site, single-candidate) correctness tests for
 * {@link RootUniformOperator#proposal()}. With exactly one eligible (site, direction) pair, the
 * operator's own {@code Randomizer.nextInt(1)} candidate choice is forced, so these tests only
 * exercise randomness in the new compensating mutation's placement time -- everything about which
 * branch ends up with the mutation, and what the tip states end up being, is deterministic.
 *
 * <p>The core property under test is the one the whole move's validity rests on: relocating the
 * root-adjacent mutation to root's other child is a pure reparameterization, so every tip's
 * reconstructed state must be byte-identical before and after.
 */
public class RootUniformOperatorTest {

    private static final byte A = 0;
    private static final byte C = 1;

    private Alignment twoTaxonAlignment() {
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("TaxonA", "A"),
                "sequence", new Sequence("TaxonB", "A"),
                "dataType", "nucleotide");
        return data;
    }

    private TreeParser twoTaxonTree(Alignment data) {
        TreeParser tree = new TreeParser();
        tree.initByName(
                "taxa", data,
                "newick", "(TaxonA:1.0,TaxonB:1.0);",
                "IsLabelledNewick", true,
                "adjustTipHeights", false);
        return tree;
    }

    // minimal EmatLikelihood, only needed so operators have something to wire their new
    // required "likelihood" input to (used for the unknown-branch guard) -- not otherwise
    // exercised by these deterministic, structural tests
    private EmatLikelihood ematLikelihood(Alignment data, TreeParser tree, MutationStore store) {
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter("2.0"),
                "frequencies", frequencies());
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", hky);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));
        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", store,
                "substitutionModel", hky, "constantSites", false);
        return likelihood;
    }

    private Frequencies frequencies() {
        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", new RealParameter("0.25 0.25 0.25 0.25"));
        return freqs;
    }

    @Test
    public void singleFlipPreservesTipStatesAndMutationCount() {
        Alignment data = twoTaxonAlignment();
        TreeParser tree = twoTaxonTree(data);

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);

        int leftId = tree.getRoot().getLeft().getNr();
        int rightId = tree.getRoot().getRight().getNr();

        // site 0: root state A, single A->C mutation on the left child only
        store.addMutationToNode(leftId, 0, A, C, 0.4);

        byte tipLeftBefore = store.getStateAtTime(leftId, 0, 1.0);
        byte tipRightBefore = store.getStateAtTime(rightId, 0, 1.0);
        int mutationCountBefore = store.getMutationCountAtSite(0);

        assertEquals("sanity check on test setup", C, tipLeftBefore);
        assertEquals("sanity check on test setup", A, tipRightBefore);
        assertEquals("sanity check on test setup", 1, mutationCountBefore);

        EmatLikelihood likelihood = ematLikelihood(data, tree, store);
        RootUniformOperator op = new RootUniformOperator();
        op.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 1.0);

        Randomizer.setSeed(7);
        double logHastings = op.proposal();

        // only one eligible candidate exists, so the move must actually execute
        assertNotEquals("expected a valid move with exactly one eligible candidate",
                Double.NEGATIVE_INFINITY, logHastings, 0.0);

        byte tipLeftAfter = store.getStateAtTime(leftId, 0, 1.0);
        byte tipRightAfter = store.getStateAtTime(rightId, 0, 1.0);
        int mutationCountAfter = store.getMutationCountAtSite(0);

        assertEquals("tip state at TaxonA must be unchanged by a pure reparameterization",
                tipLeftBefore, tipLeftAfter);
        assertEquals("tip state at TaxonB must be unchanged by a pure reparameterization",
                tipRightBefore, tipRightAfter);
        assertEquals("total mutation count for the site must be unchanged", mutationCountBefore, mutationCountAfter);

        // the mutation should have relocated: left branch now empty, right branch now carries it
        assertEquals(0, store.getMutationCount(leftId));
        assertEquals(1, store.getMutationCount(rightId));
        assertEquals("root state should now be the old mutation's end state", C, store.getRootState(0));
    }

    @Test
    public void applyingTwiceReturnsToOriginalOrientation() {
        Alignment data = twoTaxonAlignment();
        TreeParser tree = twoTaxonTree(data);

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);

        int leftId = tree.getRoot().getLeft().getNr();
        int rightId = tree.getRoot().getRight().getNr();

        store.addMutationToNode(leftId, 0, A, C, 0.4);

        EmatLikelihood likelihood = ematLikelihood(data, tree, store);
        RootUniformOperator op = new RootUniformOperator();
        op.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 1.0);

        Randomizer.setSeed(11);
        double firstMove = op.proposal();
        assertNotEquals(Double.NEGATIVE_INFINITY, firstMove, 0.0);

        // now eligible only in the reverse direction (right has the mutation, left is empty)
        double secondMove = op.proposal();
        assertNotEquals("expected the reverse move to also be eligible after the first flip",
                Double.NEGATIVE_INFINITY, secondMove, 0.0);

        assertEquals("root state should be restored to its original value", A, store.getRootState(0));
        assertEquals("mutation should be back on the left branch", 1, store.getMutationCount(leftId));
        assertEquals("right branch should be empty again", 0, store.getMutationCount(rightId));
        assertEquals(A, store.getStateAtTime(rightId, 0, 1.0));
        assertEquals(C, store.getStateAtTime(leftId, 0, 1.0));
    }

    @Test
    public void noEligibleSiteReturnsNegativeInfinity() {
        Alignment data = twoTaxonAlignment();
        TreeParser tree = twoTaxonTree(data);

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);
        // fully constant alignment, no mutations added -- nothing is eligible

        EmatLikelihood likelihood = ematLikelihood(data, tree, store);
        RootUniformOperator op = new RootUniformOperator();
        op.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 1.0);

        double logHastings = op.proposal();
        assertEquals(Double.NEGATIVE_INFINITY, logHastings, 0.0);
    }
}
