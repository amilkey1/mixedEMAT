package mixedemat.operators;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotEquals;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.HKY;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;
import mixedemat.likelihood.EmatLikelihood;
import mixedemat.mutations.MutationStore;

/**
 * Regression test for the "dual-eligible site" Hastings-ratio bug in
 * {@link RootUniformOperator#proposal()}: when BOTH of root's children independently carry a
 * mutation whose {@code fromState} matches the current root state, the site contributes 2 entries
 * to the eligible-candidate pool before the move, but only 1 after (the vacated child becomes
 * ineligible, the receiving child stays eligible). The buggy version reused the pre-move eligible
 * count for both the forward and backward proposal densities, silently assuming they always cancel
 * -- which is false here. See {@code root_uniform_operator_dual_eligible_hastings_bug} in memory.
 *
 * <p>Setup: root state A, left child has a single A-&gt;C mutation at fractional time 0.3, right
 * child has a single A-&gt;G mutation at fractional time 0.7. Both directions are eligible
 * (verified directly below), so whichever candidate {@code proposal()} happens to choose, the
 * correct log-Hastings-ratio is {@code log(2) + log(gapEndBeforeMove)} -- the {@code log(2)} term
 * is exactly the correction the bug was missing (the unfixed code would have returned just
 * {@code log(gapEndBeforeMove)}, off by {@code log(2)}).
 */
public class RootUniformOperatorDualEligibleTest {

    private static final byte A = 0;
    private static final byte C = 1;
    private static final byte G = 2;

    private static final double T_LEFT = 0.3;  // A->C mutation time on left branch
    private static final double T_RIGHT = 0.7; // A->G mutation time on right branch

    private Alignment twoTaxonAlignment() {
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("TaxonA", "A"),
                "sequence", new Sequence("TaxonB", "A"),
                "dataType", "nucleotide");
        return data;
    }

    private beast.base.evolution.tree.TreeParser twoTaxonTree(Alignment data) {
        beast.base.evolution.tree.TreeParser tree = new beast.base.evolution.tree.TreeParser();
        tree.initByName(
                "taxa", data,
                "newick", "(TaxonA:1.0,TaxonB:1.0);",
                "IsLabelledNewick", true,
                "adjustTipHeights", false);
        return tree;
    }

    // minimal EmatLikelihood, only needed so the operator has something to wire its new
    // required "likelihood" input to (used for the unknown-branch guard); this alignment has no
    // missing data, so the guard is a no-op here and doesn't affect the exact Hastings-ratio
    // values this test asserts
    private EmatLikelihood ematLikelihood(Alignment data, beast.base.evolution.tree.TreeParser tree, MutationStore store) {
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
    public void bothChildrenSimultaneouslyEligible() {
        Alignment data = twoTaxonAlignment();
        beast.base.evolution.tree.TreeParser tree = twoTaxonTree(data);

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);

        int leftId = tree.getRoot().getLeft().getNr();
        int rightId = tree.getRoot().getRight().getNr();

        store.addMutationToNode(leftId, 0, A, C, T_LEFT);
        store.addMutationToNode(rightId, 0, A, G, T_RIGHT);

        // sanity check on the setup: this is the dual-eligible configuration the bug depends on
        assertTrue("left should be flip-eligible before the move",
                MutationMoveController.isEligibleForUniformRoot(store, leftId, rightId, 0));
        assertTrue("right should be flip-eligible before the move",
                MutationMoveController.isEligibleForUniformRoot(store, rightId, leftId, 0));

        int mutationCountBefore = store.getMutationCountAtSite(0);
        assertEquals(2, mutationCountBefore);

        EmatLikelihood likelihood = ematLikelihood(data, tree, store);
        RootUniformOperator op = new RootUniformOperator();
        op.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 1.0);

        Randomizer.setSeed(42);
        double logHastings = op.proposal();
        assertNotEquals(Double.NEGATIVE_INFINITY, logHastings, 0.0);

        // total mutation count for the site must be unchanged -- this is a fixed-count relocation
        assertEquals(mutationCountBefore, store.getMutationCountAtSite(0));

        boolean leftWasFlipped = store.getMutationCount(leftId) == 0;
        boolean rightWasFlipped = store.getMutationCount(rightId) == 0;
        assertTrue("exactly one child should have been emptied out by the move",
                leftWasFlipped ^ rightWasFlipped);

        // the vacated child is no longer eligible; the receiving child (now holding the earliest,
        // root-matching mutation) is still eligible -- this collapse from 2 eligible entries to 1
        // is exactly what the fix's nEligibleAfter delta must capture
        if (leftWasFlipped) {
            assertFalse("vacated left child should no longer be flip-eligible",
                    MutationMoveController.isEligibleForUniformRoot(store, leftId, rightId, 0));
            assertTrue("receiving right child should still be flip-eligible",
                    MutationMoveController.isEligibleForUniformRoot(store, rightId, leftId, 0));
            assertEquals("root state should be the relocated mutation's end state", C, store.getRootState(0));

            double expectedRatio = Math.log(2.0) + Math.log(T_RIGHT);
            assertEquals("Hastings ratio must include the log(2) eligible-count correction "
                            + "for this dual-eligible site (gapEnd = T_RIGHT before the move)",
                    expectedRatio, logHastings, 1e-9);
        } else {
            assertFalse("vacated right child should no longer be flip-eligible",
                    MutationMoveController.isEligibleForUniformRoot(store, rightId, leftId, 0));
            assertTrue("receiving left child should still be flip-eligible",
                    MutationMoveController.isEligibleForUniformRoot(store, leftId, rightId, 0));
            assertEquals("root state should be the relocated mutation's end state", G, store.getRootState(0));

            double expectedRatio = Math.log(2.0) + Math.log(T_LEFT);
            assertEquals("Hastings ratio must include the log(2) eligible-count correction "
                            + "for this dual-eligible site (gapEnd = T_LEFT before the move)",
                    expectedRatio, logHastings, 1e-9);
        }
    }
}
