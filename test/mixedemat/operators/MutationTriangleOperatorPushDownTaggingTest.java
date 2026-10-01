package mixedemat.operators;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotEquals;

import java.lang.reflect.Method;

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
 * Regression test for a stranding bug in {@link MutationTriangleOperator#pushMutationDown}: unlike
 * its sibling {@code pushMutationUp} (which correctly tags any round trip its own insertions form,
 * via {@link MutationMoveController#tagIfFormsRoundTrip}), {@code pushMutationDown}'s merged
 * mutation was never checked for pairing at all. Worse, even after adding that check, the shared
 * {@code tagIfFormsRoundTrip} helper only searched FORWARD in time for a reversing neighbor -- but
 * {@code pushMutationDown} places its merged mutation chronologically AFTER whatever already exists
 * on the parent branch, so the reversing neighbor sits BEFORE it. Both gaps left the resulting
 * round trip permanently untagged and hence invisible to
 * {@code MutationClassOperator}/{@code MutationBranchOperator}'s pair-discovery (which only finds
 * {@code pairPartner}-tagged pairs) -- confirmed via a live histogram diagnostic showing a chain
 * that reached S=2 during burn-in never revisited S=0 for the entire remainder of a 4,000,000
 * iteration run. See {@code mutationstore_changed_since_last_store_default_false_corruption_bug}'s
 * sibling investigation in memory for the full trace.
 */
public class MutationTriangleOperatorPushDownTaggingTest {
    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment here is padded with an all-A, all-C, all-G and all-T column. Nothing in this
     * class asserts a likelihood value, so the padding only has to exist.
     */
    private static final String PAD = "ACGT";


    private static final byte A = 0;
    private static final byte C = 1;

    @Test
    public void mergedMutationGetsTaggedAsRoundTripPair() throws Exception {
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("Taxon1", "A" + PAD),
                "sequence", new Sequence("Taxon2", "A" + PAD),
                "sequence", new Sequence("Taxon3", "A" + PAD),
                "sequence", new Sequence("Taxon4", "A" + PAD),
                "dataType", "nucleotide");

        TreeParser tree = new TreeParser();
        tree.initByName(
                "taxa", data,
                "newick", "(((Taxon1:1.0,Taxon2:1.0):1.0,Taxon3:1.0):1.0,Taxon4:1.0);",
                "IsLabelledNewick", true,
                "adjustTipHeights", false);

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);

        int i12Id = -1, taxon1Id = -1, taxon2Id = -1;
        for (Node n : tree.getInternalNodes()) {
            if (n.getChildCount() == 2 && n.getChild(0).isLeaf() && n.getChild(1).isLeaf()) {
                i12Id = n.getNr();
            }
        }
        for (Node n : tree.getExternalNodes()) {
            if (n.getID().equals("Taxon1")) taxon1Id = n.getNr();
            if (n.getID().equals("Taxon2")) taxon2Id = n.getNr();
        }

        // i12 already carries a mutation EARLY on its branch; Taxon1/Taxon2 each carry a matching
        // reversing mutation that pushMutationDown should merge onto i12, chronologically AFTER
        // the existing one -- exactly the ordering that exposed the missing-tag bug
        store.addMutationToNode(i12Id, 0, A, C, 0.2);
        store.addMutationToNode(taxon1Id, 0, C, A, 0.3);
        store.addMutationToNode(taxon2Id, 0, C, A, 0.3);

        MutationTriangleOperator op = new MutationTriangleOperator();
        op.initByName("tree", tree, "mutationStore", store, "weight", 1.0,
                "likelihood", unknownBranchLikelihood(data, tree, store));

        Method pushDown = MutationTriangleOperator.class.getDeclaredMethod("pushMutationDown", double.class);
        pushDown.setAccessible(true);

        // pushMutationDown first draws a random site out of all sites (here 5, including the
        // padding columns), and a draw that lands on a site with no candidates returns
        // -Infinity without changing anything, so retry until it lands on site 0
        Randomizer.setSeed(1);
        double logHastings = Double.NEGATIVE_INFINITY;
        for (int attempt = 0; attempt < 200 && Double.isInfinite(logHastings); attempt++) {
            logHastings = (double) pushDown.invoke(op, 0.5);
        }
        assertNotEquals("expected the merge to be a valid move with a matching sister pair present",
                Double.NEGATIVE_INFINITY, logHastings, 0.0);

        assertEquals("Taxon1's mutation should have been merged away", 0, store.getMutationCount(taxon1Id));
        assertEquals("Taxon2's mutation should have been merged away", 0, store.getMutationCount(taxon2Id));
        assertEquals("i12 should now hold both the original and merged mutation", 2, store.getMutationCount(i12Id));

        // the two mutations now on i12 form a genuine round trip (A->C then C->A) -- they must be
        // tagged as a pair, or MutationClassOperator/MutationBranchOperator can never discover and
        // remove them, permanently stranding this site above its true baseline mutation count
        int partner0 = store.getPairPartner(i12Id, 0);
        int partner1 = store.getPairPartner(i12Id, 1);
        assertNotEquals("the two round-trip mutations on i12 must be tagged as a pair", -1, partner0);
        assertEquals(1, partner0);
        assertEquals(0, partner1);
    }

    /**
     * The mutation operators consult the likelihood to avoid placing mutations on branches
     * where the site is unknown, so one has to exist even where the test does not assert on
     * any particular log likelihood value. A real MCMC run always evaluates the full posterior
     * (building EmatLikelihood's lazy per-call caches, e.g. rootToLeafPath) before the first
     * operator proposal, so calculateLogP() is called once here too, matching that ordering --
     * pushMutationDown now calls likelihood.enteringStateFor(), which needs it.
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
        likelihood.calculateLogP();
        return likelihood;
    }
}
