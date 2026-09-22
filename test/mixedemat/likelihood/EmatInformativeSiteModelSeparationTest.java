package mixedemat.likelihood;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.util.Arrays;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.likelihood.TreeLikelihood;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.JukesCantor;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.mutations.MutationStore;

/**
 * Regression test for the shared-{@code SiteModel} buffer-invalidation bug found in this
 * project's {@code test.xml}: {@code informativeLikelihood} (a plain core {@code TreeLikelihood})
 * and {@code EmatLikelihood} used to reference the SAME {@code SiteModel} object. Each locks in
 * assumptions about that object's shape once, at its own {@code initAndValidate()}:
 * {@code EmatLikelihood} always wants {@code hasPropInvariantCategory=true} (a reserved rate-0
 * category, 5 total slots for {@code gammaCategoryCount=4}); a plain {@code TreeLikelihood}
 * falling back to the Java {@code BeerLikelihoodCore} (BEAGLE unavailable, or failing for that
 * specific instance) sets {@code false} and permanently sizes its {@code likelihoodCore} buffers
 * for 4 categories. Since {@code EmatLikelihood} is declared (and constructed) after
 * {@code informativeLikelihood} in {@code test.xml}, its init flips the shared object's category
 * count from 4 back to 5 -- but {@code TreeLikelihood.calculateLogP()} reads
 * {@code m_siteModel.getCategoryCount()} live (not the value it initialized its core with), so it
 * tries to write a 5th transition matrix into a buffer sized for 4, throwing
 * {@code ArrayIndexOutOfBoundsException} in {@code BeerLikelihoodCore.setNodeMatrix} (confirmed
 * directly in this session; the equivalent also reproduces natively in
 * {@code BeagleTreeLikelihood.calculateLogP()} when BEAGLE is used instead).
 *
 * <p>The fix: give {@code informativeLikelihood} its own dedicated {@code SiteModel} instance in
 * {@code test.xml}, sharing the same {@code substModel}/{@code gammaShape}/
 * {@code proportionInvariant} parameters as {@code EmatLikelihood}'s {@code siteModel} but never
 * touched by {@code EmatLikelihood}'s {@code initAndValidate()}. These tests confirm (1) the old,
 * shared-object arrangement really does throw, (2) the fixed, separate-object arrangement doesn't,
 * and (3) the separate objects still compute numerically identical rate categories, so the fix
 * changes nothing about the statistical model -- only which object owns the bookkeeping.
 */
public class EmatInformativeSiteModelSeparationTest {

    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment is padded with an all-A, all-C, all-G and all-T column. They are ordinary
     * observed constant sites, so each expected value carries their contribution.
     */
    private static final String PAD = "ACGT";


    private static final double DELTA = 1e-12;

    @Test
    public void sharedSiteModelBetweenInformativeAndEmatLikelihoodThrows() throws Exception {
        JukesCantor jc = newJC();
        SiteModel sharedSiteModel = newPlusIPlusGSiteModel(jc, 0.1, 4, 0.5);

        Alignment data = twoTaxonConstantAlignment();
        TreeParser tree = newTree(data);

        // informativeLikelihood equivalent, constructed FIRST (as in test.xml), referencing the
        // SAME SiteModel EmatLikelihood will use.
        TreeLikelihood informativeLikelihood = new TreeLikelihood();
        informativeLikelihood.initByName("data", data, "tree", tree, "siteModel", sharedSiteModel);

        // uninformativeLikelihood equivalent, constructed SECOND, sharing the same SiteModel --
        // its initAndValidate() flips hasPropInvariantCategory back to true/categoryCount to 5,
        // invalidating informativeLikelihood's already-initialized likelihoodCore buffers.
        newEmatLikelihood(data, tree, sharedSiteModel, jc);

        boolean threw = false;
        try {
            informativeLikelihood.calculateLogP();
        } catch (ArrayIndexOutOfBoundsException expected) {
            threw = true;
        }
        assertTrue("sharing one SiteModel between informativeLikelihood and EmatLikelihood is "
                + "expected to corrupt informativeLikelihood's likelihoodCore buffer sizing -- if "
                + "this now passes without throwing, either beast2's TreeLikelihood/SiteModel "
                + "changed underlying behavior, or this project's EmatLikelihood no longer forces "
                + "hasPropInvariantCategory=true after informativeLikelihood initializes; either "
                + "way, re-check whether the separate informativeSiteModel in test.xml is still "
                + "necessary.", threw);
    }

    @Test
    public void dedicatedSiteModelBetweenInformativeAndEmatLikelihoodDoesNotThrow() throws Exception {
        JukesCantor jc = newJC();
        RealParameter shape = new RealParameter("0.5");
        RealParameter pInvar = new RealParameter("0.1");

        SiteModel sharedSiteModel = new SiteModel();
        sharedSiteModel.initByName("substModel", jc, "gammaCategoryCount", 4,
                "shape", shape, "proportionInvariant", pInvar);

        // the fix: informativeLikelihood gets its OWN SiteModel object, sharing the same
        // underlying shape/pInvar RealParameters but never touched by EmatLikelihood's init.
        SiteModel informativeSiteModel = new SiteModel();
        informativeSiteModel.initByName("substModel", jc, "gammaCategoryCount", 4,
                "shape", shape, "proportionInvariant", pInvar);

        Alignment data = twoTaxonConstantAlignment();
        TreeParser tree = newTree(data);

        TreeLikelihood informativeLikelihood = new TreeLikelihood();
        informativeLikelihood.initByName("data", data, "tree", tree, "siteModel", informativeSiteModel);

        newEmatLikelihood(data, tree, sharedSiteModel, jc);

        // must not throw, and must be callable repeatedly (confirms no latent state corruption)
        double logP1 = informativeLikelihood.calculateLogP();
        double logP2 = informativeLikelihood.calculateLogP();
        assertEquals(logP1, logP2, DELTA);
        assertFalse("informativeLikelihood's logP should be finite", Double.isNaN(logP1) || Double.isInfinite(logP1));
    }

    @Test
    public void dedicatedInformativeSiteModelMatchesSharedSiteModelsGammaCategories() throws Exception {
        JukesCantor jc = newJC();
        RealParameter shape = new RealParameter("0.5");
        RealParameter pInvar = new RealParameter("0.1");

        SiteModel sharedSiteModel = new SiteModel();
        sharedSiteModel.initByName("substModel", jc, "gammaCategoryCount", 4,
                "shape", shape, "proportionInvariant", pInvar);
        // force EmatLikelihood's convention (reserved invariant slot) on the shared one, exactly
        // as EmatLikelihood.initAndValidate() does.
        sharedSiteModel.setPropInvariantIsCategory(true);

        SiteModel informativeSiteModel = new SiteModel();
        informativeSiteModel.initByName("substModel", jc, "gammaCategoryCount", 4,
                "shape", shape, "proportionInvariant", pInvar);
        // core's own convention, as plain TreeLikelihood.initAndValidate() sets it.
        informativeSiteModel.setPropInvariantIsCategory(false);

        double[] sharedRates = sharedSiteModel.getCategoryRates(null);
        double[] sharedProportions = sharedSiteModel.getCategoryProportions(null);
        double[] infoRates = informativeSiteModel.getCategoryRates(null);
        double[] infoProportions = informativeSiteModel.getCategoryProportions(null);

        assertEquals("shared SiteModel should have 1 reserved invariant slot + 4 gamma bins",
                5, sharedRates.length);
        assertEquals("dedicated informativeSiteModel should have 4 gamma-only bins",
                4, infoRates.length);

        assertEquals(0.0, sharedRates[0], DELTA);
        assertEquals(0.1, sharedProportions[0], DELTA);

        // the 4 real gamma rates/proportions must be numerically identical between the two
        // SiteModel objects -- this is what "informative and uninformative use the same rate
        // categories" actually means once pInvar is represented two different ways.
        for (int i = 0; i < infoRates.length; i++) {
            assertEquals("gamma rate " + i + " should match between the two SiteModels",
                    sharedRates[i + 1], infoRates[i], DELTA);
            assertEquals("gamma proportion " + i + " should match between the two SiteModels",
                    sharedProportions[i + 1], infoProportions[i], DELTA);
        }

        assertEquals(1.0, Arrays.stream(sharedProportions).sum(), DELTA);
        assertEquals(0.9, Arrays.stream(infoProportions).sum(), DELTA);
    }

    // ---- helpers ----------------------------------------------------------------------------

    private static JukesCantor newJC() throws Exception {
        JukesCantor jc = new JukesCantor();
        jc.initByName();
        return jc;
    }

    private static SiteModel newPlusIPlusGSiteModel(JukesCantor jc, double pInvarValue,
            int gammaCategoryCount, double shapeValue) {
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", jc, "gammaCategoryCount", gammaCategoryCount,
                "shape", new RealParameter(Double.toString(shapeValue)),
                "proportionInvariant", new RealParameter(Double.toString(pInvarValue)));
        return siteModel;
    }

    private static Alignment twoTaxonConstantAlignment() {
        Sequence s1 = new Sequence("A", "AAAA" + PAD);
        Sequence s2 = new Sequence("B", "AAAA" + PAD);
        Alignment data = new Alignment();
        data.initByName("sequence", s1, "sequence", s2, "dataType", "nucleotide");
        return data;
    }

    private static TreeParser newTree(Alignment data) {
        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", "(A:1.0,B:1.0):0.0;", "IsLabelledNewick", true);
        return tree;
    }

    private static EmatLikelihood newEmatLikelihood(Alignment data, TreeParser tree,
            SiteModel siteModel, JukesCantor jc) {
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", data);

        EmatLikelihood emat = new EmatLikelihood();
        emat.initByName(
                "data", data,
                "tree", tree,
                "siteModel", siteModel,
                "branchRateModel", clock,
                "mutationStore", mutationStore,
                "substitutionModel", jc);
        return emat;
    }
}
