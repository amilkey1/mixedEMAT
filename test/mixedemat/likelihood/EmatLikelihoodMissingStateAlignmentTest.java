package mixedemat.likelihood;

import static org.junit.Assert.assertFalse;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.JukesCantor;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.mutations.MutationStore;

/**
 * Regression guard: EmatLikelihood.initCore() must not require every one of the four nucleotide
 * states to appear somewhere in the alignment. It used to throw IllegalArgumentException
 * ("... has no fully known constant pattern for state N ...") whenever any state was entirely
 * absent, forcing callers to pad alignments with synthetic all-A/all-C/all-G/all-T columns just to
 * satisfy an internal bookkeeping requirement -- not a real biological or algorithmic necessity.
 * Fixed by synthesizing an inert, zero-weight placeholder pattern for any missing state instead of
 * failing. Nothing in the rest of the suite previously exercised an alignment missing a state at
 * all, which is why this went unnoticed until TriangleUnknownChildAsymmetryReproTest and
 * MutationOperatorHastingsBalanceUnknownDataTest (both using only state A plus missing data) hit
 * it directly.
 */
public class EmatLikelihoodMissingStateAlignmentTest {

    @Test
    public void initCoreAcceptsAnAlignmentMissingThreeOfFourStates() {
        // only state A (and missing data) anywhere in this alignment -- C, G, T never appear
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("Taxon1", "NA"),
                "sequence", new Sequence("Taxon2", "AA"),
                "sequence", new Sequence("Taxon3", "AA"),
                "dataType", "nucleotide");

        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", "((Taxon1:1.0,Taxon2:1.0):1.0,Taxon3:1.0);",
                "IsLabelledNewick", true, "adjustTipHeights", false);

        JukesCantor jc = new JukesCantor();
        jc.initByName();
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", jc);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", data);

        // must not throw IllegalArgumentException("... has no fully known constant pattern ...")
        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName("data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", mutationStore,
                "substitutionModel", jc, "constantSites", false);

        double logP = likelihood.calculateLogP();
        assertFalse("calculateLogP() should return a finite value for a consistent history even "
                        + "though the alignment never uses state C, G, or T: got " + logP,
                Double.isInfinite(logP) || Double.isNaN(logP));
    }

    @Test
    public void initCoreAcceptsAnAlignmentMissingTwoOfFourStates() {
        // states A and G only -- C and T never appear
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("Taxon1", "AG"),
                "sequence", new Sequence("Taxon2", "AG"),
                "sequence", new Sequence("Taxon3", "GG"),
                "dataType", "nucleotide");

        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", "((Taxon1:1.0,Taxon2:1.0):1.0,Taxon3:1.0);",
                "IsLabelledNewick", true, "adjustTipHeights", false);

        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", new RealParameter("0.25 0.25 0.25 0.25"));
        beast.base.evolution.substitutionmodel.HKY hky = new beast.base.evolution.substitutionmodel.HKY();
        hky.initByName("kappa", new RealParameter("2.0"), "frequencies", freqs);
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", hky);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", data);

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName("data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", mutationStore,
                "substitutionModel", hky, "constantSites", false);

        double logP = likelihood.calculateLogP();
        assertFalse("calculateLogP() should return a finite value even though the alignment never "
                        + "uses state C or T: got " + logP,
                Double.isInfinite(logP) || Double.isNaN(logP));
    }
}
