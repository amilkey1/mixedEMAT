package mixedemat.mutations;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.HKY;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.likelihood.EmatLikelihood;

/**
 * TEMPORARY DIAGNOSTIC: manually places a hand-constructed round trip (G-&gt;A-&gt;G) directly onto
 * one leaf branch of the constant-site scenario (bypassing {@code MutationClassOperator} entirely)
 * to determine whether {@code EmatLikelihood} itself mishandles two mutations on one branch/site.
 */
public class ConstantSiteRoundTripDirectDiagnosticTest {
    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment here is padded with an all-A, all-C, all-G and all-T column. Nothing in this
     * class asserts a likelihood value, so the padding only has to exist.
     */
    private static final String PAD = "ACGT";


    @Test
    public void manualRoundTripOnLeafBranch() {
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter("2.0"),
                "frequencies", frequencies("0.25 0.25 0.25 0.25"));

        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("Taxon1", "G" + PAD),
                "sequence", new Sequence("Taxon2", "G" + PAD),
                "sequence", new Sequence("Taxon3", "G" + PAD),
                "sequence", new Sequence("Taxon4", "G" + PAD),
                "dataType", "nucleotide");

        TreeParser tree = new TreeParser();
        tree.initByName(
                "taxa", data,
                "newick", "(((Taxon1:0.1,Taxon2:0.1):0.1,Taxon3:0.1):0.1,Taxon4:0.1);",
                "IsLabelledNewick", true,
                "adjustTipHeights", false);

        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", hky);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", store,
                "substitutionModel", hky, "constantSites", false);

        double baseline = likelihood.calculateLogP();
        System.out.println("baseline logP (S=0) = " + baseline);

        int taxon1Id = -1;
        for (beast.base.evolution.tree.Node leaf : tree.getExternalNodes()) {
            if (leaf.getID().equals("Taxon1")) {
                taxon1Id = leaf.getNr();
            }
        }
        System.out.println("Taxon1 nodeId = " + taxon1Id);

        byte G = 2; // A=0 C=1 G=2 T=3 per standard nucleotide dataType ordering (verify below)
        byte A = 0;
        System.out.println("rootState(0) = " + store.getRootState(0));

        // manual round trip: G at t=0 -> A at fractional time 0.3 -> G at fractional time 0.7
        store.addMutationToNode(taxon1Id, 0, store.getRootState(0), A, 0.3);
        store.addMutationToNode(taxon1Id, 0, A, store.getRootState(0), 0.7);
        store.tagAsPair(taxon1Id, 0, 1);

        System.out.println("mutationCountAtSite(0) after manual insert = " + store.getMutationCountAtSite(0));
        System.out.println("getStateAtTime(taxon1, 0, 1.0) [tip end state] = "
                + store.getStateAtTime(taxon1Id, 0, 1.0));

        double afterLogP = likelihood.calculateLogP();
        System.out.println("logP after manual round trip = " + afterLogP);
    }

    private Frequencies frequencies(String values) {
        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", new RealParameter(values));
        return freqs;
    }
}
