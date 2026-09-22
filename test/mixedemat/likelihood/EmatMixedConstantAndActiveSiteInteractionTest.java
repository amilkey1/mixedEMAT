package mixedemat.likelihood;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.JukesCantor;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.mutations.MutationStore;

import static org.junit.Assert.assertEquals;

/**
 * Diagnostic (not asserting a specific fix, just measuring): does {@link EmatLikelihood}
 * running a CONSTANT site (via {@code computeConstantLogP}) and an ACTIVE/mutation site
 * (via {@code computeLogPForMutations}/{@code traverse}) in the SAME {@code calculateLogP()}
 * call give the same total as running each site through its own separate, single-site
 * EmatLikelihood instance and adding the two logPs?
 *
 * <p>Per CLAUDE.md: "the constant-site path (computeConstantLogP) running alongside the
 * active-site path in the same call" is not directly covered by the existing round-trip /
 * multi-site mutation tests, which either use all-active or all-constant sites. This test
 * isolates exactly that combination to check for cross-contamination between the two code
 * paths within one likelihood evaluation (e.g. shared state indexed incorrectly, the
 * `logP` field being reused as an accumulator, cached classification arrays interacting).
 */
public class EmatMixedConstantAndActiveSiteInteractionTest {

    /**
     * What one copy of the padding contributes on the two-tip tree: four constant, fully
     * observed sites under JC69, each log(1/4) - exitRate * treeLength with exitRate 1.
     */
    private double paddingOnlyLogP(double branchLength) {
        return PAD.length() * (Math.log(0.25) - 1.0 * 2.0 * branchLength);
    }

    @Test
    public void combinedCallMatchesSumOfSeparateCalls() {
        byte A = 0;
        byte C = 1;
        double l = 0.1; // branch length, each of two tips

        // ---- combined: one EmatLikelihood, one alignment with BOTH a constant site (0)
        // ---- and an active/derived site (1) ----
        Alignment combinedData = alignment(state(A) + state(A), state(A) + state(C));
        TreeParser combinedTree = tree(combinedData, "(t1:" + l + ",t2:" + l + "):0.0");
        JukesCantor jc1 = jc();
        SiteModel combinedSiteModel = siteModel(jc1);
        MutationStore combinedStore = new MutationStore();
        combinedStore.initByName("tree", combinedTree, "data", combinedData);

        EmatLikelihood combined = new EmatLikelihood();
        combined.initByName(
                "data", combinedData,
                "tree", combinedTree,
                "siteModel", combinedSiteModel,
                "branchRateModel", clock(),
                "mutationStore", combinedStore,
                "substitutionModel", jc1);
        // site 0: constant AA, zero mutations
        clearMutations(combinedStore, leafNodeId(combinedTree, "t1"));
        clearMutations(combinedStore, leafNodeId(combinedTree, "t2"));
        combinedStore.setRootState(0, A);
        // site 1: derived AC, one mutation on t2's branch
        combinedStore.setRootState(1, A);
        combinedStore.addMutationToNode(leafNodeId(combinedTree, "t2"), 1, A, C, 0.5);

        double combinedLogP = combined.calculateLogP();

        // ---- separate call #1: EmatLikelihood over JUST the constant site, constantSites=true
        // ---- (mirrors EmatConstantSiteBranchLengthScalingTest's setup) ----
        Alignment constantData = alignment(state(A), state(A));
        TreeParser constantTree = tree(constantData, "(t1:" + l + ",t2:" + l + "):0.0");
        JukesCantor jc2 = jc();
        MutationStore constantStore = new MutationStore();
        constantStore.initByName("tree", constantTree, "data", constantData);
        EmatLikelihood constantOnly = new EmatLikelihood();
        constantOnly.initByName(
                "data", constantData,
                "tree", constantTree,
                "siteModel", siteModel(jc2),
                "branchRateModel", clock(),
                "mutationStore", constantStore,
                "substitutionModel", jc2,
                "constantSites", true);
        clearMutations(constantStore, leafNodeId(constantTree, "t1"));
        clearMutations(constantStore, leafNodeId(constantTree, "t2"));
        constantStore.setRootState(0, A);
        double constantOnlyLogP = constantOnly.calculateLogP();

        // ---- separate call #2: EmatLikelihood over JUST the derived site, constantSites=false
        // ---- (mirrors EmatDerivedSiteBranchLengthScalingTest's setup) ----
        Alignment activeData = alignment(state(A), state(C));
        TreeParser activeTree = tree(activeData, "(t1:" + l + ",t2:" + l + "):0.0");
        JukesCantor jc3 = jc();
        MutationStore activeStore = new MutationStore();
        activeStore.initByName("tree", activeTree, "data", activeData);
        EmatLikelihood activeOnly = new EmatLikelihood();
        activeOnly.initByName(
                "data", activeData,
                "tree", activeTree,
                "siteModel", siteModel(jc3),
                "branchRateModel", clock(),
                "mutationStore", activeStore,
                "substitutionModel", jc3);
        clearMutations(activeStore, leafNodeId(activeTree, "t1"));
        clearMutations(activeStore, leafNodeId(activeTree, "t2"));
        activeStore.setRootState(0, A);
        activeStore.addMutationToNode(leafNodeId(activeTree, "t2"), 0, A, C, 0.5);
        double activeOnlyLogP = activeOnly.calculateLogP();

        // each of the three alignments carries its own copy of the padding, so the two
        // separate calls hold it twice while the combined call holds it once
        double paddingOnlyLogP = paddingOnlyLogP(l);
        double separateSum = constantOnlyLogP + activeOnlyLogP - paddingOnlyLogP;

        System.out.println("combinedLogP=" + combinedLogP);
        System.out.println("constantOnlyLogP=" + constantOnlyLogP);
        System.out.println("activeOnlyLogP=" + activeOnlyLogP);
        System.out.println("separateSum=" + separateSum);
        System.out.println("difference (combined - separateSum)=" + (combinedLogP - separateSum));

        assertEquals(separateSum, combinedLogP, 1e-9);
    }

    // ---- helpers (mirroring EmatConstantSiteBranchLengthScalingTest's helpers) ------------------

    private JukesCantor jc() {
        JukesCantor jc = new JukesCantor();
        jc.initAndValidate();
        return jc;
    }

    private SiteModel siteModel(JukesCantor jc) {
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", jc);
        return siteModel;
    }

    private StrictClockModel clock() {
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));
        return clock;
    }

    private void clearMutations(MutationStore store, int nodeId) {
        for (int i = store.getMutationCount(nodeId) - 1; i >= 0; i--) {
            store.removeMutation(nodeId, i);
        }
    }

    private int leafNodeId(TreeParser tree, String taxon) {
        for (Node leaf : tree.getExternalNodes()) {
            if (leaf.getID().equals(taxon)) {
                return leaf.getNr();
            }
        }
        throw new IllegalArgumentException("no leaf named " + taxon);
    }

    private String state(byte code) {
        return "ACGT".substring(code, code + 1);
    }

    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment is padded with an all-A, all-C, all-G and all-T column. They are ordinary
     * observed constant sites, so each expected value carries their contribution.
     */
    private static final String PAD = "ACGT";

    private Alignment alignment(String s1, String s2) {
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("t1", s1 + PAD),
                "sequence", new Sequence("t2", s2 + PAD),
                "dataType", "nucleotide");
        return data;
    }

    private TreeParser tree(Alignment data, String newick) {
        TreeParser tree = new TreeParser();
        tree.initByName(
                "taxa", data,
                "newick", newick,
                "IsLabelledNewick", true,
                "adjustTipHeights", false);
        return tree;
    }
}
