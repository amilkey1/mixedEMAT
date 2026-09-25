package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.GTR;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.alignment.ParsimonyFilteredAlignment;
import mixedemat.likelihood.EmatLikelihood;

/**
 * Diagnostic for the live MPOX runaway-tree-growth report, at REALISTIC scale: unlike
 * EmatLikelihoodBranchLengthScalingDiagnosticTest (which used only 1-2 active sites), this uses
 * the real 16-taxon/5000-site alignment from my-tests/simulation/test.xml, whose natural sequence
 * diversity causes MutationStore.initializeMutations() to auto-seed mutations across MANY sites
 * simultaneously (dozens to ~100+, similar order of magnitude to the real MPOX run's 70-150+
 * totalMutations) -- directly testing whether computeLogPForMutations/WithGamma's AGGREGATE
 * behavior across many co-active sites decreases properly as branch lengths scale up, or whether
 * something about many-sites-at-once changes the picture from the earlier few-site test.
 */
public class EmatLikelihoodManyActiveSitesScalingDiagnosticTest {

    private static final String REAL_NEWICK =
            "((((Taxon1:0.004628539360344806,Taxon2:0.004628539360344806)16:0.007334366746196829,"
            + "(Taxon3:0.005389818929668076,Taxon4:0.005389818929668076)17:0.006573087176873559)"
            + "18:0.0044754448044079485,((Taxon5:0.0050622505821475376,Taxon6:0.0050622505821475376)"
            + "19:0.0045377580548451955,(Taxon7:0.007312638613993396,Taxon8:0.007312638613993396)"
            + "20:0.002287370022999337)21:0.006838342273956851)22:0.008016572101320427,"
            + "(((Taxon9:0.004654788691198761,Taxon10:0.004654788691198761)23:0.004328284825664792,"
            + "(Taxon11:0.004318487490188351,Taxon12:0.004318487490188351)24:0.004664586026675202)"
            + "25:0.005968674912369701,((Taxon13:0.005415942610688841,Taxon14:0.005415942610688841)"
            + "26:0.005050130070345163,(Taxon15:0.005672383042858345,Taxon16:0.005672383042858345)"
            + "27:0.0047936896381756584)28:0.0044856757481992506)29:0.009503174583036757)30:0.0";

    @Test
    public void logPMustDecreaseWithManyActiveSitesSimultaneously() throws Exception {
        String[][] taxaAndSequences = parseAlignmentFromXml("my-tests/simulation/test.xml");

        RealParameter rateAC = new RealParameter("1.0");
        RealParameter rateAG = new RealParameter("4.0");
        RealParameter rateAT = new RealParameter("1.0");
        RealParameter rateCG = new RealParameter("1.0");
        RealParameter rateGT = new RealParameter("4.0");
        RealParameter rateCT = new RealParameter("1.0");
        RealParameter freqParameter = new RealParameter("0.25 0.25 0.25 0.25");

        GTR gtr = new GTR();
        gtr.initByName(
                "rateAC", rateAC, "rateAG", rateAG, "rateAT", rateAT,
                "rateCG", rateCG, "rateGT", rateGT, "rateCT", rateCT,
                "frequencies", frequencies(freqParameter));

        Alignment fullAlignment = alignment(taxaAndSequences);

        // build once at the natural (unscaled) branch lengths to capture the mutation history
        // MutationStore.initializeMutations() auto-seeds -- this project's own docs note that
        // initialization can place mutations on branches somewhat non-deterministically for some
        // site classes, so this history is captured ONCE and REPLAYED identically onto each fresh
        // MutationStore below, rather than re-running initializeMutations() fresh at every scale
        // and risking a different mutation count/placement (and hence a non-comparable logP) each
        // time.
        List<int[]> capturedMutations = new ArrayList<>(); // {nodeId, site, from, to}
        List<Double> capturedTimes = new ArrayList<>();
        {
            TreeParser captureTree = tree(fullAlignment, REAL_NEWICK);
            ParsimonyFilteredAlignment captureData = new ParsimonyFilteredAlignment();
            captureData.initByName(
                    "alignment", fullAlignment,
                    "keepInformative", false,
                    "keepConstant", false,
                    "includeConstantSites", true);
            MutationStore captureStore = new MutationStore();
            captureStore.initByName("tree", captureTree, "data", captureData);
            for (Node n : captureTree.getNodesAsArray()) {
                if (n.isRoot()) continue;
                int nodeId = n.getNr();
                int count = captureStore.getMutationCount(nodeId);
                for (int i = 0; i < count; i++) {
                    capturedMutations.add(new int[] {
                            nodeId, captureStore.getSiteIndex(nodeId, i),
                            captureStore.getFromState(nodeId, i), captureStore.getToState(nodeId, i)});
                    capturedTimes.add(captureStore.getMutationTimes(nodeId, i));
                }
            }
        }
        int totalMutations = capturedMutations.size();
        System.out.println("naturally-seeded totalMutations across the tree: " + totalMutations);
        assertTrue("test setup sanity: this alignment must naturally seed a REALISTIC number of "
                        + "active mutations (dozens+), not just 1-2, to actually test the "
                        + "many-simultaneously-active-sites scenario",
                totalMutations > 20);

        double[] scales = {1.0, 10.0, 100.0, 1000.0, 10_000.0};
        double[] logPs = new double[scales.length];

        for (int i = 0; i < scales.length; i++) {
            double s = scales[i];

            // fresh tree/MutationStore/EmatLikelihood at each scale, rather than mutating node
            // heights on one long-lived instance in place: EmatLikelihood only invalidates its
            // constant-site baseline cache (constantLogPValid) via requiresRecalculation(), which
            // depends on super.requiresRecalculation() detecting the tree as dirty through BEAST's
            // normal State-based dirty-propagation -- a bare TreeParser/Node never wired into a
            // real State doesn't reliably trigger that, so node.setHeight() on a shared tree
            // silently leaves the baseline frozen at its scale=1.0 value no matter how many
            // explicit tree.setEverythingDirty(true)/likelihood.requiresRecalculation() calls are
            // tried in between -- confirmed live via SingleMutationBranchScalingVerifyDiag
            // (scratchpad) before this fix. A fresh EmatLikelihood.initCore() call has no cache to
            // go stale.
            TreeParser tree = tree(fullAlignment, REAL_NEWICK);
            for (Node n : tree.getNodesAsArray()) {
                if (!n.isLeaf()) {
                    n.setHeight(n.getHeight() * s);
                }
            }

            ParsimonyFilteredAlignment uninformativeSites = new ParsimonyFilteredAlignment();
            uninformativeSites.initByName(
                    "alignment", fullAlignment,
                    "keepInformative", false,
                    "keepConstant", false,
                    "includeConstantSites", true);

            SiteModel siteModel = new SiteModel();
            siteModel.initByName("substModel", gtr);
            StrictClockModel clock = new StrictClockModel();
            clock.initByName("clock.rate", new RealParameter("1.0"));

            MutationStore mutationStore = new MutationStore();
            mutationStore.initByName("tree", tree, "data", uninformativeSites);
            for (Node n : tree.getNodesAsArray()) {
                if (n.isRoot()) continue;
                for (int idx = mutationStore.getMutationCount(n.getNr()) - 1; idx >= 0; idx--) {
                    mutationStore.removeMutation(n.getNr(), idx);
                }
            }
            for (int m = 0; m < capturedMutations.size(); m++) {
                int[] entry = capturedMutations.get(m);
                mutationStore.addMutationToNode(entry[0], entry[1], (byte) entry[2], (byte) entry[3],
                        capturedTimes.get(m));
            }

            EmatLikelihood likelihood = new EmatLikelihood();
            likelihood.initByName("data", uninformativeSites, "tree", tree, "siteModel", siteModel,
                    "branchRateModel", clock, "mutationStore", mutationStore,
                    "substitutionModel", gtr, "cacheMutationLikelihood", true);

            logPs[i] = likelihood.calculateLogP();
            System.out.println("scale=" + s + " EmatLikelihood.logP=" + logPs[i]
                    + " totalBranchLength=" + totalLength(tree));

            assertTrue("logP must not be NaN at scale " + s, !Double.isNaN(logPs[i]));
        }

        for (int i = 1; i < scales.length; i++) {
            assertTrue("EmatLikelihood.logP (aggregated across " + totalMutations + " naturally-"
                            + "seeded mutations across many simultaneously active sites) must "
                            + "strictly DECREASE as branch lengths scale up by " + scales[i]
                            + "x vs " + scales[i - 1] + "x -- got logP[" + (i - 1) + "]=" + logPs[i - 1]
                            + " logP[" + i + "]=" + logPs[i],
                    logPs[i] < logPs[i - 1]);
        }
    }

    private double totalLength(TreeParser tree) {
        double total = 0.0;
        for (Node n : tree.getNodesAsArray()) {
            if (!n.isRoot()) {
                total += n.getLength();
            }
        }
        return total;
    }

    private String[][] parseAlignmentFromXml(String xmlPath) throws Exception {
        String text = new String(java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(xmlPath)));
        Pattern p = Pattern.compile(
                "<sequence id=\"seq_(\\w+)\" taxon=\"(\\w+)\" totalcount=\"4\">([ACGT?]+)</sequence>");
        Matcher m = p.matcher(text);
        java.util.List<String[]> rows = new java.util.ArrayList<>();
        while (m.find()) {
            rows.add(new String[] {m.group(2), m.group(3)});
        }
        return rows.toArray(new String[0][]);
    }

    private Alignment alignment(String[][] taxaAndSequences) {
        Object[] args = new Object[taxaAndSequences.length * 2 + 2];
        for (int i = 0; i < taxaAndSequences.length; i++) {
            args[i * 2] = "sequence";
            args[i * 2 + 1] = new Sequence(taxaAndSequences[i][0], taxaAndSequences[i][1]);
        }
        args[args.length - 2] = "dataType";
        args[args.length - 1] = "nucleotide";
        Alignment data = new Alignment();
        data.initByName(args);
        return data;
    }

    private TreeParser tree(Alignment data, String newick) {
        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", newick, "IsLabelledNewick", true, "adjustTipHeights", false);
        return tree;
    }

    private Frequencies frequencies(RealParameter freqParameter) {
        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", freqParameter);
        return freqs;
    }
}
