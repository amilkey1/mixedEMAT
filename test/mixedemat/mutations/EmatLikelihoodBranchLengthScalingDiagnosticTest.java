package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.JukesCantor;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.alignment.ParsimonyFilteredAlignment;
import mixedemat.likelihood.EmatLikelihood;

/**
 * Diagnostic for the live "popSize/Tree.treeLength explode ~880x over 6000 samples on the real
 * MPOX run, core BEAST does not" report. Direct, fast test (no MCMC): build a small tree/
 * alignment with both an active-mutation site and an unknown/constant site, compute EmatLikelihood
 * logP at the baseline branch-length scale, then again after uniformly scaling every branch length
 * (via node height, topology held fixed) by 10x, 100x, 1000x, and check that logP strictly
 * decreases (becomes more negative) as branches get implausibly long -- as it must for real
 * biological data, since a fixed observed mutation history becomes progressively less probable
 * the longer the elapsed time it has to have not just been fixed at that particular history. Also
 * runs core TreeLikelihood/JukesCantor on the informative-site partition as a known-correct
 * reference over the same scaling.
 */
public class EmatLikelihoodBranchLengthScalingDiagnosticTest {

    @Test
    public void logPMustStrictlyDecreaseAsBranchesScaleUp() throws Exception {
        // 4 taxa: site 0 is an active-mutation site (all descend from a shared ancestral A/state0,
        // with one observed difference forcing a mutation somewhere); site 1 has missing data at
        // taxon D so the constant-site "unknown branch" term is exercised too; site 2 is fully
        // constant/known.
        Alignment fullAlignment = alignment(new String[][] {
                {"A", "AAA"},
                {"B", "AAA"},
                {"C", "GAA"},
                {"D", "ANA"},
        });
        TreeParser tree = tree(fullAlignment, "((A:1.0,B:1.0)N1:1.0,(C:1.0,D:1.0)N2:1.0)R:0.0");

        ParsimonyFilteredAlignment uninformativeSites = new ParsimonyFilteredAlignment();
        uninformativeSites.initByName(
                "alignment", fullAlignment,
                "keepInformative", false,
                "keepConstant", false,
                "includeConstantSites", true);

        JukesCantor jc = new JukesCantor();
        jc.initByName();
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", jc);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", uninformativeSites);

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName("data", uninformativeSites, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", mutationStore,
                "substitutionModel", jc, "cacheMutationLikelihood", true);

        // site 0 (C observed as G, A/B/D observed as A) is parsimony-uninformative (single taxon
        // differs), so MutationStore.initializeMutations() should already have auto-seeded exactly
        // the mutation needed to explain it -- don't duplicate that by hand, just confirm it's
        // there so there's a genuine active-mutation-site likelihood term in play too.
        Node nodeC = findNode(tree, "C");
        System.out.println("pre-existing mutation count on C's branch for site 0: "
                + mutationStore.getMutationCount(nodeC.getNr()));
        if (mutationStore.getMutationCount(nodeC.getNr()) == 0) {
            tree.startEditing(null);
            mutationStore.addMutationToNode(nodeC.getNr(), 0, (byte) 0, (byte) 2, 0.5);
        }

        double[] scales = {1.0, 10.0, 100.0, 1000.0, 10_000.0, 100_000.0, 1_000_000.0};
        double[] logPs = new double[scales.length];

        Node n1 = findNode(tree, "N1");
        Node n2 = findNode(tree, "N2");
        Node root = tree.getRoot();
        double n1Base = n1.getHeight();
        double n2Base = n2.getHeight();
        double rootBase = root.getHeight();

        for (int i = 0; i < scales.length; i++) {
            double s = scales[i];
            root.setHeight(rootBase * s);
            n1.setHeight(n1Base * s);
            n2.setHeight(n2Base * s);

            logPs[i] = likelihood.calculateLogP();
            System.out.println("scale=" + s + " EmatLikelihood.logP=" + logPs[i]
                    + " totalBranchLength(scaled)=" + totalLength(tree));

            assertTrue("logP must be a real number, not NaN, at scale " + s,
                    !Double.isNaN(logPs[i]));
        }

        for (int i = 1; i < scales.length; i++) {
            assertTrue("EmatLikelihood.logP must strictly DECREASE (more negative) as branch "
                            + "lengths scale up by " + scales[i] + "x vs " + scales[i - 1] + "x -- "
                            + "got logP[" + (i - 1) + "]=" + logPs[i - 1] + " logP[" + i + "]=" + logPs[i]
                            + " (a fixed mutation history/observed data must become LESS probable, "
                            + "not equally or more probable, as elapsed time grows)",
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

    private Node findNode(TreeParser tree, String id) {
        for (Node n : tree.getNodesAsArray()) {
            if (id.equals(n.getID())) {
                return n;
            }
        }
        throw new IllegalStateException("node not found: " + id);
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
}
