package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import java.lang.reflect.Method;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.JukesCantor;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.Tree;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.alignment.ParsimonyFilteredAlignment;
import mixedemat.likelihood.EmatLikelihood;

/**
 * Diagnostic for the live "popSize/Tree.treeLength explode ~880x in 6000 samples" report.
 * Directly probes EmatLikelihood.effectiveBranchLength(int,double) (via reflection, since it's
 * private) after a topology change that alters the sparse cachedUnknownBranchesByPattern set
 * (without stranding any mutation, so it isn't rejected by the stranding fix), then scales branch
 * lengths up hugely, to check the sparse-cache rewrite never produces effectiveLength > total
 * branch length or negative -- either of which would flip the constant/unknown-site penalty term
 * from a large negative log-likelihood into a large POSITIVE one, creating exactly the kind of
 * runaway reward for longer branches the empirical run shows.
 */
public class EffectiveBranchLengthAfterTopologyChangeDiagnosticTest {

    @Test
    public void effectiveLengthStaysSaneAfterTopologyChangeAndHugeScaling() throws Exception {
        // E is missing at site 0 everywhere except through F; A/B/C/D real. Tree:
        // (((A,B)N1,(C,D)N2)N3,(E,F)N4)R -- N4 = parent(E,F): isUnknown(N4) = isUnknown(E) &&
        // isUnknown(F) = true && false = false (F is real) -- so N4 currently KNOWN, matching the
        // asymmetric setup used in the stranding repro, but this time nothing will be placed on
        // N4's branch -- we just track the unknown-branch SET used for a DIFFERENT, already-
        // constant/unknown site elsewhere (site 1, where G is missing) and confirm scaling it
        // massively never breaks effectiveBranchLength's sign/bound after N4 flips known->unknown.
        Alignment fullAlignment = alignment(new String[][] {
                {"A", "AA"}, {"B", "AA"}, {"C", "AA"}, {"D", "AA"},
                {"E", "AN"}, {"F", "AA"}, {"G", "NA"},
        });
        TreeParser tree = tree(fullAlignment,
                "((((A:1.0,B:1.0)N1:1.0,(C:1.0,D:1.0)N2:1.0)N3:1.0,(E:2.0,F:2.0)N4:1.0)N5:1.0,G:4.0)R:0.0");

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
        likelihood.calculateLogP();

        Node nodeE = findNode(tree, "E");
        Node nodeF = findNode(tree, "F");
        Node nodeG = findNode(tree, "G");
        Node n4 = findNode(tree, "N4");

        int siteWithG = 1; // the site where G is missing -- an unknown constant site throughout

        Method effectiveBranchLength = EmatLikelihood.class.getDeclaredMethod(
                "effectiveBranchLength", int.class, double.class);
        effectiveBranchLength.setAccessible(true);

        double totalBefore = totalLength(tree);
        double lengthBefore = (double) effectiveBranchLength.invoke(likelihood, siteWithG, totalBefore);
        System.out.println("before topology change: totalBranchLength=" + totalBefore
                + " effectiveLength(siteWithG)=" + lengthBefore);
        assertTrue("effectiveLength must be within [0, total] before any change",
                lengthBefore >= 0.0 && lengthBefore <= totalBefore);

        assertTrue("N4 must start KNOWN (F has real data)", !likelihood.isUnknownBranch(n4.getNr(), 0));

        // swap E and G between N4 and R (same node-reattachment technique as the stranding repro)
        // so N4's children become {E, G} -- E already missing at site 0, and while G itself has
        // real data at site 0, this exercises the sparse-cache rebuild path on a real topology
        // change; separately, N4 becomes unknown for siteWithG specifically (both new children,
        // E and G's own subtree, are irrelevant to G's own site -- what matters is the rebuild).
        Node root = tree.getRoot();
        Node n5 = findNode(tree, "N5");
        n4.removeChild(nodeF);
        root.removeChild(nodeG);
        n4.addChild(nodeG);
        root.addChild(nodeF);
        for (Node n : new Node[] {n4, root, nodeF, nodeG, n5}) {
            n.makeDirty(Tree.IS_FILTHY);
        }

        double totalAfterSwap = totalLength(tree);
        double lengthAfterSwap = (double) effectiveBranchLength.invoke(likelihood, siteWithG, totalAfterSwap);
        System.out.println("after topology swap: totalBranchLength=" + totalAfterSwap
                + " effectiveLength(siteWithG)=" + lengthAfterSwap);
        assertTrue("effectiveLength must be within [0, total] right after the topology swap",
                lengthAfterSwap >= 0.0 && lengthAfterSwap <= totalAfterSwap);

        // now scale every branch length up massively (topology fixed from here on) and confirm
        // effectiveLength scales proportionally and stays in-bounds, and the resulting logP keeps
        // decreasing rather than reversing/blowing up positive
        double[] scales = {1.0, 100.0, 10_000.0, 1_000_000.0};
        double prevLogP = Double.POSITIVE_INFINITY;
        double n1Base = findNode(tree, "N1").getHeight();
        double n2Base = findNode(tree, "N2").getHeight();
        double n3Base = findNode(tree, "N3").getHeight();
        double n4Base = n4.getHeight();
        double n5Base = n5.getHeight();
        double rootBase = root.getHeight();

        for (double s : scales) {
            root.setHeight(rootBase * s);
            n5.setHeight(n5Base * s);
            findNode(tree, "N3").setHeight(n3Base * s);
            n4.setHeight(n4Base * s);
            findNode(tree, "N1").setHeight(n1Base * s);
            findNode(tree, "N2").setHeight(n2Base * s);

            double total = totalLength(tree);
            double effLength = (double) effectiveBranchLength.invoke(likelihood, siteWithG, total);
            double logP = likelihood.calculateLogP();

            System.out.println("scale=" + s + " total=" + total + " effectiveLength(siteWithG)=" + effLength
                    + " logP=" + logP);

            assertTrue("effectiveLength must stay within [0, total] at scale " + s,
                    effLength >= 0.0 && effLength <= total);
            assertTrue("logP must not be NaN at scale " + s, !Double.isNaN(logP));
            assertTrue("logP must strictly decrease (more negative) as scale grows from previous "
                            + "step to " + s + " -- got prevLogP=" + prevLogP + " logP=" + logP,
                    logP < prevLogP);
            prevLogP = logP;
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
