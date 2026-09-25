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
 * Diagnostic for the live "popSize/Tree.treeLength explode ~880x in 6000 samples" report. For a
 * constant (or partially-unknown) site, EmatLikelihood charges a penalty proportional to
 * {@code -exitRate * effectiveBranchLength}, where {@code effectiveBranchLength} is the tree's
 * total branch length EXCLUDING any branch that's unknown for that site. If that value ever went
 * negative or exceeded the true total, the sign of the penalty term would flip -- rewarding longer
 * branches instead of penalizing them, exactly the mechanism that would produce runaway
 * branch-length/tree-length inflation. Rather than reflecting into the (now-removed, architecture
 * changed) private {@code effectiveBranchLength(int,double)} method directly, this checks the
 * externally-observable consequence: {@code calculateLogP()} must stay finite and strictly
 * decrease as branches scale up, both right after a topology change (which changes which branches
 * count as "unknown" for a site) and across a huge range of branch-length scales.
 *
 * <p>Builds a fresh tree/MutationStore/EmatLikelihood for every case rather than mutating a shared
 * instance's node heights/topology in place: EmatLikelihood only invalidates its constant-site
 * baseline cache via requiresRecalculation(), which depends on BEAST's normal State-based
 * dirty-propagation -- a bare TreeParser/Node never wired into a real State doesn't reliably
 * trigger that (confirmed live via SingleMutationBranchScalingVerifyDiag, scratchpad, while fixing
 * the sibling EmatLikelihoodBranchLengthScalingDiagnosticTest/EmatLikelihoodManyActiveSitesScaling
 * DiagnosticTest). A fresh EmatLikelihood.initCore() call has no cache to go stale.
 */
public class EffectiveBranchLengthAfterTopologyChangeDiagnosticTest {

    // site 0: constant/known throughout except E missing. site 1: constant/known throughout
    // except G missing -- the site whose "unknown branch" bookkeeping the topology change affects.
    private static final String[][] TAXA = {
            {"A", "AA"}, {"B", "AA"}, {"C", "AA"}, {"D", "AA"},
            {"E", "AN"}, {"F", "AA"}, {"G", "NA"},
    };

    // (((A,B)N1,(C,D)N2)N3,(E,F)N4)N5,G)R -- N4's children are {E,F}; G is R's other direct child.
    private static final String BEFORE_SWAP_NEWICK =
            "((((A:1.0,B:1.0)N1:1.0,(C:1.0,D:1.0)N2:1.0)N3:1.0,(E:2.0,F:2.0)N4:1.0)N5:1.0,G:4.0)R:0.0";

    // same topological swap the original test performed via live Node surgery
    // (n4.removeChild(F); root.removeChild(G); n4.addChild(G); root.addChild(F)), expressed
    // directly as a newick string instead: N4's children become {E,G}, R's other direct child
    // becomes F. Kept ultrametric (every tip still at height 4.0) so heights scale cleanly.
    private static final String AFTER_SWAP_NEWICK =
            "((((A:1.0,B:1.0)N1:1.0,(C:1.0,D:1.0)N2:1.0)N3:1.0,(E:2.0,G:2.0)N4:1.0)N5:1.0,F:4.0)R:0.0";

    @Test
    public void logPStaysSaneAfterTopologyChangeAndHugeScaling() throws Exception {
        Alignment fullAlignment = alignment(TAXA);

        // --- before the topology change: sanity check the baseline is well-behaved ---
        double logPBefore = buildAndScore(fullAlignment, BEFORE_SWAP_NEWICK, 1.0);
        System.out.println("before topology change: logP=" + logPBefore);
        assertFinite("logP before any change", logPBefore);

        TreeParser beforeTree = tree(fullAlignment, BEFORE_SWAP_NEWICK);
        EmatLikelihood beforeLikelihood = buildLikelihood(fullAlignment, beforeTree);
        beforeLikelihood.calculateLogP();
        Node n4Before = findNode(beforeTree, "N4");
        assertTrue("N4 must start KNOWN (F has real data at site 0)",
                !beforeLikelihood.isUnknownBranch(n4Before.getNr(), 0));

        // --- right after the topology swap (N4's children become {E,G}, F moves to R directly),
        // at the original scale: confirm the rebuilt unknown-branch bookkeeping still gives a sane,
        // finite logP ---
        double logPAfterSwap = buildAndScore(fullAlignment, AFTER_SWAP_NEWICK, 1.0);
        System.out.println("after topology swap: logP=" + logPAfterSwap);
        assertFinite("logP right after the topology swap", logPAfterSwap);

        // --- now scale every branch length up massively on the post-swap topology (fresh objects
        // per scale, so nothing relies on the tree ever being marked dirty in place) and confirm
        // logP stays finite and strictly decreases throughout, i.e. never flips sign and starts
        // rewarding longer branches ---
        double[] scales = {1.0, 100.0, 10_000.0, 1_000_000.0};
        double prevLogP = Double.POSITIVE_INFINITY;
        for (double s : scales) {
            double logP = buildAndScore(fullAlignment, AFTER_SWAP_NEWICK, s);
            System.out.println("scale=" + s + " logP=" + logP);

            assertFinite("logP at scale " + s, logP);
            assertTrue("logP must strictly DECREASE (more negative) as branch lengths scale up -- "
                            + "got prevLogP=" + prevLogP + " logP=" + logP + " at scale " + s,
                    logP < prevLogP);
            prevLogP = logP;
        }
    }

    private void assertFinite(String label, double logP) {
        assertTrue(label + " must not be NaN or infinite: got " + logP,
                !Double.isNaN(logP) && !Double.isInfinite(logP));
    }

    /**
     * Builds a completely fresh tree (parsed from {@code newick}, internal-node heights scaled by
     * {@code scale}) plus a fresh MutationStore/EmatLikelihood, and returns calculateLogP().
     */
    private double buildAndScore(Alignment fullAlignment, String newick, double scale) throws Exception {
        TreeParser tree = tree(fullAlignment, newick);
        for (Node n : tree.getNodesAsArray()) {
            if (!n.isLeaf()) {
                n.setHeight(n.getHeight() * scale);
            }
        }
        EmatLikelihood likelihood = buildLikelihood(fullAlignment, tree);
        return likelihood.calculateLogP();
    }

    private EmatLikelihood buildLikelihood(Alignment fullAlignment, TreeParser tree) throws Exception {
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
        return likelihood;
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
