package mixedemat.mutations;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.operator.Exchange;
import beast.base.evolution.operator.EpochFlexOperator;
import beast.base.evolution.operator.SubtreeSlide;
import beast.base.evolution.operator.TreeStretchOperator;
import beast.base.evolution.operator.WilsonBalding;
import beast.base.evolution.operator.kernel.BactrianNodeOperator;
import beast.base.evolution.operator.kernel.BactrianScaleOperator;
import beast.base.evolution.operator.kernel.BactrianSubtreeSlide;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.JukesCantor;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.Tree;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.Operator;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;
import mixedemat.likelihood.EmatLikelihood;
import mixedemat.logger.MutationConsistency;

/**
 * Checks that the tree operators used in the SARS analysis (narrow and wide exchange,
 * Wilson-Balding, subtree slide and its Bactrian version, Bactrian node, tree stretch, epoch flex,
 * and the root scaler) cannot leave a back-and-forth (round trip) mutation pair in a broken state.
 *
 * <p>The tree operators know nothing about the {@link MutationStore}: they move nodes and change
 * heights, and the mutations stay on the branch above their node, with times stored as fractions of
 * the branch. A round trip pair (x to y, then y to x, on one branch) is a net zero change, so a tree
 * move can only break it if it changes the state entering that branch. This test runs the real
 * operators against the real {@link EmatLikelihood} and, for every proposed tree that the likelihood
 * accepts as finite, checks
 * <ul>
 * <li>every leaf still ends in its observed state;</li>
 * <li>every mutation still starts from the state actually entering it, which for a pair means it is
 *     still a genuine round trip (no stale from-state);</li>
 * <li>no mutation has been stranded on the root, which has no branch;</li>
 * <li>every tagged pair still points at its partner and reverses it.</li>
 * </ul>
 *
 * <p>Each scenario runs on an 8-taxon tree and on a 4-taxon tree, where a move is far more likely
 * to reach every other topology, including rerooting. With only round trip pairs on a constant site, the state entering any branch is
 * always the root state, so no tree can break anything: the likelihood must never reject a proposal
 * as inconsistent. With a pair inside a clade that carries a net substitution, tree moves that take
 * a leaf out of the clade would break it, so the likelihood must reject those (and the test insists
 * that it does, so it cannot pass by simply never proposing them).
 */
public class TreeOperatorPairIntegrityTest {

    private static final byte A = 0, C = 1, G = 2, T = 3;
    private static final int N_SITES = 3;
    // ultrametric, with no two internal nodes at the same height: tied heights let an exchange
    // create an exactly zero-length branch, which has no density for a mutation on it
    private static final String NEWICK_SMALL = "((t1:1.0,t2:1.0):1.9,(t3:1.37,t4:1.37):1.53);";
    private static final String NEWICK_EIGHT =
            "((((t1:1.1,t2:1.1):0.9,t3:2.0):1.05,(t4:0.8,t5:0.8):2.25):0.93,((t6:1.2,t7:1.2):0.85,t8:2.05):1.93);";
    private static final int ITERATIONS = 300_000;

    private static final class Outcome {
        long proposals, accepted, rejectedAsInconsistent;
        String firstRejection = ""; // description of the first proposal the likelihood rejected
        long finiteButWrongTip, finiteButStaleFromState, finiteButStranded;
        long storeChangedByTreeMove;
        final long[] acceptedByOperator = new long[OPERATOR_NAMES.length];
        final long[] rejectedByOperator = new long[OPERATOR_NAMES.length];
    }

    private static final String[] OPERATOR_NAMES = {"narrowExchange", "wideExchange", "wilsonBalding",
            "subtreeSlide", "bactrianSubtreeSlide", "bactrianNode", "treeStretch", "epochFlex", "rootScaler"};

    @Test
    public void pairsOnConstantSiteSurviveAnyTreeMove_eightTaxa() throws Exception {
        checkPairsOnly(run(false, false, 11));
    }

    @Test
    public void pairsOnConstantSiteSurviveAnyTreeMove_fourTaxa() throws Exception {
        checkPairsOnly(run(false, true, 13));
    }

    @Test
    public void pairInsideCladeWithNetSubstitutionIsNeverBrokenByATreeMove_eightTaxa() throws Exception {
        checkNetSubstitution(run(true, false, 12));
    }

    @Test
    public void pairInsideCladeWithNetSubstitutionIsNeverBrokenByATreeMove_fourTaxa() throws Exception {
        checkNetSubstitution(run(true, true, 14));
    }

    private static void checkPairsOnly(Outcome o) {
        assertTrue("too few tree moves were accepted for this to mean anything: " + o.accepted,
                o.accepted > 20_000);
        assertEquals("a net-zero pair can never make a tree inconsistent, yet the likelihood rejected moves; first: "
                + o.firstRejection, 0, o.rejectedAsInconsistent);
        assertEveryOperatorWasExercised(o);
        assertNoBrokenHistory(o);
    }

    private static void checkNetSubstitution(Outcome o) {
        assertTrue("too few tree moves were accepted for this to mean anything: " + o.accepted,
                o.accepted > 20_000);
        assertTrue("no proposal was rejected as inconsistent, so the scenario is not exercising the check",
                o.rejectedAsInconsistent > 1_000);
        assertEveryOperatorWasExercised(o);
        assertNoBrokenHistory(o);
    }

    private static void assertEveryOperatorWasExercised(Outcome o) {
        for (int k = 0; k < OPERATOR_NAMES.length; k++) {
            assertTrue(OPERATOR_NAMES[k] + " accepted only " + o.acceptedByOperator[k]
                    + " tree moves, so it was not really exercised", o.acceptedByOperator[k] > 200);
        }
    }

    private static void assertNoBrokenHistory(Outcome o) {
        assertEquals("a tree the likelihood accepted had a leaf in the wrong state", 0, o.finiteButWrongTip);
        assertEquals("a tree the likelihood accepted left a mutation starting from the wrong state "
                + "(a pair that is no longer a true round trip)", 0, o.finiteButStaleFromState);
        assertEquals("a tree the likelihood accepted stranded a mutation on the root", 0, o.finiteButStranded);
        assertEquals("a tree operator changed the mutation store (a mutation or its time), "
                + "but tree moves must leave every branch's mutations exactly as they were",
                0, o.storeChangedByTreeMove);
    }

    /**
     * @param netSubstitution false: only round trip pairs, every tip G. True: the first clade's tips
     *        are A (a net G to A substitution on the branch above the clade) and a pair sits on a
     *        branch inside that clade.
     * @param small a 4-taxon tree instead of the 8-taxon one
     */
    private Outcome run(boolean netSubstitution, boolean small, long seed) throws Exception {
        String[] taxa = small ? new String[] {"t1", "t2", "t3", "t4"}
                : new String[] {"t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8"};
        int cladeSize = small ? 2 : 3;
        Object[] args = new Object[taxa.length * 2 + 2];
        for (int i = 0; i < taxa.length; i++) {
            char site0 = netSubstitution && i < cladeSize ? 'A' : 'G';
            args[2 * i] = "sequence";
            args[2 * i + 1] = new Sequence(taxa[i], "" + site0 + "GG");
        }
        args[args.length - 2] = "dataType";
        args[args.length - 1] = "nucleotide";
        Alignment data = new Alignment();
        data.initByName(args);

        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data,
                "newick", small ? NEWICK_SMALL : NEWICK_EIGHT,
                "IsLabelledNewick", true, "adjustTipHeights", false);

        JukesCantor jc = new JukesCantor();
        jc.initAndValidate();
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", jc);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("0.1"));

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);
        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName("data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", store, "substitutionModel", jc,
                "constantSites", false);

        // the store starts each root at the most common tip state, and a tie goes to the lowest state
        // (so A) -- the small tree has two A and two G tips; the mutations below assume G
        for (int s = 0; s < N_SITES; s++) {
            store.setRootState(s, G);
        }
        // drop the mutations the store placed itself on derived tips, so only the ones below remain
        for (Node n : tree.getNodesAsArray()) {
            if (!n.isRoot()) {
                for (int i = store.getMutationCount(n.getNr()) - 1; i >= 0; i--) {
                    store.removeMutation(n.getNr(), i);
                }
            }
        }
        int p12 = parentOf(tree, leaf(tree, "t1"));
        int leaf1 = leaf(tree, "t1");
        if (small) {
            int p34 = parentOf(tree, leaf(tree, "t3"));
            int leaf3 = leaf(tree, "t3");
            if (!netSubstitution) {
                store.addMutationPair(leaf1, 0, G, A, 0.3, 0.6);
                store.addMutationPair(p12, 1, G, C, 0.2, 0.7);
                store.addMutationPair(p34, 2, G, T, 0.4, 0.5);
                store.addMutationPair(leaf3, 0, G, C, 0.2, 0.8);
            } else {
                // clade (t1,t2) is A: net G to A on its branch, and a pair on t1's own branch
                store.addMutationToNode(p12, 0, G, A, 0.5);
                store.addMutationPair(leaf1, 0, A, C, 0.3, 0.6);
                store.addMutationPair(leaf3, 1, G, T, 0.2, 0.7);
            }
        } else {
            int q123 = parentOf(tree, p12);
            int p45 = parentOf(tree, leaf(tree, "t4"));
            int leaf3 = leaf(tree, "t3");
            int leaf8 = leaf(tree, "t8");
            if (!netSubstitution) {
                store.addMutationPair(p12, 0, G, A, 0.3, 0.6);
                store.addMutationPair(leaf3, 1, G, C, 0.2, 0.7);
                store.addMutationPair(p45, 2, G, T, 0.4, 0.5);
                store.addMutationPair(q123, 0, G, C, 0.2, 0.8);
            } else {
                store.addMutationToNode(q123, 0, G, A, 0.5);
                store.addMutationPair(p12, 0, A, C, 0.3, 0.6);
                store.addMutationPair(leaf8, 1, G, T, 0.2, 0.7);
            }
        }
        int totalMutations = 0;
        for (int s = 0; s < N_SITES; s++) {
            totalMutations += store.getMutationCountAtSite(s);
        }

        Exchange narrow = new Exchange();
        narrow.initByName("tree", tree, "weight", 1.0, "isNarrow", true);
        Exchange wide = new Exchange();
        wide.initByName("tree", tree, "weight", 1.0, "isNarrow", false);
        WilsonBalding wilsonBalding = new WilsonBalding();
        wilsonBalding.initByName("tree", tree, "weight", 1.0);
        SubtreeSlide slide = new SubtreeSlide();
        slide.initByName("tree", tree, "weight", 1.0, "size", 1.0);
        BactrianSubtreeSlide bactrianSlide = new BactrianSubtreeSlide();
        bactrianSlide.initByName("tree", tree, "weight", 1.0, "size", 1.0);
        BactrianNodeOperator bactrianNode = new BactrianNodeOperator();
        bactrianNode.initByName("tree", tree, "weight", 1.0, "scaleFactor", 0.5);
        TreeStretchOperator stretch = new TreeStretchOperator();
        stretch.initByName("tree", tree, "weight", 1.0, "scaleFactor", 0.1);
        EpochFlexOperator epochFlex = new EpochFlexOperator();
        epochFlex.initByName("tree", tree, "weight", 1.0, "scaleFactor", 0.1);
        BactrianScaleOperator rootScaler = new BactrianScaleOperator();
        rootScaler.initByName("tree", tree, "weight", 1.0, "scaleFactor", 0.2, "rootOnly", true);
        Operator[] operators = {narrow, wide, wilsonBalding, slide, bactrianSlide, bactrianNode,
                stretch, epochFlex, rootScaler};

        Randomizer.setSeed(seed);
        // the handshake BEAST does for the initial state: everything dirty, calculate, accept, clean
        tree.setEverythingDirty(true);
        store.setEverythingDirty(true);
        TreeOperatorJointInvarianceTest.callOnCalculationNode(likelihood, "checkDirtiness");
        double current = likelihood.calculateLogP();
        assertTrue("the starting state is not valid", !Double.isInfinite(current));
        TreeOperatorJointInvarianceTest.callOnCalculationNode(likelihood, "accept");
        tree.setEverythingDirty(false);
        store.setEverythingDirty(false);

        double currentPrior = coalescentLogPrior(tree);
        Outcome o = new Outcome();
        for (int it = 0; it < ITERATIONS; it++) {
            int k = Randomizer.nextInt(operators.length);
            Operator op = operators[k];
            Tree saved = tree.copy();
            store.store();
            likelihood.store();
            String storeBefore = snapshot(store, tree);
            double logHastings = op.proposal();
            o.proposals++;
            // tree operators move nodes and change heights; the mutations stay on the branch above
            // their node with their fractional times, so nothing in the store may change
            if (!snapshot(store, tree).equals(storeBefore)) {
                o.storeChangedByTreeMove++;
            }
            boolean accept = false;
            double proposedPrior = currentPrior;
            if (!Double.isInfinite(logHastings)) {
                TreeOperatorJointInvarianceTest.callOnCalculationNode(likelihood, "checkDirtiness");
                double proposed = likelihood.calculateLogP();
                if (Double.isInfinite(proposed)) {
                    if (o.rejectedAsInconsistent == 0) {
                        int[] r0 = MutationConsistency.check(store, tree, 0);
                        o.firstRejection = OPERATOR_NAMES[k] + " proposed " + tree.getRoot().toNewick()
                                + " (site 0: wrongTips=" + r0[1] + " staleFromStates=" + r0[2] + ")";
                    }
                    o.rejectedAsInconsistent++;
                } else {
                    // the likelihood accepts this tree, so its history must be sound
                    checkHistory(tree, store, totalMutations, o);
                    proposedPrior = coalescentLogPrior(tree);
                    if (Math.log(Randomizer.nextDouble()) < proposed - current + proposedPrior - currentPrior + logHastings) {
                        accept = true;
                        current = proposed;
                        currentPrior = proposedPrior;
                    }
                }
            }
            if (accept) {
                TreeOperatorJointInvarianceTest.callOnCalculationNode(likelihood, "accept");
                o.accepted++;
                o.acceptedByOperator[k]++;
            } else {
                o.rejectedByOperator[k]++;
                tree.assignFrom(saved);
                store.restore();
                likelihood.restore();
                assertEquals("likelihood differs after undoing a rejected tree move (" + OPERATOR_NAMES[k] + ", iteration " + it + ", logHastings " + logHastings + ")",
                        current, likelihood.calculateLogP(), 1e-6);
            }
            tree.setEverythingDirty(false);   // BEAST does this after every accept or reject
            store.setEverythingDirty(false);
        }
        return o;
    }

    private static final double POP_SIZE = 2.0;

    /** the coalescent log density of the node heights, up to a constant. The chain needs a proper prior on the tree: with the
     *  likelihood alone the heights random-walk upward without limit (to 1e60 and beyond) and every move is then rejected */
    private static double coalescentLogPrior(Tree tree) {
        java.util.List<Double> heights = new java.util.ArrayList<>();
        for (Node n : tree.getInternalNodes()) {
            heights.add(n.getHeight());
        }
        java.util.Collections.sort(heights);
        double sum = 0.0, previous = 0.0;
        int lineages = tree.getLeafNodeCount();
        for (double h : heights) {
            sum += lineages * (lineages - 1) / 2.0 * (h - previous);
            previous = h;
            lineages--;
        }
        return -sum / POP_SIZE;
    }

    /** every node's mutations exactly as stored: site, states, time and pair tag, in array order */
    private static String snapshot(MutationStore store, Tree tree) {
        StringBuilder sb = new StringBuilder();
        for (int id = 0; id < tree.getNodeCount(); id++) {
            sb.append(id).append('[');
            for (int i = 0; i < store.getMutationCount(id); i++) {
                sb.append(store.getSiteIndex(id, i)).append(':').append(store.getFromState(id, i)).append('>')
                        .append(store.getToState(id, i)).append('@').append(store.getMutationTimes(id, i))
                        .append(';');
            }
            sb.append(']');
        }
        return sb.toString();
    }

    private static void checkHistory(Tree tree, MutationStore store, int totalMutations, Outcome o) {
        int wrongTip = 0, staleFrom = 0, reachable = 0;
        for (int s = 0; s < N_SITES; s++) {
            int[] r = MutationConsistency.check(store, tree, s);
            reachable += r[0];
            wrongTip += r[1];
            staleFrom += r[2];
        }
        if (wrongTip > 0) {
            o.finiteButWrongTip++;
        }
        if (staleFrom > 0) {
            o.finiteButStaleFromState++;
        }
        if (store.getMutationCount(tree.getRoot().getNr()) > 0 || reachable != totalMutations) {
            o.finiteButStranded++;
        }
    }

    private static int leaf(Tree tree, String name) {
        for (Node n : tree.getExternalNodes()) {
            if (n.getID().equals(name)) {
                return n.getNr();
            }
        }
        throw new IllegalArgumentException(name);
    }

    private static int parentOf(Tree tree, int nodeId) {
        return tree.getNode(nodeId).getParent().getNr();
    }
}
