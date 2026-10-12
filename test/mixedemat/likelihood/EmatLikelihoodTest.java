package mixedemat.likelihood;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotEquals;

import java.util.Collections;
import java.util.Set;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.EigenDecomposition;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.GTR;
import beast.base.evolution.substitutionmodel.HKY;
import beast.base.evolution.substitutionmodel.SubstitutionModel;
import beast.base.evolution.substitutionmodel.TN93;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.mutations.MutationStore;

/**
 * Tests {@link EmatLikelihood} in constant-sites mode ({@code constantSites=true},
 * i.e. {@code computeConstantLogP}), where every site is constant and the log
 * likelihood is a pure branch-length calculation.
 *
 * <p>For a single constant site in state {@code s} the contribution of a branch of
 * length {@code L} under a strict clock of rate {@code c} is {@code -exitRate[s] * c * L}
 * (the log probability of no event over that branch, where {@code exitRate[s] = -Q[s][s]}
 * of the normalised rate matrix). Each test uses a different strict clock rate.
 * An {@code N}/{@code -} tip is unobserved, so its pendant branch carries no
 * information and must drop out of the sum; and if <em>every</em> tip under an
 * internal node is ambiguous, that node's state is unobserved too, so its parent
 * edge must drop out as well. The expected value here is computed independently of
 * {@link EmatLikelihood} by pruning those wholly-ambiguous subtrees from the tree
 * length (see {@link #effectiveTreeLength}).
 *
 * <p>Fixed topology {@code ((t1,t2),(t3,t4))} with distinct branch lengths so that
 * both adjacent (same cherry) and non-adjacent ambiguous tips can be exercised:
 * <pre>
 *   t1:0.1  t2:0.2  (parent edge P12:0.3)
 *   t3:0.4  t4:0.5  (parent edge P34:0.6)
 *   total tree length = 2.1
 * </pre>
 *
 * <p>A different substitution model is used per test (HKY, TN93, GTR), all with
 * unequal base frequencies so the per-state exit rate is non-trivial (not JC).
 */
public class EmatLikelihoodTest {

    private static final String NEWICK = "((t1:0.1,t2:0.2):0.3,(t3:0.4,t4:0.5):0.6):0.0";
    private static final double DELTA = 1e-9;

    /** All four tips observed and constant -> the whole tree length is used. */
    @Test
    public void allConstantNoAmbiguity() {
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter("3.0"),
                "frequencies", frequencies("0.3 0.2 0.25 0.25"));
        // constant state C; expected effective length = 2.1 (nothing excluded)
        checkConstantSite(hky, 0.5, "C", "C", "C", "C", Collections.emptySet());
    }

    /** One N tip (t1): its pendant branch (0.1) drops out -> effective length 2.0. */
    @Test
    public void singleAmbiguousTipExcludesItsBranch() {
        TN93 tn93 = new TN93();
        tn93.initByName("kappa1", new RealParameter("3.0"), "kappa2", new RealParameter("1.5"),
                "frequencies", frequencies("0.25 0.3 0.25 0.2"));
        // constant state G
        checkConstantSite(tn93, 1.5, "N", "G", "G", "G", Set.of("t1"));
    }

    /**
     * N on t1 and gap on t3 -- non-adjacent tips in different cherries. Both pendant
     * branches drop out (0.1 + 0.4) but neither parent edge does, since each cherry
     * still has one observed tip -> effective length 1.6.
     */
    @Test
    public void twoAmbiguousTipsNonAdjacentExcludeOnlyPendantBranches() {
        GTR gtr = new GTR();
        gtr.initByName(
                "rateAC", new RealParameter("1.0"),
                "rateAG", new RealParameter("3.0"),
                "rateAT", new RealParameter("1.0"),
                "rateCG", new RealParameter("1.0"),
                "rateCT", new RealParameter("3.0"),
                "rateGT", new RealParameter("1.0"),
                "frequencies", frequencies("0.3 0.25 0.25 0.2"));
        // constant state T
        checkConstantSite(gtr, 2.0, "N", "T", "-", "T", Set.of("t1", "t3"));
    }

    /**
     * N on t1 and gap on t2 -- adjacent tips forming one cherry. Both pendant branches
     * (0.1 + 0.2) drop out AND the parent edge P12 (0.3) drops out, because the whole
     * (t1,t2) subtree is unobserved -> effective length 1.5.
     */
    @Test
    public void twoAmbiguousTipsAdjacentAlsoExcludeParentBranch() {
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter("2.0"),
                "frequencies", frequencies("0.2 0.3 0.3 0.2"));
        // constant state A
        checkConstantSite(hky, 0.75, "N", "-", "A", "A", Set.of("t1", "t2"));
    }

    /**
     * Substitutions are directional: a mutation from state X to state Y must contribute
     * {@code log(Q[X][Y])}, not {@code log(Q[Y][X])}. Under a GTR model with unequal base
     * frequencies the rate matrix is asymmetric ({@code Q[i][j] = exchangeability * pi_j}),
     * so the two directions give different values and a swapped index would be caught.
     *
     * <p>BEAST's eigen-reconstructed {@code Q} is taken as the ground truth for which
     * direction is which. This runs the general (mutation-bearing) path with clock rate 1.0
     * so it isolates directionality from the separate "clock not applied" gap, and should
     * pass against the current code (which indexes {@code Q[from][to]}).
     */
    @Test
    public void substitutionDirectionalityUsesFromToRate() {
        GTR gtr = new GTR();
        gtr.initByName(
                "rateAC", new RealParameter("1.4"),
                "rateAG", new RealParameter("3.0"),
                "rateAT", new RealParameter("0.8"),
                "rateCG", new RealParameter("1.1"),
                "rateCT", new RealParameter("2.6"),
                "rateGT", new RealParameter("1.0"),
                "frequencies", frequencies("0.4 0.15 0.3 0.15"));

        // t1=A (== root state A, no mutation); t2=C (derived) -> MutationStore auto-adds a
        // single A->C mutation, initialized at some relative time along t2's branch (0 = parent end,
        // 1 = tip end). The expected value below reads that time back from the store, so it does not
        // depend on where MutationStore chooses to put it (it used to be 1.0, it is now 0.5).
        Alignment data = alignment("A", "C");
        TreeParser tree = tree(data, "(t1:1.3,t2:0.7):0.0");

        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", gtr);

        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", data);

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data,
                "tree", tree,
                "siteModel", siteModel,
                "branchRateModel", clock,
                "mutationStore", mutationStore,
                "substitutionModel", gtr,
                "constantSites", false);

        double[][] Q = rateMatrix(gtr);
        int a = 0, c = 1;
        // guard: the test only distinguishes direction if the matrix is asymmetric here
        assertNotEquals(Q[a][c], Q[c][a], 1e-6);

        // root state A; t1 stays A over length 1.3; t2 waits in A until the mutation at relative time t,
        // does A->C, and stays in C for the rest of its length 0.7.
        Node t2 = null;
        for (Node leaf : tree.getExternalNodes()) {
            if ("t2".equals(leaf.getID())) {
                t2 = leaf;
            }
        }
        double t = mutationStore.getMutationTimes(t2.getNr(), 0);
        double[] freq = gtr.getFrequencies();
        double exitA = -Q[a][a];
        double exitC = -Q[c][c];
        double expected = Math.log(freq[a])                   // root state prior
                - exitA * 1.3                                 // t1: no event in state A
                + Math.log(0.7)                                // Jacobian for the mutation's fractional-time storage
                - exitA * (t * 0.7)                            // t2: waits in A until the mutation...
                + Math.log(Q[a][c])                           // ...does A->C...
                - exitC * ((1.0 - t) * 0.7)                    // ...and stays in C to the tip
                + paddingLogP(gtr, 1.0, tree);                 // the four padding columns
        assertEquals(expected, likelihood.calculateLogP(), DELTA);
    }

    /**
     * All four tips ambiguous ("N") -- the whole tree is wholly-unobserved for this site, so
     * {@link #effectiveTreeLength} correctly reduces to 0 (every subtree is pruned, matching
     * {@link mixedemat.likelihood.ConstantLikelihoodCore#updateNode}'s
     * {@code unknownParent = unknownChild1 && unknownChild2} propagation all the way to the
     * root's two children) and the branch-length/exit-rate term vanishes.
     *
     * <p>A fully-missing site provides no information at all, so it must contribute
     * {@code log(1) = 0} to the total log likelihood -- not {@code log(freq[state])} for
     * whatever arbitrary root state {@code MutationStore}'s majority-vote initializer defaults
     * to when every taxon is ambiguous (state A, the first-checked tie when all counts are
     * zero).
     */
    @Test
    public void fullyAmbiguousSiteContributesNothing() {
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter("2.0"),
                "frequencies", frequencies("0.4 0.2 0.3 0.1"));

        Alignment data = alignment("N", "N", "N", "N");
        TreeParser tree = tree(data);

        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", hky);

        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", data);

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data,
                "tree", tree,
                "siteModel", siteModel,
                "branchRateModel", clock,
                "mutationStore", mutationStore,
                "substitutionModel", hky,
                "constantSites", true);

        // confirm the tree-length side really does vanish, independent of the likelihood call
        assertEquals(0.0, effectiveTreeLength(tree, Set.of("t1", "t2", "t3", "t4")), DELTA);

        assertEquals(paddingLogP(hky, 1.0, tree), likelihood.calculateLogP(), DELTA);
    }

    /**
     * Several constant sites with no ambiguity, some sharing the same column pattern so it
     * is stored once with weight &gt; 1. Every taxon has the same sequence {@code "AACGA"},
     * so the columns are {@code AAAA (x3), CCCC, GGGG}: 5 sites but only 3 distinct patterns.
     * This exercises {@code computeConstantLogP}'s per-pattern weighting; the expected value
     * sums {@code exitRate[state]} over all 5 sites, scaled by the strict clock rate and the
     * full tree length (nothing ambiguous to exclude).
     */
    @Test
    public void multipleConstantSitesWithRepeatedPatterns() {
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter("2.5"),
                "frequencies", frequencies("0.35 0.15 0.3 0.2"));
        double clockRate = 1.25;

        String seq = "AACGA"; // identical across taxa -> every column is constant
        Alignment data = alignment(seq, seq, seq, seq);
        TreeParser tree = tree(data);

        // the repeated column AAAA collapses: 5 sites -> 3 patterns
        assertEquals(5 + PAD.length(), data.getSiteCount());
        assertEquals(4, data.getPatternCount());   // AAAA, CCCC, GGGG, TTTT

        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", hky);

        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter(Double.toString(clockRate)));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", data);

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data,
                "tree", tree,
                "siteModel", siteModel,
                "branchRateModel", clock,
                "mutationStore", mutationStore,
                "substitutionModel", hky,
                "constantSites", true);

        // Independent expected value: each site contributes -exitRate[state]*clockRate*length
        // + log(freq[state]) for its root state prior; no ambiguity, so every site sees the
        // full tree length.
        double[] exitRate = exitRates(hky);
        double[] freq = hky.getFrequencies();
        double fullLength = effectiveTreeLength(tree, Collections.emptySet());
        double perSiteExitSum = 0.0;
        double perSiteFreqLogSum = 0.0;
        for (char base : (seq + PAD).toCharArray()) {
            int state = "ACGT".indexOf(base);
            perSiteExitSum += exitRate[state];
            perSiteFreqLogSum += Math.log(freq[state]);
        }
        double expected = -clockRate * fullLength * perSiteExitSum + perSiteFreqLogSum;

        assertEquals(expected, likelihood.calculateLogP(), DELTA);
    }

    // ---- helpers -------------------------------------------------------------

    /**
     * Builds the whole model, runs {@link EmatLikelihood} in constant-sites mode on a
     * single constant site (base state A), and compares against an independently
     * computed expected value: {@code -exitRate[A] * effectiveTreeLength + log(freq[A])}.
     */
    private void checkConstantSite(SubstitutionModel model, double clockRate,
                                   String s1, String s2, String s3, String s4,
                                   Set<String> ambiguousTips) {
        Alignment data = alignment(s1, s2, s3, s4);
        TreeParser tree = tree(data);

        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", model);

        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter(Double.toString(clockRate)));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", data);

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data,
                "tree", tree,
                "siteModel", siteModel,
                "branchRateModel", clock,
                "mutationStore", mutationStore,
                "substitutionModel", model,
                "constantSites", true);

        // Independent expected value: the strict clock scales every branch by clockRate,
        // and ambiguous tips and any wholly-ambiguous subtree contribute nothing to the
        // tree length. The constant base state is read from the alignment (first observed,
        // non-ambiguous state) so each test can use a different nucleotide. The root state
        // prior contributes log(freq[baseState]).
        int baseState = constantState(s1, s2, s3, s4);
        double[] exitRate = exitRates(model);
        double[] freq = model.getFrequencies();
        double expected = -exitRate[baseState] * clockRate * effectiveTreeLength(tree, ambiguousTips)
                + Math.log(freq[baseState])
                + paddingLogP(model, clockRate, tree);

        assertEquals(expected, likelihood.calculateLogP(), DELTA);
    }

    /**
     * The constant state of the site under test: first observed (non-ambiguous) state among
     * the tip characters. Read from the sequences rather than from the alignment's patterns,
     * because the padding columns (see {@link #PAD}) sort ahead of the site's own pattern.
     */
    private int constantState(String... tips) {
        for (String tip : tips) {
            int state = "ACGT".indexOf(tip.charAt(0));
            if (state >= 0) {
                return state;
            }
        }
        throw new IllegalArgumentException("site has no observed (non-ambiguous) state");
    }

    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so
     * that non-constant patterns can be folded onto the one for their majority state.
     * A handful of hand-written sites will not contain all four, so every alignment here
     * is padded with one all-A, all-C, all-G and all-T column. They are given weight 0,
     * so they satisfy initCore without contributing anything to the likelihood and the
     * expected values stay as they were.
     */
    static final String PAD = "ACGT";

    /**
     * What the four padding columns add to the log likelihood: each is constant and fully
     * observed, so each contributes {@code -exitRate[state]*clockRate*fullTreeLength +
     * log(freq[state])} over the whole tree. Every expected value in this class adds this,
     * since the padding is part of the alignment the likelihood sees.
     */
    private double paddingLogP(SubstitutionModel model, double clockRate, TreeParser tree) {
        double[] exitRate = exitRates(model);
        double[] freq = model.getFrequencies();
        double fullLength = effectiveTreeLength(tree, Collections.emptySet());
        double total = 0.0;
        for (int state = 0; state < 4; state++) {
            total += -exitRate[state] * clockRate * fullLength + Math.log(freq[state]);
        }
        return total;
    }

    private Alignment alignment(String s1, String s2, String s3, String s4) {
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("t1", s1 + PAD),
                "sequence", new Sequence("t2", s2 + PAD),
                "sequence", new Sequence("t3", s3 + PAD),
                "sequence", new Sequence("t4", s4 + PAD),
                "dataType", "nucleotide");
        return data;
    }

    private Alignment alignment(String s1, String s2) {
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("t1", s1 + PAD),
                "sequence", new Sequence("t2", s2 + PAD),
                "dataType", "nucleotide");
        return data;
    }

    private TreeParser tree(Alignment data) {
        return tree(data, NEWICK);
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

    private Frequencies frequencies(String values) {
        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", new RealParameter(values));
        return freqs;
    }

    /** Per-state exit rate exitRate[s] = -Q[s][s], reconstructed from the model's eigen decomposition. */
    private double[] exitRates(SubstitutionModel model) {
        EigenDecomposition eigen = model.getEigenDecomposition(null);
        double[] E = eigen.getEigenValues();
        double[] V = eigen.getEigenVectors();
        double[] Vinv = eigen.getInverseEigenVectors();

        double[] exitRate = new double[4];
        for (int s = 0; s < 4; s++) {
            double qss = 0.0;
            for (int k = 0; k < 4; k++) {
                qss += V[s * 4 + k] * E[k] * Vinv[k * 4 + s];
            }
            exitRate[s] = -qss;
        }
        return exitRate;
    }

    /**
     * Normalised instantaneous rate matrix Q[i][j] = rate from i to j, from the eigen
     * decomposition. Needed for the off-diagonal (directional) transition rate; the exit
     * rates above are only the diagonal -Q[s][s].
     */
    private double[][] rateMatrix(SubstitutionModel model) {
        EigenDecomposition eigen = model.getEigenDecomposition(null);
        double[] E = eigen.getEigenValues();
        double[] V = eigen.getEigenVectors();
        double[] Vinv = eigen.getInverseEigenVectors();

        double[][] Q = new double[4][4];
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                double sum = 0.0;
                for (int k = 0; k < 4; k++) {
                    sum += V[i * 4 + k] * E[k] * Vinv[k * 4 + j];
                }
                Q[i][j] = sum;
            }
        }
        return Q;
    }

    /**
     * Sum of branch lengths after pruning every subtree whose tips are all ambiguous.
     * A non-root node's edge is included iff its subtree contains at least one
     * observed (non-ambiguous) tip.
     */
    private double effectiveTreeLength(TreeParser tree, Set<String> ambiguousTips) {
        double[] total = {0.0};
        for (Node child : tree.getRoot().getChildren()) {
            accumulate(child, ambiguousTips, total);
        }
        return total[0];
    }

    private boolean accumulate(Node node, Set<String> ambiguousTips, double[] total) {
        boolean subtreeHasObservedTip;
        if (node.isLeaf()) {
            subtreeHasObservedTip = !ambiguousTips.contains(node.getID());
        } else {
            subtreeHasObservedTip = false;
            for (Node child : node.getChildren()) {
                // deliberately not short-circuiting: every descendant edge must be visited
                subtreeHasObservedTip |= accumulate(child, ambiguousTips, total);
            }
        }
        if (subtreeHasObservedTip) {
            total[0] += node.getLength();
        }
        return subtreeHasObservedTip;
    }
}
