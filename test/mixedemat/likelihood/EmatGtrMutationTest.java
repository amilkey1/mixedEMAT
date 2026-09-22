package mixedemat.likelihood;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotEquals;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.EigenDecomposition;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.GTR;
import beast.base.evolution.substitutionmodel.SubstitutionModel;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.mutations.MutationStore;

/**
 * Deterministic (no MCMC) test of {@link EmatLikelihood}'s mutation-history density under a
 * general (non-symmetric, state-dependent-exit-rate) GTR model, complementing
 * {@link EmatRoundTripMutationTest}'s Jukes-Cantor-only coverage.
 *
 * <p>Under JC69 the exit rate is the same for every state, so a mutating branch's waiting-time
 * penalty always sums to exactly {@code -exitRate * branchTime} no matter how the branch's time
 * is split between states -- which means a JC-only test can't distinguish "waiting time computed
 * correctly per-segment" from "waiting time computed as a single flat total". GTR's
 * state-dependent exit rates close that gap: {@link #roundTripResultDependsOnSplitPointUnderGtr}
 * asserts the result actually *changes* when the same round trip is split at a different point,
 * which is only true if each segment's duration is being weighted by the exit rate of the state
 * actually occupied during that segment.
 *
 * <p>Same fixed topology as {@link EmatRoundTripMutationTest}:
 * {@code (Taxon1:1.0,(Taxon2:1.0,(Taxon3:1.0,(Taxon4:1.0,Taxon5:1.0):1.0):1.0):1.0)}, 8 branches
 * of length 1.0 (total tree length 8.0).
 */
public class EmatGtrMutationTest {

    private static final String NEWICK =
            "(Taxon1:1.0,(Taxon2:1.0,(Taxon3:1.0,(Taxon4:1.0,Taxon5:1.0):1.0):1.0):1.0);";
    private static final double TOTAL_TREE_LENGTH = 8.0; // 8 branches of length 1.0
    private static final double DELTA = 1e-9;

    private static final byte A = 0;
    private static final byte C = 1;
    private static final byte G = 2;
    private static final byte T = 3;

    /** Unequal rates and unequal frequencies, so exit rate genuinely differs across states. */
    private static GTR newGtr() {
        GTR gtr = new GTR();
        gtr.initByName(
                "rateAC", new RealParameter("1.4"),
                "rateAG", new RealParameter("3.0"),
                "rateAT", new RealParameter("0.8"),
                "rateCG", new RealParameter("1.1"),
                "rateCT", new RealParameter("2.6"),
                "rateGT", new RealParameter("1.0"),
                "frequencies", frequencies("0.4 0.15 0.3 0.15"));
        return gtr;
    }

    /** No mutations anywhere: logP = log(freq[A]) - exitRate[A] * 8.0. */
    @Test
    public void zeroMutationBaselineMatchesClosedForm() {
        GTR gtr = newGtr();
        double[] exitRate = exitRates(gtr);
        double expected = Math.log(gtr.getFrequencies()[A]) - exitRate[A] * TOTAL_TREE_LENGTH
                + paddingLogP(gtr);
        assertEquals(expected, calculateLogP(gtr, allA(), noMutations()), DELTA);
    }

    /** A round trip (A->G->A) on Taxon1's branch, split at a specific point. */
    @Test
    public void roundTripOnTerminalBranch() {
        GTR gtr = newGtr();
        double t1 = 0.2;
        double t2 = 0.65;
        double logP = calculateLogP(gtr, allA(),
                new Mutation[] {mutation("Taxon1", t1, A, G), mutation("Taxon1", t2, G, A)});
        assertEquals(expectedRoundTripLogP(gtr, t1, t2), logP, DELTA);
    }

    /**
     * Same round trip, same branch, moved to a different split point. Under GTR (unlike JC) this
     * must give a *different* answer, because A and G have different exit rates -- spending more
     * or less time as G changes the total waiting-time penalty. If a bug made the code ignore
     * per-segment state (e.g. collapsing back to a flat total-branch-time penalty), this test
     * would catch it even though {@link EmatRoundTripMutationTest} (JC-only) could not.
     *
     * <p>Note the two splits below must give the round trip a genuinely different *duration in
     * state G* (0.1 vs 0.7), not just move an equal-width gap to a different position -- the
     * waiting-time penalty is a sum of exitRate[state]*duration over segments, which is
     * insensitive to reordering segments that leave the total duration in each state unchanged.
     */
    @Test
    public void roundTripResultDependsOnSplitPointUnderGtr() {
        GTR gtr = newGtr();
        double logPNarrowGap = calculateLogP(gtr, allA(),
                new Mutation[] {mutation("Taxon1", 0.1, A, G), mutation("Taxon1", 0.2, G, A)});
        double logPWideGap = calculateLogP(gtr, allA(),
                new Mutation[] {mutation("Taxon1", 0.1, A, G), mutation("Taxon1", 0.8, G, A)});

        assertNotEquals(logPNarrowGap, logPWideGap, DELTA);
        assertEquals(expectedRoundTripLogP(gtr, 0.1, 0.2), logPNarrowGap, DELTA);
        assertEquals(expectedRoundTripLogP(gtr, 0.1, 0.8), logPWideGap, DELTA);
    }

    /** Round trip on an internal branch instead of a leaf -- exercises the recursive case. */
    @Test
    public void roundTripOnInternalBranch() {
        GTR gtr = newGtr();
        double t1 = 0.3;
        double t2 = 0.7;
        double logP = calculateLogP(gtr, allA(),
                new Mutation[] {mutation("Taxon3", t1, A, G), mutation("Taxon3", t2, G, A)});
        assertEquals(expectedRoundTripLogP(gtr, t1, t2), logP, DELTA);
    }

    /** Two mutations on Taxon1's branch that don't round-trip (A->G->T): a genuine net substitution. */
    @Test
    public void netSubstitutionOnTerminalBranch() {
        GTR gtr = newGtr();
        double t1 = 0.2;
        double t2 = 0.65;
        double logP = calculateLogP(gtr, allA(),
                new Mutation[] {mutation("Taxon1", t1, A, G), mutation("Taxon1", t2, G, T)});
        assertEquals(expectedNetSubstitutionLogP(gtr, t1, t2, G, T), logP, DELTA);
    }

    /**
     * Same net substitution, same branch, two different split points. Under GTR the answer must
     * genuinely change (unlike JC), since A, G and T all have different exit rates.
     */
    @Test
    public void netSubstitutionResultDependsOnSplitPointUnderGtr() {
        GTR gtr = newGtr();
        double logPNarrowGap = calculateLogP(gtr, allA(),
                new Mutation[] {mutation("Taxon1", 0.1, A, G), mutation("Taxon1", 0.2, G, T)});
        double logPWideGap = calculateLogP(gtr, allA(),
                new Mutation[] {mutation("Taxon1", 0.1, A, G), mutation("Taxon1", 0.8, G, T)});

        assertNotEquals(logPNarrowGap, logPWideGap, DELTA);
        assertEquals(expectedNetSubstitutionLogP(gtr, 0.1, 0.2, G, T), logPNarrowGap, DELTA);
        assertEquals(expectedNetSubstitutionLogP(gtr, 0.1, 0.8, G, T), logPWideGap, DELTA);
    }

    /** Net substitution on a leaf branch nested deeper in the tree -- exercises the recursive case. */
    @Test
    public void netSubstitutionOnInternalBranch() {
        GTR gtr = newGtr();
        double t1 = 0.3;
        double t2 = 0.7;
        double logP = calculateLogP(gtr, allA(),
                new Mutation[] {mutation("Taxon3", t1, A, G), mutation("Taxon3", t2, G, T)});
        assertEquals(expectedNetSubstitutionLogP(gtr, t1, t2, G, T), logP, DELTA);
    }

    /**
     * A single, non-round-trip mutation (A->G) on Taxon1's branch, with Taxon1's observed state
     * actually set to G. Exercises the net-substitution path (not just self-cancelling pairs) and
     * the tip-consistency check under an asymmetric model.
     */
    @Test
    public void singleNetSubstitution() {
        GTR gtr = newGtr();
        double t1 = 0.4;

        String[] sequences = {"G", "A", "A", "A", "A"}; // Taxon1 observed as G, rest constant A
        double logP = calculateLogP(gtr, sequences,
                new Mutation[] {mutation("Taxon1", t1, A, G)});

        double[] exitRate = exitRates(gtr);
        double[][] Q = rateMatrix(gtr);
        // root = A (majority state); Taxon1's branch: A for [0,t1), G for [t1,1.0]; all other
        // 7 branches stay A for their full length.
        double expected = Math.log(gtr.getFrequencies()[A])
                - exitRate[A] * (TOTAL_TREE_LENGTH - 1.0) // the 7 non-mutating branches
                - exitRate[A] * t1 - exitRate[G] * (1.0 - t1) + Math.log(Q[A][G])
                + paddingLogP(gtr);

        assertEquals(expected, logP, DELTA);
    }

    // ---- expected-value oracle ------------------------------------------------------

    /**
     * Closed-form expected logP for a single A->G->A round trip of total duration 1.0 on one
     * branch, split at {@code t1}/{@code t2}, with the other 7 branches (total length 7.0)
     * unmutated and in state A.
     */
    private double expectedRoundTripLogP(GTR gtr, double t1, double t2) {
        double[] exitRate = exitRates(gtr);
        double[][] Q = rateMatrix(gtr);
        return Math.log(gtr.getFrequencies()[A])
                - exitRate[A] * (TOTAL_TREE_LENGTH - 1.0) // the 7 non-mutating branches
                - exitRate[A] * t1
                - exitRate[G] * (t2 - t1)
                - exitRate[A] * (1.0 - t2)
                + Math.log(Q[A][G]) + Math.log(Q[G][A])
                + paddingLogP(gtr);
    }

    /**
     * Closed-form expected logP for a single A->mid->end net substitution (end != A) of total
     * duration 1.0 on one branch, split at {@code t1}/{@code t2}, with the other 7 branches
     * (total length 7.0) unmutated and in state A.
     */
    private double expectedNetSubstitutionLogP(GTR gtr, double t1, double t2, byte mid, byte end) {
        double[] exitRate = exitRates(gtr);
        double[][] Q = rateMatrix(gtr);
        return Math.log(gtr.getFrequencies()[A])
                - exitRate[A] * (TOTAL_TREE_LENGTH - 1.0) // the 7 non-mutating branches
                - exitRate[A] * t1
                - exitRate[mid] * (t2 - t1)
                - exitRate[end] * (1.0 - t2)
                + Math.log(Q[A][mid]) + Math.log(Q[mid][end])
                + paddingLogP(gtr);
    }

    /** Per-state exit rate exitRate[s] = -Q[s][s], reconstructed from the model's eigen decomposition. */
    private double[] exitRates(SubstitutionModel model) {
        double[][] Q = rateMatrix(model);
        double[] exitRate = new double[4];
        for (int s = 0; s < 4; s++) {
            exitRate[s] = -Q[s][s];
        }
        return exitRate;
    }

    /** Normalised instantaneous rate matrix Q[i][j], reconstructed from the eigen decomposition. */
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

    // ---- helpers ------------------------------------------------------------------

    private static String[] allA() {
        return new String[] {"A", "A", "A", "A", "A"};
    }

    private static Mutation[] noMutations() {
        return new Mutation[0];
    }

    private static Mutation mutation(String taxon, double time, byte fromState, byte toState) {
        return new Mutation(taxon, time, fromState, toState);
    }

    private static Frequencies frequencies(String values) {
        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", new RealParameter(values));
        return freqs;
    }


    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment here is padded with an all-A, all-C, all-G and all-T column. They are ordinary
     * observed constant sites, so each expected value carries their contribution.
     */
    private static final String PAD = "ACGT";

    /** The four padding columns: each constant and fully observed over the whole tree. */
    private double paddingLogP(GTR gtr) {
        double[] exitRate = exitRates(gtr);
        double[] freq = gtr.getFrequencies();
        double total = 0.0;
        for (int state = 0; state < 4; state++) {
            total += Math.log(freq[state]) - exitRate[state] * TOTAL_TREE_LENGTH;
        }
        return total;
    }

    private static double calculateLogP(GTR gtr, String[] sequences, Mutation[] mutations) {
        sequences = sequences.clone();
        for (int i = 0; i < sequences.length; i++) {
            sequences[i] = sequences[i] + PAD;
        }
        String[] taxa = {"Taxon1", "Taxon2", "Taxon3", "Taxon4", "Taxon5"};
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence(taxa[0], sequences[0]),
                "sequence", new Sequence(taxa[1], sequences[1]),
                "sequence", new Sequence(taxa[2], sequences[2]),
                "sequence", new Sequence(taxa[3], sequences[3]),
                "sequence", new Sequence(taxa[4], sequences[4]),
                "dataType", "nucleotide");

        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", NEWICK, "IsLabelledNewick", true,
                "adjustTipHeights", false);

        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", gtr);

        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", data);
        // initializeMutations() already placed any mutations needed to explain derived tip
        // states (e.g. Taxon1=G here); clear those so only the explicitly-added mutations exist.
        for (Node leaf : tree.getExternalNodes()) {
            clearMutations(mutationStore, leaf.getNr());
        }
        mutationStore.setRootState(0, A);

        for (Mutation m : mutations) {
            int nodeId = leafNodeId(tree, m.taxon);
            mutationStore.addMutationToNode(nodeId, 0, m.fromState, m.toState, m.time);
        }

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data,
                "tree", tree,
                "siteModel", siteModel,
                "branchRateModel", clock,
                "mutationStore", mutationStore,
                "substitutionModel", gtr);

        return likelihood.calculateLogP();
    }

    private static void clearMutations(MutationStore store, int nodeId) {
        for (int i = store.getMutationCount(nodeId) - 1; i >= 0; i--) {
            store.removeMutation(nodeId, i);
        }
    }

    private static int leafNodeId(TreeParser tree, String taxon) {
        for (Node leaf : tree.getExternalNodes()) {
            if (leaf.getID().equals(taxon)) {
                return leaf.getNr();
            }
        }
        throw new IllegalArgumentException("no leaf named " + taxon);
    }

    private static final class Mutation {
        final String taxon;
        final double time;
        final byte fromState;
        final byte toState;

        Mutation(String taxon, double time, byte fromState, byte toState) {
            this.taxon = taxon;
            this.time = time;
            this.fromState = fromState;
            this.toState = toState;
        }
    }
}
