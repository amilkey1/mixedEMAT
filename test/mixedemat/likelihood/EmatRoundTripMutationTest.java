package mixedemat.likelihood;

import static org.junit.Assert.assertEquals;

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

/**
 * Deterministic (no MCMC) regression test for the {@code stateCounts} double-counting bug in
 * {@code EmatLikelihood.traverse()}: after the per-mutation loop finishes updating a mutating
 * site's contribution to {@code stateCounts}, a trailing {@code stateCounts[state]++} incremented
 * it a second time. Because backtracking only ever undoes one of the two increments, the extra
 * count leaked into every branch visited afterward, silently inflating their flat
 * {@code -exitRate * branchTime} waiting-time penalty.
 *
 * <p>Fixed topology, matching {@code my-tests/small-test/test.xml}'s tree:
 * {@code (Taxon1:1.0,(Taxon2:1.0,(Taxon3:1.0,(Taxon4:1.0,Taxon5:1.0):1.0):1.0):1.0)}, 8 branches
 * of length 1.0 each (total tree length 8.0), a single constant site (all taxa = A), and
 * Jukes-Cantor (exitRate = 1 for every state, off-diagonal rate = 1/3).
 *
 * <p>Under JC69 the log likelihood of any single-site mutation history reduces to a closed form
 * independent of exactly where/when mutations fall:
 * <pre>
 *   logP = log(freq[root]) - exitRate * totalTreeLength + nMutations * log(1/3)
 * </pre>
 * because the waiting-time penalty for a mutating branch always sums to exactly
 * {@code -exitRate * branchTime} regardless of how the branch's time is split across states
 * (JC's exit rate is state-independent). This gives an easy, exact oracle to check against.
 */
public class EmatRoundTripMutationTest {

    private static final String NEWICK =
            "(Taxon1:1.0,(Taxon2:1.0,(Taxon3:1.0,(Taxon4:1.0,Taxon5:1.0):1.0):1.0):1.0);";
    private static final double TOTAL_TREE_LENGTH = 8.0; // 8 branches of length 1.0
    private static final double DELTA = 1e-9;

    private static final byte A = 0;
    private static final byte C = 1;
    private static final byte G = 2;

    /** No mutations anywhere: logP = log(0.25) - 8.0. */
    @Test
    public void zeroMutationBaselineMatchesClosedForm() {
        assertEquals(expectedLogP(0), calculateLogP(), DELTA);
    }

    /** A round-trip pair (A->C->A) on Taxon1's branch, split early/late. */
    @Test
    public void roundTripOnTerminalBranch() {
        double logP = calculateLogP(mutation("Taxon1", 0.051847, A, C),
                mutation("Taxon1", 0.529, C, A));
        assertEquals(expectedLogP(2), logP, DELTA);
    }

    /**
     * Same round trip, same branch, different split point. Under JC this must give the exact
     * same answer as {@link #roundTripOnTerminalBranch} -- this is the case that previously
     * exposed the stateCounts double-count bug as a spurious dependence on mutation timing.
     */
    @Test
    public void roundTripResultIsInvariantToSplitPoint() {
        double logP = calculateLogP(mutation("Taxon1", 0.051847, A, C),
                mutation("Taxon1", 0.477, C, A));
        assertEquals(expectedLogP(2), logP, DELTA);
    }

    /**
     * A net substitution (A->C->G, not a round trip) on Taxon1's branch. Under JC this must match
     * the same closed form as any other 2-mutation single-branch history, since JC's exit rate is
     * state-independent -- weaker than the GTR check in EmatGtrMutationTest (which can actually
     * distinguish per-segment weighting from a flat total), but free extra coverage.
     */
    @Test
    public void netSubstitutionOnTerminalBranch() {
        double logP = calculateLogP(mutation("Taxon1", 0.051847, A, C),
                mutation("Taxon1", 0.529, C, G));
        assertEquals(expectedLogP(2), logP, DELTA);
    }

    /** Round trip on an internal branch (not a leaf) -- exercises the recursive case. */
    @Test
    public void roundTripOnInternalBranch() {
        double logP = calculateLogP(mutation("Taxon3", 0.2, A, C), mutation("Taxon3", 0.8, C, A));
        assertEquals(expectedLogP(2), logP, DELTA);
    }

    /**
     * Two independent round trips on two different branches. Regression guard: the bug corrupted
     * {@code stateCounts} for every branch visited *after* a mutating one, so a second mutating
     * branch further downstream in traversal order must still come out right.
     */
    @Test
    public void twoRoundTripsOnDifferentBranches() {
        double logP = calculateLogP(
                mutation("Taxon1", 0.1, A, C), mutation("Taxon1", 0.9, C, A),
                mutation("Taxon5", 0.3, A, C), mutation("Taxon5", 0.6, C, A));
        assertEquals(expectedLogP(4), logP, DELTA);
    }

    // ---- helpers ------------------------------------------------------------------

    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so the
     * all-A alignment is padded with an all-A, all-C, all-G and all-T column. They are
     * ordinary observed constant sites, so every expected value carries their contribution.
     */
    private static final String PAD = "ACGT";

    /** One constant, fully observed site under JC69: log(freq) - exitRate * treeLength. */
    private static final double PADDING_LOG_P = PAD.length() * (Math.log(0.25) - 1.0 * TOTAL_TREE_LENGTH);

    private static double expectedLogP(int nMutations) {
        double exitRate = 1.0; // JC69: state-independent exit rate
        double logQ = Math.log(1.0 / 3.0); // JC69: off-diagonal rate
        return Math.log(0.25) - exitRate * TOTAL_TREE_LENGTH + nMutations * logQ + PADDING_LOG_P;
    }

    private static Mutation mutation(String taxon, double time, byte fromState, byte toState) {
        return new Mutation(taxon, time, fromState, toState);
    }

    private static double calculateLogP(Mutation... mutations) {
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("Taxon1", "A" + PAD),
                "sequence", new Sequence("Taxon2", "A" + PAD),
                "sequence", new Sequence("Taxon3", "A" + PAD),
                "sequence", new Sequence("Taxon4", "A" + PAD),
                "sequence", new Sequence("Taxon5", "A" + PAD),
                "dataType", "nucleotide");

        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", NEWICK, "IsLabelledNewick", true,
                "adjustTipHeights", false);

        JukesCantor jc = new JukesCantor();
        jc.initAndValidate();

        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", jc);

        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", data);
        // alignment is fully constant (all A) so initializeMutations() adds nothing by default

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
                "substitutionModel", jc);

        return likelihood.calculateLogP();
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
