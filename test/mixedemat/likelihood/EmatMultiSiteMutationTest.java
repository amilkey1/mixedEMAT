package mixedemat.likelihood;

import static org.junit.Assert.assertEquals;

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
 * Deterministic (no MCMC) test of {@link EmatLikelihood} with more than one simultaneously
 * active site (i.e. more than one site with a nonzero mutation count) -- the gap called out in
 * CLAUDE.md after {@link EmatRoundTripMutationTest}/{@link EmatGtrMutationTest}, both of which
 * only ever exercise a single active site at a time.
 *
 * <p>{@code EmatLikelihood.traverse()} aggregates by *state*, not by *site*: {@code stateCounts[s]}
 * is "how many active sites are currently in state s", summed across every active site at once,
 * and the flat waiting-time penalty {@code -exitRate[s] * branchTime * stateCounts[s]} is applied
 * per state. That design means a bug could plausibly show up only once two sites are
 * simultaneously in *different* states (a single-site test can never expose a cross-site
 * state-aggregation bug), or when two sites both mutate on the very same branch (exercising
 * {@code bySite}'s ability to keep multiple sites' mutation lists separate on one branch).
 *
 * <p>Because sites evolve independently given the tree/model, the correct total log likelihood
 * for several simultaneously active sites is exactly the *sum* of each site's independent
 * single-site contribution -- that's the oracle used below, computed the same way as
 * {@link EmatGtrMutationTest}'s closed-form checks.
 */
public class EmatMultiSiteMutationTest {

    private static final String NEWICK =
            "(Taxon1:1.0,(Taxon2:1.0,(Taxon3:1.0,(Taxon4:1.0,Taxon5:1.0):1.0):1.0):1.0);";
    private static final double TOTAL_TREE_LENGTH = 8.0; // 8 branches of length 1.0
    private static final double DELTA = 1e-9;

    private static final byte A = 0;
    private static final byte C = 1;
    private static final byte G = 2;
    private static final byte T = 3;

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

    /**
     * Two active sites, each with an independent round trip on a *different* leaf branch, in
     * different background states (site 0 = A, site 1 = C). Basic sanity check that per-site
     * contributions add up when the sites don't otherwise interact.
     */
    @Test
    public void twoActiveSitesOnDifferentBranches() {
        GTR gtr = newGtr();
        String[] sequences = {"AC", "AC", "AC", "AC", "AC"}; // site0=A, site1=C everywhere
        Mutation[] mutations = {
                mutation("Taxon1", 0, 0.2, A, G), mutation("Taxon1", 0, 0.65, G, A),
                mutation("Taxon4", 1, 0.15, C, T), mutation("Taxon4", 1, 0.55, T, C),
        };

        double expected = roundTripContribution(gtr, A, G, 0.2, 0.65)
                + roundTripContribution(gtr, C, T, 0.15, 0.55)
                + paddingLogP(gtr);
        assertEquals(expected, calculateLogP(gtr, sequences, mutations), DELTA);
    }

    /**
     * Two active sites that both mutate on the *same* branch, with interleaved mutation times
     * across the two sites. Exercises {@code bySite}'s grouping of a branch's mutations by site
     * index, and stateCounts aggregation across two sites occupying different states on the same
     * branch at the same time.
     */
    @Test
    public void twoActiveSitesMutatingOnTheSameBranch() {
        GTR gtr = newGtr();
        String[] sequences = {"AC", "AC", "AC", "AC", "AC"};
        Mutation[] mutations = {
                mutation("Taxon1", 0, 0.1, A, G), mutation("Taxon1", 1, 0.2, C, T),
                mutation("Taxon1", 0, 0.4, G, A), mutation("Taxon1", 1, 0.6, T, C),
        };

        double expected = roundTripContribution(gtr, A, G, 0.1, 0.4)
                + roundTripContribution(gtr, C, T, 0.2, 0.6)
                + paddingLogP(gtr);
        assertEquals(expected, calculateLogP(gtr, sequences, mutations), DELTA);
    }

    /**
     * One active site mutating on a genuine internal branch (not a tip's own pendant edge) while
     * a second, independent active site stays in play through the same subtree. Checks that
     * recursing through an internal node carrying one site's mutation doesn't corrupt the other,
     * unrelated site's state as traversal continues into its children.
     */
    @Test
    public void activeSiteOnInternalBranchAlongsideActiveSiteOnLeafBranch() {
        GTR gtr = newGtr();
        String[] sequences = {"AC", "AC", "AC", "AC", "AC"};
        Mutation[] mutations = {
                // Taxon2's parent edge is the internal root->N1 branch (length 1.0)
                mutationOnParentBranch("Taxon2", 0, 0.25, A, G),
                mutationOnParentBranch("Taxon2", 0, 0.6, G, A),
                mutation("Taxon5", 1, 0.1, C, T), mutation("Taxon5", 1, 0.9, T, C),
        };

        double expected = roundTripContribution(gtr, A, G, 0.25, 0.6)
                + roundTripContribution(gtr, C, T, 0.1, 0.9)
                + paddingLogP(gtr);
        assertEquals(expected, calculateLogP(gtr, sequences, mutations), DELTA);
    }

    // ---- expected-value oracle ------------------------------------------------------

    /**
     * Closed-form log likelihood contribution of ONE active site whose only history is a round
     * trip {@code base->other->base} of total duration 1.0 on one branch, split at
     * {@code t1}/{@code t2}, with the other 7 branches (total length 7.0) unmutated in state
     * {@code base}.
     */
    private double roundTripContribution(GTR gtr, byte base, byte other, double t1, double t2) {
        double[] exitRate = exitRates(gtr);
        double[][] Q = rateMatrix(gtr);
        return Math.log(gtr.getFrequencies()[base])
                - exitRate[base] * (TOTAL_TREE_LENGTH - 1.0) // the 7 non-mutating branches
                - exitRate[base] * t1
                - exitRate[other] * (t2 - t1)
                - exitRate[base] * (1.0 - t2)
                + Math.log(Q[base][other]) + Math.log(Q[other][base]);
    }

    private double[] exitRates(SubstitutionModel model) {
        double[][] Q = rateMatrix(model);
        double[] exitRate = new double[4];
        for (int s = 0; s < 4; s++) {
            exitRate[s] = -Q[s][s];
        }
        return exitRate;
    }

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

    private static Mutation mutation(String taxon, int site, double time, byte fromState, byte toState) {
        return new Mutation(taxon, false, site, time, fromState, toState);
    }

    /** A mutation on the internal branch immediately above {@code taxon}'s parent node. */
    private static Mutation mutationOnParentBranch(String taxon, int site, double time,
            byte fromState, byte toState) {
        return new Mutation(taxon, true, site, time, fromState, toState);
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
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("Taxon1", sequences[0]),
                "sequence", new Sequence("Taxon2", sequences[1]),
                "sequence", new Sequence("Taxon3", sequences[2]),
                "sequence", new Sequence("Taxon4", sequences[3]),
                "sequence", new Sequence("Taxon5", sequences[4]),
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
        // every site here is fully constant across taxa, so initializeMutations() adds nothing

        for (Mutation m : mutations) {
            Node node = leaf(tree, m.taxon);
            if (m.onParentBranch) {
                node = node.getParent();
            }
            mutationStore.addMutationToNode(node.getNr(), m.site, m.fromState, m.toState, m.time);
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

    private static Node leaf(TreeParser tree, String taxon) {
        for (Node l : tree.getExternalNodes()) {
            if (l.getID().equals(taxon)) {
                return l;
            }
        }
        throw new IllegalArgumentException("no leaf named " + taxon);
    }

    private static final class Mutation {
        final String taxon;
        final boolean onParentBranch;
        final int site;
        final double time;
        final byte fromState;
        final byte toState;

        Mutation(String taxon, boolean onParentBranch, int site, double time, byte fromState, byte toState) {
            this.taxon = taxon;
            this.onParentBranch = onParentBranch;
            this.site = site;
            this.time = time;
            this.fromState = fromState;
            this.toState = toState;
        }
    }
}
