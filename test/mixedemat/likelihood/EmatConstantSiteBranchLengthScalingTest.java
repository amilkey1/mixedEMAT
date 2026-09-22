package mixedemat.likelihood;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.GTR;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.mutations.MutationStore;

/**
 * Deterministic (no MCMC, no importance sampling) comparison of {@link EmatLikelihood}'s
 * zero-mutation-history density for a constant site against the true Felsenstein/pruning
 * marginal likelihood for the same site, across a range of branch lengths.
 *
 * <p>EmatLikelihood.computeConstantLogP() computes the density of exactly one augmented history:
 * root = observed state, literally zero mutations anywhere on the tree. That density is exactly
 * freq(s) * exp(-exitRate(s) * totalBranchLength) -- a real, correct component of the true
 * per-site marginal, but not the whole thing: the true marginal also includes (small,
 * branch-length-dependent) contributions from histories where mutations occur but cancel out by
 * the tips. This test measures how the ratio [true marginal] / [zero-mutation density] grows as
 * branch length increases, to check whether that gap is negligible (as expected if branches are
 * short) or large enough to matter for branch-length inference.
 */
public class EmatConstantSiteBranchLengthScalingTest {

    private static final int NUM_STATES = 4;

    @Test
    public void zeroMutationDensityVsTrueMarginalAcrossBranchLengths() {
        GTR gtr = new GTR();
        gtr.initByName(
                "rateAC", new RealParameter("1.4"),
                "rateAG", new RealParameter("3.0"),
                "rateAT", new RealParameter("0.8"),
                "rateCG", new RealParameter("1.1"),
                "rateCT", new RealParameter("2.6"),
                "rateGT", new RealParameter("1.0"),
                "frequencies", frequencies("0.4 0.15 0.3 0.15"));

        byte obs = 0; // A at both tips -- a constant site

        double[] branchLengths = {0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4};

        System.out.println("branchLength(each of 2)\ttrueMarginal\tematZeroMutation\tratio(true/emat)");

        for (double l : branchLengths) {
            Alignment data = alignment(state(obs), state(obs));
            TreeParser tree = tree(data, "(t1:" + l + ",t2:" + l + "):0.0");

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
                    "constantSites", true);

            int t1NodeId = leafNodeId(tree, "t1");
            int t2NodeId = leafNodeId(tree, "t2");
            int site = 0;
            clearMutations(mutationStore, t1NodeId);
            clearMutations(mutationStore, t2NodeId);
            mutationStore.setRootState(site, obs); // zero-mutation history: root must equal the observed state

            double ematLogP = likelihood.calculateLogP();
            double ematDensity = Math.exp(ematLogP);

            // true marginal via the same matrix-exponential machinery a real TreeLikelihood uses
            double[] p1 = new double[NUM_STATES * NUM_STATES];
            double[] p2 = new double[NUM_STATES * NUM_STATES];
            gtr.getTransitionProbabilities(tree.getRoot(), l, 0.0, 1.0, p1);
            gtr.getTransitionProbabilities(tree.getRoot(), l, 0.0, 1.0, p2);

            double[] frequencies = gtr.getFrequencies();
            double trueLikelihood = 0.0;
            for (int r = 0; r < NUM_STATES; r++) {
                trueLikelihood += frequencies[r] * p1[r * NUM_STATES + obs] * p2[r * NUM_STATES + obs];
            }

            double ratio = trueLikelihood / ematDensity;
            System.out.println(l + "\t" + trueLikelihood + "\t" + ematDensity + "\t" + ratio);
        }
    }

    // ---- helpers (mirroring EmatVsFelsensteinMonteCarloTest's helpers) ------------------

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

    private beast.base.evolution.substitutionmodel.Frequencies frequencies(String values) {
        beast.base.evolution.substitutionmodel.Frequencies freqs =
                new beast.base.evolution.substitutionmodel.Frequencies();
        freqs.initByName("frequencies", new RealParameter(values));
        return freqs;
    }
}
