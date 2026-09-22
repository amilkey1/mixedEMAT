package mixedemat.likelihood;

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
 * Deterministic (no MCMC, no importance sampling) comparison of {@link EmatLikelihood}'s
 * exactly-one-mutation density for a derived site against the true Felsenstein/pruning marginal
 * likelihood for the same site, across a range of branch lengths.
 *
 * <p>Companion to {@link EmatConstantSiteBranchLengthScalingTest}, which checks the same thing
 * for a <em>constant</em> site's zero-mutation density (found negligible error, &lt;0.06%, at
 * this project's typical branch-length scale). That test says nothing about a <em>derived</em>
 * site (a tip observed in a different state from the root/majority state), which goes through a
 * different code path -- {@code computeLogPForMutations()}/{@code traverse()}, not
 * {@code computeConstantLogP()}. This test closes that gap: it measures the density of exactly
 * one augmented history (root = A, a single A-&gt;B mutation on t2's branch, t1 constant at A)
 * against the true marginal (which also includes histories with 3+ mutations that still end up
 * observed as A/B), to see whether the ratio [true marginal] / [emat 1-mutation density] grows
 * with branch length -- i.e. whether this approximation could plausibly explain a systematic
 * downward bias in inferred branch length as branches get longer.
 *
 * <p>Uses Jukes-Cantor specifically (not GTR, unlike the constant-site test) because that's the
 * substitution model actually used by {@code my-tests/simulation/test.xml}, the analysis whose
 * tree-height bias this test is investigating.
 */
public class EmatDerivedSiteBranchLengthScalingTest {

    private static final int NUM_STATES = 4;

    @Test
    public void oneMutationDensityVsTrueMarginalAcrossBranchLengths() {
        JukesCantor jc = new JukesCantor();
        jc.initAndValidate();

        byte rootState = 0; // A
        byte derivedState = 1; // C

        double[] branchLengths = {0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4};

        System.out.println("branchLength(each of 2)\ttrueMarginal\tematOneMutationTotal\tratio(true/emat)");

        for (double l : branchLengths) {
            Alignment data = alignment(state(rootState), state(derivedState));
            TreeParser tree = tree(data, "(t1:" + l + ",t2:" + l + "):0.0");

            SiteModel siteModel = new SiteModel();
            siteModel.initByName("substModel", jc);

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
                    "substitutionModel", jc);
            // deliberately NOT constantSites=true -- this site is derived, so it must route
            // through computeLogPForMutations()/traverse(), the path under test

            int t1NodeId = leafNodeId(tree, "t1");
            int t2NodeId = leafNodeId(tree, "t2");
            int site = 0;
            clearMutations(mutationStore, t1NodeId);
            clearMutations(mutationStore, t2NodeId);
            mutationStore.setRootState(site, rootState);
            // the mutation's time doesn't affect the result under JC (state-independent exit
            // rate) -- any fixed value works
            mutationStore.addMutationToNode(t2NodeId, site, rootState, derivedState, 0.5);

            double ematLogP = likelihood.calculateLogP();
            // ematLogP includes log(q_ij), an instantaneous rate -- exp(ematLogP) is a
            // probability DENSITY over the mutation's time coordinate, not a probability. Under
            // JC the exit rate is state-independent, so this density is constant in time; its
            // integral over the branch (the actual "exactly one mutation on this branch"
            // probability) is just density * branchLength.
            double ematDensityAtFixedTime = Math.exp(ematLogP);
            double ematOneMutationOnThisBranch = ematDensityAtFixedTime * l;
            // by symmetry (equal branch lengths, JC's symmetric rates) a mutation on t1's
            // branch instead (root=derivedState, t1 mutates derivedState->rootState, t2 stays
            // put) contributes equally -- the true marginal below includes both placements
            double ematOneMutationTotal = 2 * ematOneMutationOnThisBranch;

            // true marginal via the same matrix-exponential machinery a real TreeLikelihood uses
            double[] p1 = new double[NUM_STATES * NUM_STATES];
            double[] p2 = new double[NUM_STATES * NUM_STATES];
            jc.getTransitionProbabilities(tree.getRoot(), l, 0.0, 1.0, p1);
            jc.getTransitionProbabilities(tree.getRoot(), l, 0.0, 1.0, p2);

            double[] frequencies = jc.getFrequencies();
            double trueLikelihood = 0.0;
            for (int r = 0; r < NUM_STATES; r++) {
                trueLikelihood += frequencies[r] * p1[r * NUM_STATES + rootState] * p2[r * NUM_STATES + derivedState];
            }

            double ratio = trueLikelihood / ematOneMutationTotal;
            System.out.println(l + "\t" + trueLikelihood + "\t" + ematOneMutationTotal + "\t" + ratio);
        }
    }

    // ---- helpers (mirroring EmatConstantSiteBranchLengthScalingTest's helpers) ------------------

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
}
