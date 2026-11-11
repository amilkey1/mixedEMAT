package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.List;

import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.JukesCantor;
import beast.base.inference.parameter.RealParameter;
import mixedemat.likelihood.EmatLikelihood;
import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.util.Randomizer;
import mixedemat.operators.MutationTriangleOperator;

/**
 * Same style of diagnostic as {@code MutationOperatorHastingsBalanceTest}/
 * {@code MutationDetourOperatorHastingsBalanceTest}, but for {@link MutationTriangleOperator}:
 * drives it purely through Metropolis-Hastings accept/reject using ONLY its own returned
 * log-Hastings-ratio (no likelihood/prior term at all).
 *
 * <p>Setup: a "caterpillar of cherries" tree with {@code N_PAIRS} independent cherries (each an
 * internal node with two leaf children). {@code getFirstMutationIndex}/{@code getLastMutationIndex}
 * in {@link MutationTriangleOperator} operate per-BRANCH (not per-site), so unlike the other
 * operators' tests this needs many independent branches, not many sites on the same branch, to
 * get independent replicate units. Every cherry starts with a matching mutation pair on both tips
 * (site 0), which {@code pushMutationDown} can immediately collapse onto the shared parent branch,
 * and {@code pushMutationUp} can split back apart.
 *
 * <p>Total mutation count is naturally bounded between N_PAIRS (every cherry collapsed onto its
 * parent) and 2*N_PAIRS (every cherry split across both tips), so this isn't a "does it grow
 * without bound" check the way the pair-adding operators' tests are -- it checks that the neutral
 * chain settles into a stable orbit strictly between the two boundaries, rather than drifting
 * toward (or getting stuck at) one of them, which would indicate an imbalance between
 * pushMutationUp's and pushMutationDown's Hastings ratios.
 */
public class MutationTriangleOperatorHastingsBalanceTest {
    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment here is padded with an all-A, all-C, all-G and all-T column. Nothing in this
     * class asserts a likelihood value, so the padding only has to exist.
     */
    private static final String PAD = "ACGT";


    private static final int N_PAIRS = 50; // 100 taxa, 50 independent cherries
    private static final int N_ITERATIONS = 300_000;
    private static final int CHECKPOINT_EVERY = 10_000;

    private Alignment constantAlignment(int nPairs) {
        List<Sequence> sequences = new ArrayList<>();
        for (int i = 0; i < nPairs * 2; i++) {
            sequences.add(new Sequence("t" + (i + 1), "A" + PAD));
        }
        Alignment data = new Alignment();
        data.initByName("sequence", sequences, "dataType", "nucleotide");
        return data;
    }

    /** caterpillar of cherries: (cherry1,(cherry2,(cherry3,...(cherryN-1,cherryN)...))); */
    private TreeParser tree(Alignment data, int nPairs) {
        String[] cherries = new String[nPairs];
        for (int i = 0; i < nPairs; i++) {
            cherries[i] = "(t" + (2 * i + 1) + ":1.0,t" + (2 * i + 2) + ":1.0):1.0";
        }
        String result = cherries[nPairs - 1];
        for (int i = nPairs - 2; i >= 0; i--) {
            result = "(" + cherries[i] + "," + result + "):1.0";
        }
        String newick = result + ";";

        TreeParser tree = new TreeParser();
        tree.initByName(
                "taxa", data,
                "newick", newick,
                "IsLabelledNewick", true,
                "adjustTipHeights", false);
        return tree;
    }

    private int totalMutations(MutationStore store, TreeParser tree) {
        int total = 0;
        for (Node node : tree.getNodesAsArray()) {
            if (!node.isRoot()) {
                total += store.getMutationCount(node.getNr());
            }
        }
        return total;
    }

    private int leafNodeId(TreeParser tree, String taxon) {
        for (Node leaf : tree.getExternalNodes()) {
            if (leaf.getID().equals(taxon)) {
                return leaf.getNr();
            }
        }
        throw new IllegalArgumentException("no leaf named " + taxon);
    }

    @Test
    public void neutralChainDoesNotDriftTowardEitherBoundary() {
        Alignment data = constantAlignment(N_PAIRS);
        TreeParser tree = tree(data, N_PAIRS);

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);

        // seed every cherry with a matching mutation pair on both tips (site 0) -- the "split"
        // (pushed-up) state that pushMutationDown can immediately collapse
        for (int i = 0; i < N_PAIRS; i++) {
            int tipA = leafNodeId(tree, "t" + (2 * i + 1));
            int tipB = leafNodeId(tree, "t" + (2 * i + 2));
            store.addMutationToNode(tipA, 0, (byte) 0, (byte) 1, 0.5);
            store.addMutationToNode(tipB, 0, (byte) 0, (byte) 1, 0.5);
        }

        MutationTriangleOperator triangleOp = new MutationTriangleOperator();
        // relocate is off here on purpose: this test asserts the total stays within
        // [N_PAIRS, 2*N_PAIRS], which holds only while a cherry's mutation is confined to
        // the cherry. the relocate move can carry it onto the cherry's parent with a revert
        // on the cherry's sibling, so the count is no longer bounded and, against the flat
        // target this test uses, the chain climbs past the bound. the move has its own check
        // against an exactly known answer in SingletonOperatorProbe
        triangleOp.initByName("tree", tree, "mutationStore", store, "weight", 1.0, "relocate", false,
                "likelihood", unknownBranchLikelihood(data, tree, store));

        // the initial state is complete: as BEAST does before the first proposal, close the store's undo log (the seeding above
        // left it open and dirty, so the first store() would be skipped and the first restore() would roll back to the empty store)
        store.setEverythingDirty(false);
        Randomizer.setSeed(11);

        List<Integer> checkpoints = new ArrayList<>();
        int accepted = 0, rejected = 0, autoRejected = 0;

        for (int iter = 1; iter <= N_ITERATIONS; iter++) {
            store.store();

            double logHastings = triangleOp.proposal();

            if (Double.isInfinite(logHastings)) {
                store.restore();            // an impossible proposal is a rejection: BEAST restores the state
                autoRejected++;
            } else if (Math.log(Randomizer.nextDouble()) < logHastings) {
                accepted++;
            } else {
                store.restore();
                rejected++;
            }
            store.setEverythingDirty(false); // BEAST does this after every accept or reject; it closes the store's undo log

            if (iter % CHECKPOINT_EVERY == 0) {
                int count = totalMutations(store, tree);
                checkpoints.add(count);
                System.out.println("iter=" + iter + " totalMutations=" + count
                        + " accepted=" + accepted + " rejected=" + rejected + " autoRejected=" + autoRejected);
            }
        }

        System.out.println("checkpoint trajectory: " + checkpoints);
        System.out.println("bounds: [" + N_PAIRS + ", " + (2 * N_PAIRS) + "]");

        int burnIn = checkpoints.size() / 4;
        List<Integer> post = checkpoints.subList(burnIn, checkpoints.size());
        int mid = post.size() / 2;
        double firstHalfMean = post.subList(0, mid).stream().mapToInt(Integer::intValue).average().orElse(0);
        double secondHalfMean = post.subList(mid, post.size()).stream().mapToInt(Integer::intValue).average().orElse(0);

        System.out.println("post-burn-in first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean);

        double range = N_PAIRS; // 2*N_PAIRS - N_PAIRS

        assertTrue("mean drifted suspiciously close to the all-merged boundary (" + N_PAIRS + ") -- "
                        + "first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean,
                secondHalfMean > N_PAIRS + 0.05 * range);
        assertTrue("mean drifted suspiciously close to the all-split boundary (" + (2 * N_PAIRS) + ") -- "
                        + "first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean,
                secondHalfMean < 2 * N_PAIRS - 0.05 * range);
        assertTrue("first-half and second-half means differ by more than 20% of the available range "
                        + "-- possible imbalance between pushMutationUp/pushMutationDown Hastings ratios: "
                        + "first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean,
                Math.abs(secondHalfMean - firstHalfMean) < 0.2 * range);
    }

    /**
     * The mutation operators consult the likelihood to avoid placing mutations on branches
     * where the site is unknown, so one has to exist even where the test does not assert on
     * any particular log likelihood value. A real MCMC run always evaluates the full posterior
     * (building EmatLikelihood's lazy per-call caches, e.g. rootToLeafPath) before the first
     * operator proposal, so calculateLogP() is called once here too, matching that ordering --
     * pushMutationDown now calls likelihood.enteringStateFor(), which needs it.
     */
    private static EmatLikelihood unknownBranchLikelihood(Alignment data, TreeParser tree,
            MutationStore store) {
        JukesCantor jc = new JukesCantor();
        jc.initAndValidate();
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", jc);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));
        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName("data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", store, "substitutionModel", jc);
        likelihood.calculateLogP();
        return likelihood;
    }
}
