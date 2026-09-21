package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.List;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.HKY;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;
import mixedemat.likelihood.EmatLikelihood;
import mixedemat.operators.RootUniformOperator;

/**
 * Same style of diagnostic as {@code RootStateOperatorHastingsBalanceTest}, but for
 * {@link RootUniformOperator}: drives it purely through Metropolis-Hastings accept/reject using
 * ONLY its own returned log-Hastings-ratio (no likelihood/prior term at all).
 *
 * <p>Setup: {@code N_SITES} sites, each starting with exactly one mutation on ONE of root's two
 * children (a "root-adjacent" mutation whose {@code fromState} equals that site's root state) and
 * nothing on the other -- half start on the left child, half on the right. Since
 * {@link RootUniformOperator} always relocates a site's mutation to the *other* child (never
 * removes it), each site is eligible in exactly one direction at any point, and every accepted
 * move flips which side currently holds it.
 *
 * <p>Total left-oriented count is naturally bounded between 0 (every site flipped right) and
 * {@code N_SITES} (every site flipped left), so this checks that the neutral chain settles into a
 * stable orbit strictly between the boundaries rather than drifting toward one of them, which
 * would indicate an imbalance in the operator's Hastings ratio.
 */
public class RootUniformOperatorHastingsBalanceTest {

    private static final int N_SITES = 100;
    private static final int N_ITERATIONS = 300_000;
    private static final int CHECKPOINT_EVERY = 10_000;

    private static final byte A = 0;
    private static final byte C = 1;

    private Alignment constantAlignment(int nSites) {
        StringBuilder seq = new StringBuilder();
        for (int i = 0; i < nSites; i++) seq.append('A');
        String s = seq.toString();
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("t1", s),
                "sequence", new Sequence("t2", s),
                "sequence", new Sequence("t3", s),
                "sequence", new Sequence("t4", s),
                "dataType", "nucleotide");
        return data;
    }

    private TreeParser tree(Alignment data) {
        TreeParser tree = new TreeParser();
        tree.initByName(
                "taxa", data,
                "newick", "((t1:0.1,t2:0.2):0.3,(t3:0.4,t4:0.5):0.6):0.0",
                "IsLabelledNewick", true,
                "adjustTipHeights", false);
        return tree;
    }

    // counts sites whose single mutation currently lives on leftId's branch
    private int countLeftOriented(MutationStore store, int leftId, int nSites) {
        boolean[] onLeft = new boolean[nSites];
        for (MutationStore.Mutation m : store.getMutationOnBranch(leftId)) {
            onLeft[m.site()] = true;
        }
        int count = 0;
        for (boolean b : onLeft) {
            if (b) count++;
        }
        return count;
    }

    @Test
    public void neutralChainDoesNotDriftTowardEitherBoundary() {
        Alignment data = constantAlignment(N_SITES);
        TreeParser tree = tree(data);

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);

        int leftId = tree.getRoot().getLeft().getNr();
        int rightId = tree.getRoot().getRight().getNr();

        // half the sites start with their mutation on the left child, half on the right --
        // each site has root state A and a single A->C mutation on exactly one branch
        for (int site = 0; site < N_SITES; site++) {
            if (site % 2 == 0) {
                store.addMutationToNode(leftId, site, A, C, 0.5);
            } else {
                store.addMutationToNode(rightId, site, A, C, 0.5);
            }
        }

        // minimal EmatLikelihood, only needed so the operator has something to wire its new
        // required "likelihood" input to (used for the unknown-branch guard); this alignment has
        // no missing data, so the guard is a no-op and doesn't affect this Hastings-only test
        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", new RealParameter("0.25 0.25 0.25 0.25"));
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter("2.0"), "frequencies", freqs);
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", hky);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));
        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", store,
                "substitutionModel", hky, "constantSites", false);

        RootUniformOperator rootUniformOp = new RootUniformOperator();
        rootUniformOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 1.0);

        Randomizer.setSeed(29);

        List<Integer> checkpoints = new ArrayList<>();
        int accepted = 0, rejected = 0, autoRejected = 0;

        for (int iter = 1; iter <= N_ITERATIONS; iter++) {
            store.store();

            double logHastings = rootUniformOp.proposal();

            if (Double.isInfinite(logHastings)) {
                autoRejected++;
            } else if (Math.log(Randomizer.nextDouble()) < logHastings) {
                accepted++;
            } else {
                store.restore();
                rejected++;
            }

            if (iter % CHECKPOINT_EVERY == 0) {
                int count = countLeftOriented(store, leftId, N_SITES);
                checkpoints.add(count);
                System.out.println("iter=" + iter + " leftOriented=" + count
                        + " accepted=" + accepted + " rejected=" + rejected + " autoRejected=" + autoRejected);
            }
        }

        System.out.println("checkpoint trajectory: " + checkpoints);
        System.out.println("bounds: [0, " + N_SITES + "]");

        int burnIn = checkpoints.size() / 4;
        List<Integer> post = checkpoints.subList(burnIn, checkpoints.size());
        int mid = post.size() / 2;
        double firstHalfMean = post.subList(0, mid).stream().mapToInt(Integer::intValue).average().orElse(0);
        double secondHalfMean = post.subList(mid, post.size()).stream().mapToInt(Integer::intValue).average().orElse(0);

        System.out.println("post-burn-in first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean);

        double range = N_SITES;

        assertTrue("mean drifted suspiciously close to the all-right boundary (0) -- "
                        + "first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean,
                secondHalfMean > 0.05 * range);
        assertTrue("mean drifted suspiciously close to the all-left boundary (" + N_SITES + ") -- "
                        + "first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean,
                secondHalfMean < 0.95 * range);
        assertTrue("first-half and second-half means differ by more than 20% of the available range "
                        + "-- possible imbalance in the operator's Hastings ratio: "
                        + "first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean,
                Math.abs(secondHalfMean - firstHalfMean) < 0.2 * range);
    }
}
