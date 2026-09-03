package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.List;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.util.Randomizer;
import mixedemat.operators.RootStateOperator;

/**
 * Same style of diagnostic as {@code MutationOperatorHastingsBalanceTest}/
 * {@code MutationDetourOperatorHastingsBalanceTest}/{@code MutationTriangleOperatorHastingsBalanceTest},
 * but for {@link RootStateOperator}: drives it purely through Metropolis-Hastings accept/reject
 * using ONLY its own returned log-Hastings-ratio (no likelihood/prior term at all).
 *
 * <p>Setup: {@code N_SITES} constant sites (all taxa "A"). {@code gapBeforeEarliestMutation}
 * (unlike {@link mixedemat.operators.MutationTriangleOperator}'s first/last-mutation lookups) is
 * filtered per-site, so many independent sites on the same pair of branches (root's two children)
 * work fine here, unlike the Triangle test. Half the sites start already tagged with a
 * root-flip compensating pair (the "flipped" state {@code proposeDown} can immediately collapse);
 * the other half start untouched (eligible only for {@code proposeUp}).
 *
 * <p>Total mutation count is naturally bounded between 0 (no site flipped) and 2*N_SITES (every
 * site flipped), so -- like the Triangle test -- this checks that the neutral chain settles into
 * a stable orbit strictly between the boundaries rather than drifting toward one of them, which
 * would indicate an imbalance between proposeUp's and proposeDown's Hastings ratios.
 */
public class RootStateOperatorHastingsBalanceTest {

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

    private int totalMutations(MutationStore store, TreeParser tree) {
        int total = 0;
        for (Node node : tree.getNodesAsArray()) {
            if (!node.isRoot()) {
                total += store.getMutationCount(node.getNr());
            }
        }
        return total;
    }

    @Test
    public void neutralChainDoesNotDriftTowardEitherBoundary() {
        Alignment data = constantAlignment(N_SITES);
        TreeParser tree = tree(data);

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);

        int leftId = tree.getRoot().getLeft().getNr();
        int rightId = tree.getRoot().getRight().getNr();

        // pre-flip half the sites: root state C, with a compensating C->A mutation on each of
        // root's children, tagged as a matching pair -- exactly what proposeUp would have left
        // behind, and what proposeDown can immediately collapse back to root state A
        for (int site = 0; site < N_SITES; site++) {
            if (site % 2 == 0) {
                store.setRootState(site, C);
                store.addMutationToNode(leftId, site, C, A, 0.5);
                store.addMutationToNode(rightId, site, C, A, 0.5);
                long flipId = store.newRootFlipId();
                store.tagRootFlipCompensation(leftId, store.getMutationCount(leftId) - 1, flipId);
                store.tagRootFlipCompensation(rightId, store.getMutationCount(rightId) - 1, flipId);
            }
            // odd sites: left untouched, root state defaults to A -- eligible only for proposeUp
        }

        RootStateOperator rootStateOp = new RootStateOperator();
        rootStateOp.initByName("tree", tree, "mutationStore", store, "weight", 1.0);

        Randomizer.setSeed(23);

        List<Integer> checkpoints = new ArrayList<>();
        int accepted = 0, rejected = 0, autoRejected = 0;

        for (int iter = 1; iter <= N_ITERATIONS; iter++) {
            store.store();

            double logHastings = rootStateOp.proposal();

            if (Double.isInfinite(logHastings)) {
                autoRejected++;
            } else if (Math.log(Randomizer.nextDouble()) < logHastings) {
                accepted++;
            } else {
                store.restore();
                rejected++;
            }

            if (iter % CHECKPOINT_EVERY == 0) {
                int count = totalMutations(store, tree);
                checkpoints.add(count);
                System.out.println("iter=" + iter + " totalMutations=" + count
                        + " accepted=" + accepted + " rejected=" + rejected + " autoRejected=" + autoRejected);
            }
        }

        System.out.println("checkpoint trajectory: " + checkpoints);
        System.out.println("bounds: [0, " + (2 * N_SITES) + "]");

        int burnIn = checkpoints.size() / 4;
        List<Integer> post = checkpoints.subList(burnIn, checkpoints.size());
        int mid = post.size() / 2;
        double firstHalfMean = post.subList(0, mid).stream().mapToInt(Integer::intValue).average().orElse(0);
        double secondHalfMean = post.subList(mid, post.size()).stream().mapToInt(Integer::intValue).average().orElse(0);

        System.out.println("post-burn-in first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean);

        double range = 2 * N_SITES;

        assertTrue("mean drifted suspiciously close to the all-unflipped boundary (0) -- "
                        + "first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean,
                secondHalfMean > 0.05 * range);
        assertTrue("mean drifted suspiciously close to the all-flipped boundary (" + (2 * N_SITES) + ") -- "
                        + "first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean,
                secondHalfMean < 0.95 * range);
        assertTrue("first-half and second-half means differ by more than 20% of the available range "
                        + "-- possible imbalance between proposeUp/proposeDown Hastings ratios: "
                        + "first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean,
                Math.abs(secondHalfMean - firstHalfMean) < 0.2 * range);
    }
}
