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
import mixedemat.operators.MutationDetourOperator;

/**
 * Same style of diagnostic as {@code MutationOperatorHastingsBalanceTest}, but for
 * {@link MutationDetourOperator} specifically: drives it purely through Metropolis-Hastings
 * accept/reject using ONLY its own returned log-Hastings-ratio (no likelihood/prior term at all).
 * Unlike MutationClassOperator/MutationBranchOperator, this operator selects its site/branch via
 * a plain uniform draw over unpaired mutations (not a branch-length-weighted one), so there is no
 * legitimate branch-selection step to justify a branchLength factor in its Hastings ratio the way
 * there is for the other two operators.
 *
 * Setup: every site starts with exactly one real ("unpaired") mutation on a random branch, i.e.
 * one tip carries a derived state -- mirroring a real parsimony-uninformative singleton site.
 * proposeSplit/proposeMerge only ever change that site's local mutation count between 1 and 2 (a
 * split replaces the one mutation with two through an intermediate state; a merge reverses it).
 * Under neutral acceptance, the total mutation count summed across all such sites should reach a
 * stable orbit, not drift/grow without bound, if the Hastings ratio is balanced.
 */
public class MutationDetourOperatorHastingsBalanceTest {

    private static final int N_SITES = 100;
    private static final int N_ITERATIONS = 300_000;
    private static final int CHECKPOINT_EVERY = 10_000;

    private Alignment singletonAlignment(int nSites) {
        // t2 carries a derived state (C) at every site; t1/t3/t4 share the ancestral state (A) --
        // forces exactly one real mutation per site, on t2's branch, at MutationStore init.
        StringBuilder a = new StringBuilder();
        StringBuilder c = new StringBuilder();
        for (int i = 0; i < nSites; i++) {
            a.append('A');
            c.append('C');
        }
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("t1", a.toString()),
                "sequence", new Sequence("t2", c.toString()),
                "sequence", new Sequence("t3", a.toString()),
                "sequence", new Sequence("t4", a.toString()),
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
    public void neutralChainDoesNotDriftWithoutBound() {
        Alignment data = singletonAlignment(N_SITES);
        TreeParser tree = tree(data);

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);

        MutationDetourOperator detourOp = new MutationDetourOperator();
        detourOp.initByName("tree", tree, "mutationStore", store, "weight", 1.0);

        Randomizer.setSeed(7);

        List<Integer> checkpoints = new ArrayList<>();
        int accepted = 0, rejected = 0, autoRejected = 0;

        for (int iter = 1; iter <= N_ITERATIONS; iter++) {
            store.store();

            double logHastings = detourOp.proposal();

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

        int burnIn = checkpoints.size() / 4;
        List<Integer> post = checkpoints.subList(burnIn, checkpoints.size());
        int mid = post.size() / 2;
        double firstHalfMean = post.subList(0, mid).stream().mapToInt(Integer::intValue).average().orElse(0);
        double secondHalfMean = post.subList(mid, post.size()).stream().mapToInt(Integer::intValue).average().orElse(0);

        System.out.println("post-burn-in first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean);

        assertTrue("mutation count appears to be drifting/growing without bound under a neutral "
                        + "(Hastings-ratio-only) acceptance rule -- first-half mean=" + firstHalfMean
                        + " second-half mean=" + secondHalfMean,
                secondHalfMean < 3 * firstHalfMean + 10);
    }
}
