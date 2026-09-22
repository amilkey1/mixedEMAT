package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.List;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.JukesCantor;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;
import mixedemat.likelihood.EmatLikelihood;
import mixedemat.operators.MutationBranchOperator;
import mixedemat.operators.MutationClassOperator;

/**
 * Diagnostic (not a permanent regression gate): drives {@link MutationClassOperator} and
 * {@link MutationBranchOperator} purely through Metropolis-Hastings accept/reject using ONLY
 * their own returned log-Hastings-ratio (no likelihood or prior term at all -- logPosteriorRatio
 * is fixed at 0). If both operators' forward/reverse proposal densities are computed consistently
 * with what they actually sample, this "neutral" chain should reach a statistically stable
 * orbit for total mutation count -- it should NOT drift/grow without bound, because nothing is
 * rewarding more mutations except a possible imbalance in the Hastings-ratio bookkeeping itself.
 *
 * This directly isolates the Hastings-ratio question raised in conversation from any interaction
 * with EmatLikelihood, so a result here can't be explained away by likelihood-side effects.
 */
public class MutationOperatorHastingsBalanceTest {

    private static final int N_SITES = 100;
    private static final int N_ITERATIONS = 300_000;
    private static final int CHECKPOINT_EVERY = 10_000;

    private Alignment constantAlignment(int nSites) {
        StringBuilder seq = new StringBuilder();
        for (int i = 0; i < nSites; i++) seq.append('A');
        // EmatLikelihood.initCore() needs a fully known constant pattern for every state
        seq.append("ACGT");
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

    /**
     * The mutation operators consult the likelihood to avoid placing mutations on branches
     * where the site is unknown, so one has to exist even here. Its log likelihood is never
     * evaluated -- this chain still runs on the Hastings ratio alone.
     */
    private EmatLikelihood likelihood(Alignment data, TreeParser tree, MutationStore store) {
        JukesCantor jc = new JukesCantor();
        jc.initAndValidate();
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", jc);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));
        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName("data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", store, "substitutionModel", jc);
        return likelihood;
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
        Alignment data = constantAlignment(N_SITES);
        TreeParser tree = tree(data);

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);

        EmatLikelihood likelihood = likelihood(data, tree, store);

        MutationClassOperator classOp = new MutationClassOperator();
        classOp.initByName("tree", tree, "mutationStore", store, "weight", 1.0,
                "likelihood", likelihood);

        MutationBranchOperator branchOp = new MutationBranchOperator();
        branchOp.initByName("tree", tree, "mutationStore", store, "weight", 1.0,
                "likelihood", likelihood);

        Randomizer.setSeed(42);

        List<Integer> checkpoints = new ArrayList<>();
        int accepted = 0, rejected = 0, autoRejected = 0;

        for (int iter = 1; iter <= N_ITERATIONS; iter++) {
            store.store();

            boolean useClassOp = Randomizer.nextDouble() < 0.5;
            double logHastings = useClassOp ? classOp.proposal() : branchOp.proposal();

            if (Double.isInfinite(logHastings)) {
                autoRejected++;
                // no mutation occurred in this case (both proposers bail out before mutating)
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

        // burn in the first quarter, compare mean of remaining first half vs second half
        int burnIn = checkpoints.size() / 4;
        List<Integer> post = checkpoints.subList(burnIn, checkpoints.size());
        int mid = post.size() / 2;
        double firstHalfMean = post.subList(0, mid).stream().mapToInt(Integer::intValue).average().orElse(0);
        double secondHalfMean = post.subList(mid, post.size()).stream().mapToInt(Integer::intValue).average().orElse(0);

        System.out.println("post-burn-in first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean);

        // a well-behaved neutral chain should not show runaway growth: second half shouldn't be
        // wildly larger than the first half. this is a loose, diagnostic bound, not a tight one.
        assertTrue("mutation count appears to be drifting/growing without bound under a neutral "
                        + "(Hastings-ratio-only) acceptance rule -- first-half mean=" + firstHalfMean
                        + " second-half mean=" + secondHalfMean,
                secondHalfMean < 3 * firstHalfMean + 10);
    }
}
