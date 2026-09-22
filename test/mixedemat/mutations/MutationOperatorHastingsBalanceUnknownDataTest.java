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
import mixedemat.operators.MutationBranchOperator;
import mixedemat.operators.MutationClassOperator;

/**
 * Quick adaptation of MutationOperatorHastingsBalanceTest with missing data injected, to test the
 * hypothesis that the isUnknownBranch guard mechanism (added this session, never previously
 * exercised by ANY validated Hastings-balance/consistency test -- all of which use no-missing-data
 * alignments) introduces a real Hastings-ratio imbalance specifically when unknown branches exist.
 *
 * Same "neutral chain" design as the original: drive MutationClassOperator/MutationBranchOperator
 * purely via their own returned log-Hastings-ratio (no likelihood/prior term), and check total
 * mutation count doesn't drift/grow without bound. Difference: taxon t1 is missing ('N') at the
 * first 30 of 100 sites, t2/t3/t4 are fully known everywhere -- this makes those 30 sites "unknown"
 * on t1's own leaf branch (an unknown branch the guards should block placement on), while the
 * (t1,t2) internal node stays KNOWN for those sites (since t2 is known) -- the classic asymmetric
 * "one child unknown, sibling known" configuration.
 */
public class MutationOperatorHastingsBalanceUnknownDataTest {

    private static final int N_SITES = 100;
    private static final int N_MISSING_SITES = 30;
    private static final int N_ITERATIONS = 300_000;
    private static final int CHECKPOINT_EVERY = 10_000;

    private Alignment alignmentWithMissingData(int nSites, int nMissingSites) {
        StringBuilder t1 = new StringBuilder();
        StringBuilder others = new StringBuilder();
        for (int i = 0; i < nSites; i++) {
            others.append('A');
            t1.append(i < nMissingSites ? 'N' : 'A');
        }
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("t1", t1.toString()),
                "sequence", new Sequence("t2", others.toString()),
                "sequence", new Sequence("t3", others.toString()),
                "sequence", new Sequence("t4", others.toString()),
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
    public void neutralChainDoesNotDriftWithoutBoundEvenWithMissingData() {
        Alignment data = alignmentWithMissingData(N_SITES, N_MISSING_SITES);
        TreeParser tree = tree(data);

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);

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

        MutationClassOperator classOp = new MutationClassOperator();
        classOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 1.0);

        MutationBranchOperator branchOp = new MutationBranchOperator();
        branchOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 1.0);

        Randomizer.setSeed(42);

        List<Integer> checkpoints = new ArrayList<>();
        int accepted = 0, rejected = 0, autoRejected = 0;

        for (int iter = 1; iter <= N_ITERATIONS; iter++) {
            store.store();

            boolean useClassOp = Randomizer.nextDouble() < 0.5;
            double logHastings = useClassOp ? classOp.proposal() : branchOp.proposal();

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
                        + "(Hastings-ratio-only) acceptance rule WITH missing data present -- first-half mean="
                        + firstHalfMean + " second-half mean=" + secondHalfMean,
                secondHalfMean < 3 * firstHalfMean + 10);
    }
}
