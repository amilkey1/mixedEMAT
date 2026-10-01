package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.Random;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.EigenDecomposition;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.HKY;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.Operator;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;
import mixedemat.likelihood.EmatLikelihood;
import mixedemat.operators.MutationBranchOperator;
import mixedemat.operators.MutationClassOperator;
import mixedemat.operators.MutationDetourOperator;
import mixedemat.operators.MutationTimeOperator;
import mixedemat.operators.MutationTriangleOperator;
import mixedemat.operators.RootStateOperator;

/**
 * Checks that the real mutation operators ({@link MutationClassOperator},
 * {@link MutationBranchOperator}, {@link MutationDetourOperator}, {@link MutationTriangleOperator},
 * {@link RootStateOperator}, {@link MutationTimeOperator}), run as actual Metropolis-Hastings
 * against the real {@link EmatLikelihood} (not a neutral/zero-likelihood target, unlike
 * {@link MutationOperatorHastingsBalanceTest} and its siblings), correctly sample the true
 * posterior over augmented mutation histories -- not just that their own proposal kernels are
 * individually balanced under a flat target.
 *
 * <p>Uses the same fixed simulation2 tree/model as
 * {@code mixedemat.likelihood.EmatVsFelsensteinFixedTreeTest} and its constant (all-G) site.
 * Ground truth is the posterior distribution over S -- the total mutation count for this site,
 * summed across the whole tree -- computed by extending that test's importance-sampling
 * machinery to bucket accumulated weight by S instead of only summing it (each bucket's
 * normalized weight is P(S=s | data), since the IS estimator's total already equals the true
 * marginal likelihood P(data), independently confirmed there). That's compared against the
 * empirical distribution of S sampled by the real operators over a long run.
 */
public class MutationOperatorsExploreFixedTreePosteriorTest {
    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment here is padded with an all-A, all-C, all-G and all-T column. Nothing in this
     * class asserts a likelihood value, so the padding only has to exist.
     */
    private static final String PAD = "ACGT";


    private static final int NUM_STATES = 4;
    private static final int MAX_MUTATIONS_PER_BRANCH = 6;
    private static final int MAX_TOTAL_S = 12; // ground-truth bucket cap; combinatorially negligible beyond this
    private static final long GROUND_TRUTH_SEED = 20260828L;
    private static final int TRIALS_PER_ROOT_STATE = 200_000;

    private static final long MCMC_SEED = 20260829L;
    // bumped from 500k: true P(S>=2) here is only ~1.2e-4 (rarer than the long-branch sibling
    // test), so needs more samples for a stable estimate against the log(3.0) tolerance below --
    // a sample-size issue, not a correctness one (see MutationOperatorsExploreLongBranchPosteriorTest)
    private static final int MCMC_ITERATIONS = 10_000_000;
    private static final int BURN_IN = 1_000_000;

    private static final String FIXED_NEWICK =
            "(((Taxon1:0.01,Taxon2:0.01):0.01,Taxon3:0.01):0.01,Taxon4:0.01);";
    private static final double KAPPA = 2.0;
    private static final String FREQUENCIES = "0.25 0.25 0.25 0.25";
    private static final double CLOCK_RATE = 1.0;
    private static final byte G = 2;

    @Test
    public void operatorsSampleTrueMutationCountPosteriorOnConstantSite() {
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter(Double.toString(KAPPA)),
                "frequencies", frequencies(FREQUENCIES));

        Alignment data = alignment(new String[] {"G", "G", "G", "G"});
        TreeParser tree = tree(data, FIXED_NEWICK);

        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", hky);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter(Double.toString(CLOCK_RATE)));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", data);

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", mutationStore,
                "substitutionModel", hky, "constantSites", false);

        int site = 0;
        int[] nonRootNodeIds = nonRootNodeIds(tree);

        // ---- ground truth: P(S=s | data) via importance sampling -------------------------
        double[] exitRate = computeExitRates(hky);
        Map<Integer, Double> trueWeightByS = new HashMap<>();
        Random rand = new Random(GROUND_TRUTH_SEED);
        double totalWeight = 0.0;

        for (byte r = 0; r < NUM_STATES; r++) {
            mutationStore.setRootState(site, r);
            for (int trial = 0; trial < TRIALS_PER_ROOT_STATE; trial++) {
                Map<Integer, BranchDraw> draws = new HashMap<>();
                Map<Integer, Byte> enteringStates = new HashMap<>();
                double[] logQTotal = {0.0};
                int[] sHolder = {0};
                drawSubtree(tree.getRoot(), r, exitRate, rand, draws, enteringStates, logQTotal, sHolder);

                for (int nodeId : nonRootNodeIds) {
                    applyDraw(mutationStore, nodeId, site, enteringStates.get(nodeId), draws.get(nodeId));
                }

                double logDensity = likelihood.calculateLogP();
                if (!Double.isInfinite(logDensity)) {
                    double weight = Math.exp(logDensity - logQTotal[0]);
                    int s = Math.min(sHolder[0], MAX_TOTAL_S);
                    trueWeightByS.merge(s, weight, Double::sum);
                    totalWeight += weight;
                }
            }
        }

        double[] truePosterior = new double[MAX_TOTAL_S + 1];
        for (Map.Entry<Integer, Double> e : trueWeightByS.entrySet()) {
            truePosterior[e.getKey()] = e.getValue() / totalWeight;
        }
        System.out.println("ground-truth P(S=s|data): " + Arrays.toString(truePosterior));

        // ---- real MCMC: run the actual operators against the actual likelihood -----------
        for (int nodeId : nonRootNodeIds) {
            clearMutations(mutationStore, nodeId);
        }
        mutationStore.setRootState(site, G);

        MutationClassOperator classOp = new MutationClassOperator();
        classOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0,
                "likelihood", likelihood);
        MutationBranchOperator branchOp = new MutationBranchOperator();
        branchOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0,
                "likelihood", likelihood);
        MutationDetourOperator detourOp = new MutationDetourOperator();
        detourOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0);
        MutationTriangleOperator triangleOp = new MutationTriangleOperator();
        triangleOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0,
                "likelihood", likelihood);
        RootStateOperator rootStateOp = new RootStateOperator();
        rootStateOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0,
                "likelihood", likelihood);
        MutationTimeOperator timeOp = new MutationTimeOperator();
        timeOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0);

        Operator[] operators = {classOp, branchOp, detourOp, triangleOp, rootStateOp, timeOp};

        Randomizer.setSeed(MCMC_SEED);
        long[] empiricalCountByS = new long[MAX_TOTAL_S + 1];
        long postBurnInSamples = 0;

        double currentLogP = likelihood.calculateLogP();
        for (int iter = 1; iter <= MCMC_ITERATIONS; iter++) {
            mutationStore.store();
            int opIndex = Randomizer.nextInt(operators.length);
            double logHastings = operators[opIndex].proposal();

            if (!Double.isInfinite(logHastings)) {
                double proposedLogP = likelihood.calculateLogP();
                double logAlpha = (proposedLogP - currentLogP) + logHastings;
                if (Math.log(Randomizer.nextDouble()) < logAlpha) {
                    currentLogP = proposedLogP; // accept
                } else {
                    mutationStore.restore();
                }
            } else {
                mutationStore.restore();
            }

            if (iter > BURN_IN) {
                int s = totalMutationCount(mutationStore, nonRootNodeIds, site);
                empiricalCountByS[Math.min(s, MAX_TOTAL_S)]++;
                postBurnInSamples++;
            }
        }

        double[] empiricalPosterior = new double[MAX_TOTAL_S + 1];
        for (int s = 0; s <= MAX_TOTAL_S; s++) {
            empiricalPosterior[s] = (double) empiricalCountByS[s] / postBurnInSamples;
        }
        System.out.println("empirical    P(S=s|data): " + Arrays.toString(empiricalPosterior));

        double totalVariationDistance = 0.0;
        for (int s = 0; s <= MAX_TOTAL_S; s++) {
            totalVariationDistance += Math.abs(truePosterior[s] - empiricalPosterior[s]);
        }
        totalVariationDistance *= 0.5;
        System.out.println("total variation distance (diagnostic only, dominated by the S=0 bucket, "
                + "not asserted on): " + totalVariationDistance);

        // TV distance alone is the wrong metric here: it's dominated by the huge S=0 bucket, which
        // is close between true and empirical either way, and is blind to a large RELATIVE miss in
        // a small bucket (e.g. missing S=2 by 100x barely moves TV distance at all). What actually
        // matters for "are the operators exploring away from S=0 correctly" is the rate of landing
        // on S>=2 specifically, checked on a log/relative scale since it's a small probability.
        double truePGe2 = 0.0;
        double empiricalPGe2 = 0.0;
        for (int s = 2; s <= MAX_TOTAL_S; s++) {
            truePGe2 += truePosterior[s];
            empiricalPGe2 += empiricalPosterior[s];
        }
        double expectedVisits = truePGe2 * postBurnInSamples;
        System.out.println("true P(S>=2)=" + truePGe2 + " empirical P(S>=2)=" + empiricalPGe2
                + " (expected ~" + expectedVisits + " visits in " + postBurnInSamples + " post-burn-in samples)");

        assertTrue("chain never visited S>=2 even once, though true P(S>=2)=" + truePGe2
                        + " predicts roughly " + expectedVisits + " expected visits in "
                        + postBurnInSamples + " post-burn-in samples",
                empiricalPGe2 > 0);

        double logRatio = Math.log(empiricalPGe2) - Math.log(truePGe2);
        assertTrue("real operators visited S>=2 at a rate too far from the true posterior: true="
                        + truePGe2 + " empirical=" + empiricalPGe2 + " (off by a factor of "
                        + Math.exp(Math.abs(logRatio)) + "x, " + (logRatio < 0 ? "too low" : "too high") + ")",
                Math.abs(logRatio) < Math.log(3.0));
    }

    // counts only the tested site: the alignment is padded with constant columns, which the
    // operators also place mutations at, but the ground truth is for this one site
    private int totalMutationCount(MutationStore store, int[] nonRootNodeIds, int site) {
        int total = 0;
        for (int nodeId : nonRootNodeIds) {
            int count = store.getMutationCount(nodeId);
            for (int i = 0; i < count; i++) {
                if (store.getSiteIndex(nodeId, i) == site) {
                    total++;
                }
            }
        }
        return total;
    }

    // ---- whole-tree Monte Carlo proposal machinery (ground truth only) -------------------
    // proposal density is w.r.t. the fractional time coordinate, matching
    // EmatLikelihood.calculateLogP()'s density post Jacobian fix (see EmatVsFelsensteinFixedTreeTest)

    private static final class BranchDraw {
        final int n;
        final double[] fractionalTimes;
        final byte[] toStates;
        final double logProposalDensity;

        BranchDraw(int n, double[] fractionalTimes, byte[] toStates, double logProposalDensity) {
            this.n = n;
            this.fractionalTimes = fractionalTimes;
            this.toStates = toStates;
            this.logProposalDensity = logProposalDensity;
        }
    }

    private void drawSubtree(Node node, byte enteringState, double[] exitRate, Random rand,
                              Map<Integer, BranchDraw> draws, Map<Integer, Byte> enteringStates,
                              double[] logQTotal, int[] sHolder) {
        for (Node child : node.getChildren()) {
            double branchLength = child.getLength();
            double lambda = Math.max(exitRate[enteringState] * branchLength, 1e-9);
            BranchDraw draw = drawBranchHistory(enteringState, lambda, rand);
            draws.put(child.getNr(), draw);
            enteringStates.put(child.getNr(), enteringState);
            logQTotal[0] += draw.logProposalDensity;
            sHolder[0] += draw.n;

            byte childEndState = draw.n > 0 ? draw.toStates[draw.n - 1] : enteringState;
            drawSubtree(child, childEndState, exitRate, rand, draws, enteringStates, logQTotal, sHolder);
        }
    }

    private BranchDraw drawBranchHistory(byte enteringState, double lambda, Random rand) {
        double[] poissonPmf = new double[MAX_MUTATIONS_PER_BRANCH + 1];
        double poissonCdfAtMax = 0.0;
        for (int n = 0; n <= MAX_MUTATIONS_PER_BRANCH; n++) {
            poissonPmf[n] = Math.exp(-lambda + n * Math.log(lambda) - logFactorial(n));
            poissonCdfAtMax += poissonPmf[n];
        }

        int n;
        do {
            n = samplePoisson(lambda, rand);
        } while (n >= poissonPmf.length);

        double logQ = Math.log(poissonPmf[n] / poissonCdfAtMax);

        double[] fractions = new double[n];
        byte[] toStates = new byte[n];
        if (n > 0) {
            for (int k = 0; k < n; k++) {
                fractions[k] = rand.nextDouble();
            }
            Arrays.sort(fractions);
            logQ += logFactorial(n) - n * Math.log(3.0);

            byte prev = enteringState;
            for (int k = 0; k < n; k++) {
                byte next = randomOtherState(prev, rand);
                toStates[k] = next;
                prev = next;
            }
        }
        return new BranchDraw(n, fractions, toStates, logQ);
    }

    private static int samplePoisson(double lambda, Random rand) {
        double l = Math.exp(-lambda);
        int k = 0;
        double p = 1.0;
        do {
            k++;
            p *= rand.nextDouble();
        } while (p > l);
        return k - 1;
    }

    private static byte randomOtherState(byte current, Random rand) {
        int choice = rand.nextInt(NUM_STATES - 1);
        int idx = 0;
        for (byte s = 0; s < NUM_STATES; s++) {
            if (s == current) {
                continue;
            }
            if (idx == choice) {
                return s;
            }
            idx++;
        }
        throw new IllegalStateException("unreachable");
    }

    private static double logFactorial(int n) {
        double sum = 0.0;
        for (int k = 2; k <= n; k++) {
            sum += Math.log(k);
        }
        return sum;
    }

    private void applyDraw(MutationStore store, int nodeId, int site, byte enteringState, BranchDraw draw) {
        clearMutations(store, nodeId);
        byte prev = enteringState;
        for (int k = 0; k < draw.n; k++) {
            store.addMutationToNode(nodeId, site, prev, draw.toStates[k], draw.fractionalTimes[k]);
            prev = draw.toStates[k];
        }
    }

    private void clearMutations(MutationStore store, int nodeId) {
        for (int i = store.getMutationCount(nodeId) - 1; i >= 0; i--) {
            store.removeMutation(nodeId, i);
        }
    }

    private int[] nonRootNodeIds(TreeParser tree) {
        return Arrays.stream(tree.getNodesAsArray())
                .filter(node -> !node.isRoot())
                .mapToInt(Node::getNr)
                .toArray();
    }

    private double[] computeExitRates(HKY hky) {
        EigenDecomposition eigen = hky.getEigenDecomposition(null);
        double[] E = eigen.getEigenValues();
        double[] V = eigen.getEigenVectors();
        double[] Vinv = eigen.getInverseEigenVectors();
        double[] exitRate = new double[NUM_STATES];
        for (int s = 0; s < NUM_STATES; s++) {
            double qss = 0.0;
            for (int k = 0; k < NUM_STATES; k++) {
                qss += V[s * NUM_STATES + k] * E[k] * Vinv[k * NUM_STATES + s];
            }
            exitRate[s] = -qss;
        }
        return exitRate;
    }

    // ---- helpers ---------------------------------------------------------------------------

    private Alignment alignment(String[] statesByTaxon) {
        Object[] args = new Object[statesByTaxon.length * 2 + 2];
        for (int i = 0; i < statesByTaxon.length; i++) {
            args[i * 2] = "sequence";
            args[i * 2 + 1] = new Sequence("Taxon" + (i + 1), statesByTaxon[i] + PAD);
        }
        args[args.length - 2] = "dataType";
        args[args.length - 1] = "nucleotide";
        Alignment data = new Alignment();
        data.initByName(args);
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

    private Frequencies frequencies(String values) {
        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", new RealParameter(values));
        return freqs;
    }
}
