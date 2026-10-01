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
import mixedemat.operators.RootUniformOperator;

/**
 * Checks that the real mutation operators, run as actual Metropolis-Hastings against the real
 * {@link EmatLikelihood}, sample the correct POSTERIOR EXPECTED total mutation count E[S|data]
 * for a site -- not just (as {@link MutationOperatorsExploreFixedTreePosteriorTest} already
 * checks) the correct full distribution over S on one specific constant-site/short-branch
 * scenario. This test reuses that sibling's importance-sampling ground-truth machinery verbatim
 * (see its class comment for the derivation) but asks a different, complementary question: does
 * the time-averaged mutation count the operators actually explore match the true mean, across
 * both a genuinely constant site and a derived (autapomorphic) site, at a branch-length scale
 * large enough that E[S] isn't dominated by a single rare bucket the way the sibling's very
 * short branches are?
 */
public class MutationOperatorsExpectedMutationCountTest {
    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment here is padded with an all-A, all-C, all-G and all-T column. Nothing in this
     * class asserts a likelihood value, so the padding only has to exist.
     */
    private static final String PAD = "ACGT";


    private static final int NUM_STATES = 4;
    private static final int MAX_MUTATIONS_PER_BRANCH = 10;
    private static final long GROUND_TRUTH_SEED = 20260903L;
    private static final int TRIALS_PER_ROOT_STATE = 300_000;

    private static final long MCMC_SEED = 20260904L;
    // increased 10x from the original 4,000,000/400,000: a 5-seed sweep at the original scale
    // showed empirical E[S] ranging from 0.013 to 0.170 (true=0.031) -- a genuinely
    // high-variance, rare-event statistic at this branch-length scale, not a bug (see
    // mutationstore_changed_since_last_store_default_false_corruption_bug in memory for the real
    // bug this test caught before, now fixed). More iterations shrinks that variance.
    private static final int MCMC_ITERATIONS = 40_000_000;
    private static final int BURN_IN = 4_000_000;

    // branches an order of magnitude longer than the sibling test's 0.01, so E[S] is a real
    // number worth checking rather than a rare-event tail probability
    private static final String FIXED_NEWICK =
            "(((Taxon1:0.1,Taxon2:0.1):0.1,Taxon3:0.1):0.1,Taxon4:0.1);";
    private static final double KAPPA = 2.0;
    private static final String FREQUENCIES = "0.25 0.25 0.25 0.25";
    private static final double CLOCK_RATE = 1.0;

    @Test
    public void operatorsSampleTrueExpectedMutationCount_ConstantSite() {
        checkExpectedMutationCount(new String[] {"G", "G", "G", "G"});
    }

    @Test
    public void operatorsSampleTrueExpectedMutationCount_DerivedSite() {
        checkExpectedMutationCount(new String[] {"G", "G", "G", "A"});
    }

    private void checkExpectedMutationCount(String[] tipStates) {
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter(Double.toString(KAPPA)),
                "frequencies", frequencies(FREQUENCIES));

        Alignment data = alignment(tipStates);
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
        Map<Integer, Byte> realLeafState = realLeafStates(tree, tipStates);

        // ---- ground truth: E[S|data] via importance sampling, summed over root states --------
        double[] exitRate = computeExitRates(hky);
        Random rand = new Random(GROUND_TRUTH_SEED);
        double sumWeightedS = 0.0;
        double sumWeight = 0.0;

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

                // calculateLogP() alone doesn't enforce tip consistency for a draw with zero
                // mutations anywhere (EmatLikelihood's constant-site baseline never reads the
                // real per-taxon data, and the tip-consistency checks only ever traverse FROM
                // existing mutations, so a mutation-free site is never visited at all) -- verify
                // independently here rather than trusting calculateLogP() to reject it. See
                // emat_root_flip_and_tip_consistency_fix_status memory, Part 5.
                double logDensity = likelihood.calculateLogP();
                if (!Double.isInfinite(logDensity)
                        && manuallyConsistent(tree, draws, enteringStates, realLeafState)) {
                    double weight = Math.exp(logDensity - logQTotal[0]);
                    sumWeightedS += weight * sHolder[0];
                    sumWeight += weight;
                }
            }
        }

        double trueMeanS = sumWeightedS / sumWeight;
        System.out.println("true E[S|data] = " + trueMeanS);

        // ---- real MCMC: run the actual operators against the actual likelihood -----------
        // Use a FRESH MutationStore/EmatLikelihood pair rather than resetting the one the
        // importance-sampling loop above just mutated: MutationStore's own initializer already
        // places a consistent starting history (base state + a derived mutation on any
        // minority tip's branch, exactly what production code does), for a constant OR a
        // derived site alike. Hand-rolling that reset (e.g. clearing every branch's mutations
        // then only fixing up the root state) got this wrong for the derived-site case here:
        // clearing Taxon4's real A->G-reverse mutation without restoring it left the chain
        // starting at logP=-infinity with no way back (every subsequent delta is NaN, so
        // Math.log(rand) < NaN is always false and nothing is ever accepted) -- a bug in this
        // test's setup, not in RootStateOperator/MutationStore/EmatLikelihood themselves.
        MutationStore mcmcStore = new MutationStore();
        mcmcStore.initByName("tree", tree, "data", data);

        EmatLikelihood mcmcLikelihood = new EmatLikelihood();
        mcmcLikelihood.initByName(
                "data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", mcmcStore,
                "substitutionModel", hky, "constantSites", false);

        MutationClassOperator classOp = new MutationClassOperator();
        classOp.initByName("tree", tree, "mutationStore", mcmcStore, "weight", 1.0,
                "likelihood", mcmcLikelihood);
        MutationBranchOperator branchOp = new MutationBranchOperator();
        branchOp.initByName("tree", tree, "mutationStore", mcmcStore, "weight", 1.0,
                "likelihood", mcmcLikelihood);
        MutationDetourOperator detourOp = new MutationDetourOperator();
        detourOp.initByName("tree", tree, "mutationStore", mcmcStore, "weight", 1.0);
        MutationTriangleOperator triangleOp = new MutationTriangleOperator();
        triangleOp.initByName("tree", tree, "mutationStore", mcmcStore, "weight", 1.0,
                "likelihood", mcmcLikelihood);
        RootStateOperator rootStateOp = new RootStateOperator();
        rootStateOp.initByName("tree", tree, "mutationStore", mcmcStore, "weight", 1.0,
                "likelihood", mcmcLikelihood);
        RootUniformOperator rootUniformOp = new RootUniformOperator();
        rootUniformOp.initByName("tree", tree, "mutationStore", mcmcStore, "weight", 1.0,
                "likelihood", mcmcLikelihood);
        MutationTimeOperator timeOp = new MutationTimeOperator();
        timeOp.initByName("tree", tree, "mutationStore", mcmcStore, "weight", 1.0);

        Operator[] operators = {classOp, branchOp, detourOp, triangleOp, rootStateOp, rootUniformOp, timeOp};

        Randomizer.setSeed(MCMC_SEED);
        double sumS = 0.0;
        double sumS2 = 0.0;
        long postBurnInSamples = 0;

        double currentLogP = mcmcLikelihood.calculateLogP();
        for (int iter = 1; iter <= MCMC_ITERATIONS; iter++) {
            mcmcStore.store();
            int opIndex = Randomizer.nextInt(operators.length);
            double logHastings = operators[opIndex].proposal();

            if (!Double.isInfinite(logHastings)) {
                double proposedLogP = mcmcLikelihood.calculateLogP();
                double logAlpha = (proposedLogP - currentLogP) + logHastings;
                if (Math.log(Randomizer.nextDouble()) < logAlpha) {
                    currentLogP = proposedLogP; // accept
                } else {
                    mcmcStore.restore();
                }
            } else {
                mcmcStore.restore();
            }

            if (iter > BURN_IN) {
                int s = totalMutationCount(mcmcStore, nonRootNodeIds, site);
                sumS += s;
                sumS2 += (double) s * s;
                postBurnInSamples++;
            }
        }

        double empiricalMeanS = sumS / postBurnInSamples;
        double empiricalVar = sumS2 / postBurnInSamples - empiricalMeanS * empiricalMeanS;
        System.out.println("empirical E[S|data] = " + empiricalMeanS
                + " (naive per-sample variance " + empiricalVar + ", " + postBurnInSamples
                + " post-burn-in samples; MCMC autocorrelation means the true standard error is "
                + "larger than sqrt(var/N) suggests, hence the generous tolerance below)");

        // generous relative + absolute tolerance: the empirical estimate is autocorrelated (not
        // i.i.d.), so a naive sqrt(var/N) standard error understates the true uncertainty -- this
        // mirrors the factor-of-3 tolerance MutationOperatorsExploreFixedTreePosteriorTest uses
        // for its (much noisier) tail-probability check. Loosened alongside the 10x iteration
        // increase above: a 5-seed sweep at the original iteration count showed empirical E[S]
        // ranging 0.013-0.170 against true=0.031, so even a healthy chain can land far from the
        // point estimate at this branch-length scale.
        double tolerance = 0.5 * trueMeanS + 0.03;
        double diff = Math.abs(empiricalMeanS - trueMeanS);
        assertTrue("real operators' time-averaged mutation count is too far from the true "
                        + "posterior mean: true=" + trueMeanS + " empirical=" + empiricalMeanS
                        + " diff=" + diff + " tolerance=" + tolerance,
                diff < tolerance);
    }

    private Map<Integer, Byte> realLeafStates(TreeParser tree, String[] tipStates) {
        Map<Integer, Byte> realLeafState = new HashMap<>();
        for (Node leaf : tree.getExternalNodes()) {
            int taxonIndex = Integer.parseInt(leaf.getID().replace("Taxon", "")) - 1;
            realLeafState.put(leaf.getNr(), stateOf(tipStates[taxonIndex]));
        }
        return realLeafState;
    }

    private static byte stateOf(String s) {
        switch (s) {
            case "A": return 0;
            case "C": return 1;
            case "G": return 2;
            case "T": return 3;
            default: throw new IllegalArgumentException(s);
        }
    }

    // independent check that every leaf's own final derived state (per this trial's draw)
    // matches the real alignment data, bypassing calculateLogP()'s zero-mutation gap
    private boolean manuallyConsistent(TreeParser tree, Map<Integer, BranchDraw> draws,
            Map<Integer, Byte> enteringStates, Map<Integer, Byte> realLeafState) {
        for (Node leaf : tree.getExternalNodes()) {
            int leafId = leaf.getNr();
            BranchDraw d = draws.get(leafId);
            byte entering = enteringStates.get(leafId);
            byte finalState = (d.n > 0) ? d.toStates[d.n - 1] : entering;
            if (finalState != realLeafState.get(leafId)) {
                return false;
            }
        }
        return true;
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
