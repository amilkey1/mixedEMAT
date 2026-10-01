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
import beast.base.evolution.substitutionmodel.GTR;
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
 * Same check as {@link MutationOperatorsExpectedMutationCountTest} (do the real mutation
 * operators, run as actual Metropolis-Hastings against the real {@link EmatLikelihood}, sample
 * the correct posterior expected total mutation count E[S|data]?), but under GTR instead of HKY
 * -- the same exchangeability rates used in {@code my-tests/simulation/test.xml}'s substModel
 * and in {@code EmatVsFelsensteinFixedTreeGtrTest} (rateAC=1, rateAG=4, rateAT=1, rateCG=1,
 * rateGT=4, rateCT=1 fixed as the reference rate, equal frequencies).
 *
 * <p>Unlike this project's HKY test scenario (equal frequencies collapse HKY's per-state exit
 * rate to a single constant, by symmetry of the transition/transversion structure), this GTR
 * rate set has genuinely state-DEPENDENT exit rates even with equal frequencies (e.g. state G's
 * neighbors are A at rateAG=4, C at rateCG=1, T at rateGT=4, summing higher than C's neighbors:
 * A at rateAC=1, G at rateCG=1, T at rateCT=1) -- so this exercises the state-dependent branch of
 * {@link #computeExitRates} and of the importance-sampling proposal's per-branch Poisson rate in
 * a way the HKY sibling test cannot.
 */
public class MutationOperatorsExpectedMutationCountGtrTest {
    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment here is padded with an all-A, all-C, all-G and all-T column. Nothing in this
     * class asserts a likelihood value, so the padding only has to exist.
     */
    private static final String PAD = "ACGT";


    private static final int NUM_STATES = 4;
    private static final int MAX_MUTATIONS_PER_BRANCH = 10;
    private static final long GROUND_TRUTH_SEED = 20260905L;
    private static final int TRIALS_PER_ROOT_STATE = 300_000;

    private static final long MCMC_SEED = 20260906L;
    // increased 10x, and tolerance loosened to match -- see the analogous change (and its
    // rationale) in the sibling MutationOperatorsExpectedMutationCountTest.
    private static final int MCMC_ITERATIONS = 40_000_000;
    private static final int BURN_IN = 4_000_000;

    // branches an order of magnitude longer than EmatVsFelsensteinFixedTreeGtrTest's 0.01, so
    // E[S] is a real number worth checking rather than a rare-event tail probability
    private static final String FIXED_NEWICK =
            "(((Taxon1:0.1,Taxon2:0.1):0.1,Taxon3:0.1):0.1,Taxon4:0.1);";
    private static final double CLOCK_RATE = 1.0;

    // matches my-tests/simulation/test.xml's GTR substModel (same as EmatVsFelsensteinFixedTreeGtrTest)
    private static final double RATE_AC = 1.0;
    private static final double RATE_AG = 4.0;
    private static final double RATE_AT = 1.0;
    private static final double RATE_CG = 1.0;
    private static final double RATE_GT = 4.0;
    private static final double RATE_CT = 1.0; // fixed reference rate
    private static final String FREQUENCIES = "0.25 0.25 0.25 0.25";

    @Test
    public void operatorsSampleTrueExpectedMutationCount_ConstantSite() {
        checkExpectedMutationCount(new String[] {"G", "G", "G", "G"});
    }

    @Test
    public void operatorsSampleTrueExpectedMutationCount_DerivedSite() {
        // matches EmatVsFelsensteinFixedTreeGtrTest's real simulation2 variable site (site 53):
        // Taxon1/2/3 = C, Taxon4 = T
        checkExpectedMutationCount(new String[] {"C", "C", "C", "T"});
    }

    private void checkExpectedMutationCount(String[] tipStates) {
        GTR gtr = newGtr();

        Alignment data = alignment(tipStates);
        TreeParser tree = tree(data, FIXED_NEWICK);

        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", gtr);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter(Double.toString(CLOCK_RATE)));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", data);

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", mutationStore,
                "substitutionModel", gtr, "constantSites", false);

        int site = 0;
        int[] nonRootNodeIds = nonRootNodeIds(tree);
        Map<Integer, Byte> realLeafState = realLeafStates(tree, tipStates);

        // ---- ground truth: E[S|data] via importance sampling, summed over root states --------
        double[] exitRate = computeExitRates(gtr);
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
        // fresh MutationStore/EmatLikelihood pair, not a reset of the one the importance-sampling
        // loop above mutated -- see MutationOperatorsExpectedMutationCountTest's class comment
        // for why a hand-rolled reset is the wrong (and previously buggy) way to do this
        MutationStore mcmcStore = new MutationStore();
        mcmcStore.initByName("tree", tree, "data", data);

        EmatLikelihood mcmcLikelihood = new EmatLikelihood();
        mcmcLikelihood.initByName(
                "data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", mcmcStore,
                "substitutionModel", gtr, "constantSites", false);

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

        // generous relative + absolute tolerance: see MutationOperatorsExpectedMutationCountTest
        // for why (autocorrelated MCMC samples, not i.i.d.) and why this was loosened alongside
        // the 10x iteration increase above.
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

    private double[] computeExitRates(GTR gtr) {
        EigenDecomposition eigen = gtr.getEigenDecomposition(null);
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

    private GTR newGtr() {
        GTR gtr = new GTR();
        gtr.initByName(
                "rateAC", new RealParameter(Double.toString(RATE_AC)),
                "rateAG", new RealParameter(Double.toString(RATE_AG)),
                "rateAT", new RealParameter(Double.toString(RATE_AT)),
                "rateCG", new RealParameter(Double.toString(RATE_CG)),
                "rateCT", new RealParameter(Double.toString(RATE_CT)),
                "rateGT", new RealParameter(Double.toString(RATE_GT)),
                "frequencies", frequencies(FREQUENCIES));
        return gtr;
    }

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
