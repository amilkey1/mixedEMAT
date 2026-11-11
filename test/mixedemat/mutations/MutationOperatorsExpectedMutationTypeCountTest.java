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
 * Checks not just the TOTAL expected mutation count (as
 * {@link MutationOperatorsExpectedMutationCountTest} does) but the expected count of each
 * (fromState, toState) TYPE of mutation individually -- i.e. does the real operator suite
 * respect the substitution model's actual relative rates between different state pairs (e.g.
 * HKY's transition/transversion asymmetry via kappa), not just the aggregate mutation rate?
 *
 * <p>Deliberately runs only on the derived-site scenario, not a constant site: as established
 * while investigating {@link MutationOperatorsExpectedMutationCountGtrTest}, a constant site's
 * mutation count sits at a sticky S=0 boundary with very low (~1%) acceptance for the moves that
 * create an excursion away from it, making its empirical mean bursty and statistically fragile
 * even at tens of millions of iterations -- confirmed generic to both HKY and GTR, not a
 * correctness bug (see that investigation's conversation history). A derived site's mutation
 * count is never anchored at that boundary (every site here always has at least 1 real mutation)
 * and converged tightly in both the HKY and GTR expected-count tests, so per-type counts are
 * checked here instead.
 *
 * <p>Even on a derived site, most of the 12 possible ordered state pairs are individually rare
 * (dominated by the single "direct" transition needed to explain the one observed autapomorphy),
 * so this only asserts tightly on that one DOMINANT type (expected count near 1, not rare) and
 * lumps every other type into one aggregate "all other types" bucket, checked with the same
 * generous log-scale tolerance {@code MutationOperatorsExploreFixedTreePosteriorTest} uses for
 * its own rare-tail check -- rather than asserting tightly on each of 11 individually-rare types,
 * which would reproduce the same statistical fragility found for constant sites.
 */
public class MutationOperatorsExpectedMutationTypeCountTest {
    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment here is padded with an all-A, all-C, all-G and all-T column. Nothing in this
     * class asserts a likelihood value, so the padding only has to exist.
     */
    private static final String PAD = "ACGT";


    private static final int NUM_STATES = 4;
    private static final int MAX_MUTATIONS_PER_BRANCH = 10;
    private static final long GROUND_TRUTH_SEED = 20260907L;
    private static final int TRIALS_PER_ROOT_STATE = 300_000;

    private static final long MCMC_SEED = 20260908L;
    private static final int MCMC_ITERATIONS = 4_000_000;
    private static final int BURN_IN = 400_000;

    private static final String FIXED_NEWICK =
            "(((Taxon1:0.1,Taxon2:0.1):0.1,Taxon3:0.1):0.1,Taxon4:0.1);";
    private static final double KAPPA = 2.0;
    private static final String FREQUENCIES = "0.25 0.25 0.25 0.25";
    private static final double CLOCK_RATE = 1.0;

    @Test
    public void operatorsSampleTrueExpectedMutationTypeCounts_DerivedSite() throws Exception {
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter(Double.toString(KAPPA)),
                "frequencies", frequencies(FREQUENCIES));

        String[] tipStates = {"G", "G", "G", "A"};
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

        // ---- ground truth: E[count of each (from,to) type | data] via importance sampling ----
        double[] exitRate = computeExitRates(hky);
        Random rand = new Random(GROUND_TRUTH_SEED);
        double[][] sumWeightedTypeCount = new double[NUM_STATES][NUM_STATES];
        double sumWeight = 0.0;

        for (byte r = 0; r < NUM_STATES; r++) {
            mutationStore.setRootState(site, r);
            for (int trial = 0; trial < TRIALS_PER_ROOT_STATE; trial++) {
                Map<Integer, BranchDraw> draws = new HashMap<>();
                Map<Integer, Byte> enteringStates = new HashMap<>();
                double[] logQTotal = {0.0};
                int[][] typeCount = new int[NUM_STATES][NUM_STATES];
                drawSubtree(tree.getRoot(), r, exitRate, rand, draws, enteringStates, logQTotal, typeCount);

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
                    for (int from = 0; from < NUM_STATES; from++) {
                        for (int to = 0; to < NUM_STATES; to++) {
                            if (from == to || typeCount[from][to] == 0) {
                                continue;
                            }
                            sumWeightedTypeCount[from][to] += weight * typeCount[from][to];
                        }
                    }
                    sumWeight += weight;
                }
            }
        }

        double[][] trueMeanByType = new double[NUM_STATES][NUM_STATES];
        int dominantFrom = -1, dominantTo = -1;
        double dominantMean = -1.0;
        for (int from = 0; from < NUM_STATES; from++) {
            for (int to = 0; to < NUM_STATES; to++) {
                if (from == to) {
                    continue;
                }
                trueMeanByType[from][to] = sumWeightedTypeCount[from][to] / sumWeight;
                if (trueMeanByType[from][to] > dominantMean) {
                    dominantMean = trueMeanByType[from][to];
                    dominantFrom = from;
                    dominantTo = to;
                }
            }
        }
        double trueOtherMean = 0.0;
        for (int from = 0; from < NUM_STATES; from++) {
            for (int to = 0; to < NUM_STATES; to++) {
                if (from == to || (from == dominantFrom && to == dominantTo)) {
                    continue;
                }
                trueOtherMean += trueMeanByType[from][to];
            }
        }
        System.out.println("dominant type = " + name(dominantFrom) + "->" + name(dominantTo)
                + " true mean=" + dominantMean + "; true mean of all other types combined="
                + trueOtherMean);
        for (int from = 0; from < NUM_STATES; from++) {
            for (int to = 0; to < NUM_STATES; to++) {
                if (from == to) continue;
                System.out.println("  TRUE " + name(from) + "->" + name(to) + " = " + trueMeanByType[from][to]);
            }
        }

        // ---- real MCMC: run the actual operators against the actual likelihood -----------
        // fresh MutationStore/EmatLikelihood pair, not a reset of the one the importance-sampling
        // loop above mutated -- see MutationOperatorsExpectedMutationCountTest's class comment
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
        double[][] sumTypeCount = new double[NUM_STATES][NUM_STATES];
        long postBurnInSamples = 0;

        // the handshake BEAST does for the initial state: everything dirty, calculate, accept, clean
        mcmcStore.setEverythingDirty(true);
        TreeOperatorJointInvarianceTest.callOnCalculationNode(mcmcLikelihood, "checkDirtiness");
        double currentLogP = mcmcLikelihood.calculateLogP();
        TreeOperatorJointInvarianceTest.callOnCalculationNode(mcmcLikelihood, "accept");
        mcmcStore.setEverythingDirty(false);
        for (int iter = 1; iter <= MCMC_ITERATIONS; iter++) {
            mcmcStore.store();
            mcmcLikelihood.store();
            int opIndex = Randomizer.nextInt(operators.length);
            double logHastings = operators[opIndex].proposal();

            if (!Double.isInfinite(logHastings)) {
                TreeOperatorJointInvarianceTest.callOnCalculationNode(mcmcLikelihood, "checkDirtiness");
                double proposedLogP = mcmcLikelihood.calculateLogP();
                double logAlpha = (proposedLogP - currentLogP) + logHastings;
                if (Math.log(Randomizer.nextDouble()) < logAlpha) {
                    currentLogP = proposedLogP; // accept
                    TreeOperatorJointInvarianceTest.callOnCalculationNode(mcmcLikelihood, "accept");
                } else {
                    mcmcStore.restore();
                    mcmcLikelihood.restore();
                }
            } else {
                mcmcStore.restore();
                mcmcLikelihood.restore();
            }
            mcmcStore.setEverythingDirty(false);   // BEAST does this after every accept or reject

            if (iter > BURN_IN) {
                addTypeCounts(mcmcStore, nonRootNodeIds, sumTypeCount, site);
                postBurnInSamples++;
            }
        }

        double empiricalDominantMean = sumTypeCount[dominantFrom][dominantTo] / postBurnInSamples;
        double empiricalOtherMean = 0.0;
        for (int from = 0; from < NUM_STATES; from++) {
            for (int to = 0; to < NUM_STATES; to++) {
                if (from == to || (from == dominantFrom && to == dominantTo)) {
                    continue;
                }
                empiricalOtherMean += sumTypeCount[from][to] / postBurnInSamples;
            }
        }
        System.out.println("empirical dominant type mean=" + empiricalDominantMean
                + "; empirical mean of all other types combined=" + empiricalOtherMean);
        for (int from = 0; from < NUM_STATES; from++) {
            for (int to = 0; to < NUM_STATES; to++) {
                if (from == to) continue;
                System.out.println("  EMPIRICAL " + name(from) + "->" + name(to) + " = "
                        + (sumTypeCount[from][to] / postBurnInSamples));
            }
        }

        // dominant type: same tight tolerance as MutationOperatorsExpectedMutationCountTest,
        // since this quantity (near 1, not rare) has the same good statistical behavior the
        // total-S derived-site check already demonstrated
        double dominantTolerance = 0.35 * dominantMean + 0.02;
        double dominantDiff = Math.abs(empiricalDominantMean - dominantMean);
        assertTrue("dominant mutation type (" + name(dominantFrom) + "->" + name(dominantTo)
                        + ") count too far from true posterior mean: true=" + dominantMean
                        + " empirical=" + empiricalDominantMean + " diff=" + dominantDiff
                        + " tolerance=" + dominantTolerance,
                dominantDiff < dominantTolerance);

        // all other types combined: individually rare (each requires an extra round-trip/detour
        // mutation beyond the one direct substitution needed), so -- exactly like
        // MutationOperatorsExploreFixedTreePosteriorTest's S>=2 tail check -- use a generous
        // log-scale tolerance rather than a tight relative one
        assertTrue("chain never sampled any non-dominant mutation type even once, though true "
                        + "mean=" + trueOtherMean + " predicts roughly "
                        + (trueOtherMean * postBurnInSamples) + " expected visits in "
                        + postBurnInSamples + " post-burn-in samples",
                trueOtherMean <= 0.0 || empiricalOtherMean > 0.0);
        if (trueOtherMean > 0.0 && empiricalOtherMean > 0.0) {
            double logRatio = Math.log(empiricalOtherMean) - Math.log(trueOtherMean);
            assertTrue("real operators sampled non-dominant mutation types at a rate too far from "
                            + "the true posterior mean: true=" + trueOtherMean + " empirical="
                            + empiricalOtherMean + " (off by a factor of "
                            + Math.exp(Math.abs(logRatio)) + "x, "
                            + (logRatio < 0 ? "too low" : "too high") + ")",
                    Math.abs(logRatio) < Math.log(3.0));
        }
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
    private void addTypeCounts(MutationStore store, int[] nonRootNodeIds, double[][] sumTypeCount, int site) {
        for (int nodeId : nonRootNodeIds) {
            int count = store.getMutationCount(nodeId);
            for (int i = 0; i < count; i++) {
                if (store.getSiteIndex(nodeId, i) != site) {
                    continue;
                }
                byte from = store.getFromState(nodeId, i);
                byte to = store.getToState(nodeId, i);
                sumTypeCount[from][to]++;
            }
        }
    }

    private String name(int state) {
        return "ACGT".substring(state, state + 1);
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
                              double[] logQTotal, int[][] typeCount) {
        for (Node child : node.getChildren()) {
            double branchLength = child.getLength();
            double lambda = Math.max(exitRate[enteringState] * branchLength, 1e-9);
            BranchDraw draw = drawBranchHistory(enteringState, lambda, rand);
            draws.put(child.getNr(), draw);
            enteringStates.put(child.getNr(), enteringState);
            logQTotal[0] += draw.logProposalDensity;

            byte prev = enteringState;
            for (int k = 0; k < draw.n; k++) {
                typeCount[prev][draw.toStates[k]]++;
                prev = draw.toStates[k];
            }

            byte childEndState = draw.n > 0 ? draw.toStates[draw.n - 1] : enteringState;
            drawSubtree(child, childEndState, exitRate, rand, draws, enteringStates, logQTotal, typeCount);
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
