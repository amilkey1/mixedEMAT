package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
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
import beast.base.inference.StateNode;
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
 * Checks each mutation operator ON ITS OWN for a correct Hastings ratio, by testing that a single
 * Metropolis-Hastings step with that operator leaves the posterior invariant.
 *
 * <p>If an operator's Hastings ratio is right, then starting from a state x drawn from the exact
 * posterior pi and taking ONE accept/reject step (acceptance = likelihood ratio times the
 * operator's own Hastings ratio) gives a state x' that is again distributed as pi. That holds for
 * every operator separately, with no need for the operator to be able to reach the whole state
 * space, which is why sampling from a mix of operators (as the ExpectedMutationCount tests do) can
 * hide an error in one of them.
 *
 * <p>The exact posterior over one site's mutation history on a fixed 4-tip tree is represented with
 * the same self-normalised importance sampler the ExpectedMutationCount tests use as ground truth
 * (weights w_i for histories x_i). For each weighted x_i we take one step to x_i' and accumulate the
 * paired difference of several statistics f: total mutation count, its square, whether the root
 * state is not the tip state, and the mutation count on every branch. Under a correct operator
 * E_pi[f(x')] - E_pi[f(x)] = 0, estimated as sum(w (f(x') - f(x))) / sum(w) with a standard error
 * from the weighted differences. The test fails when any statistic is more than
 * {@code Z_LIMIT} standard errors from zero. Pairing the before and after values removes most of
 * the importance-sampling noise, so the check is much sharper than comparing two separate means.
 *
 * <p>This is a statistical check, not an exact one: a failure means a statistic moved by many
 * standard errors, and a deliberately biased Hastings ratio (an additive offset of a few tenths)
 * does trip it.
 */
public class MutationOperatorStationarityTest {

    private static final int NUM_STATES = 4;
    private static final int MAX_MUTATIONS_PER_BRANCH = 10;
    private static final long GROUND_TRUTH_SEED = 20261001L;
    private static final long OPERATOR_SEED = 20261002L;
    private static final int TRIALS_PER_ROOT_STATE = 1_000_000;
    private static final double Z_LIMIT = 5.0;
    private static final int STEPS_PER_SAMPLE = 20;

    private static final String FIXED_NEWICK =
            "(((Taxon1:0.3,Taxon2:0.3):0.3,Taxon3:0.3):0.3,Taxon4:0.3);";
    private static final double KAPPA = 2.0;
    private static final String FREQUENCIES = "0.25 0.25 0.25 0.25";
    private static final double CLOCK_RATE = 1.0;

    /**
     * Optional additive offset on the operator's log Hastings ratio, to confirm the test notices a
     * wrong ratio: run with -Dstationarity.hastingsOffset=0.3. Zero (no offset) by default.
     */
    private static final double HASTINGS_OFFSET =
            Double.parseDouble(System.getProperty("stationarity.hastingsOffset", "0.0"));

    private static final String[] CONSTANT = {"G", "G", "G", "G"};
    private static final String[] DERIVED = {"G", "G", "G", "A"};

    @Test public void classOperator_constantSite() { check("class", CONSTANT); }
    @Test public void classOperator_derivedSite() { check("class", DERIVED); }
    @Test public void branchOperator_constantSite() { check("branch", CONSTANT); }
    @Test public void branchOperator_derivedSite() { check("branch", DERIVED); }
    @Test public void detourOperator_constantSite() { check("detour", CONSTANT); }
    @Test public void detourOperator_derivedSite() { check("detour", DERIVED); }
    @Test public void triangleOperator_constantSite() { check("triangle", CONSTANT); }
    @Test public void triangleOperator_derivedSite() { check("triangle", DERIVED); }
    @Test public void rootStateOperator_constantSite() { check("rootState", CONSTANT); }
    @Test public void rootStateOperator_derivedSite() { check("rootState", DERIVED); }
    @Test public void rootUniformOperator_constantSite() { check("rootUniform", CONSTANT); }
    @Test public void rootUniformOperator_derivedSite() { check("rootUniform", DERIVED); }
    @Test public void timeOperator_constantSite() { check("time", CONSTANT); }
    @Test public void timeOperator_derivedSite() { check("time", DERIVED); }

    private void check(String which, String[] tipStates) {
        Result result = run(which, tipStates, HASTINGS_OFFSET);
        assertTrue("after undoing a proposal the likelihood differed from the starting state's "
                + result.restoreMismatches + " times (stale cache or incomplete store/restore)",
                result.restoreMismatches == 0);
        assertTrue("operator " + which + " never accepted a move, so the check proves nothing",
                result.accepted > 100);
        assertTrue("operator " + which + " does not leave the posterior invariant: statistic '"
                        + result.worstName + "' moved by z=" + result.worstZ
                        + " standard errors in one step (limit " + Z_LIMIT
                        + "), which points to an incorrect Hastings ratio",
                Math.abs(result.worstZ) < Z_LIMIT);
    }

    /**
     * Confirms the check itself has teeth: a Class operator whose Hastings ratio is deliberately
     * wrong by 0.5 (a factor of about 1.6 in the acceptance probability) must be flagged.
     */
    @Test
    public void deliberatelyWrongHastingsRatioIsDetected() {
        Result result = run("class", CONSTANT, 0.5);
        assertTrue("an offset of 0.5 on the Class operator's log Hastings ratio went unnoticed (worst z="
                        + result.worstZ + " for '" + result.worstName + "')",
                Math.abs(result.worstZ) > Z_LIMIT);
    }

    private static final class Result {
        final double worstZ;
        final String worstName;
        final long accepted;
        final long restoreMismatches;

        Result(double worstZ, String worstName, long accepted, long restoreMismatches) {
            this.worstZ = worstZ;
            this.worstName = worstName;
            this.accepted = accepted;
            this.restoreMismatches = restoreMismatches;
        }
    }

    private Result run(String which, String[] tipStates, double hastingsOffset) {
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter(Double.toString(KAPPA)),
                "frequencies", frequencies(FREQUENCIES));

        Alignment data = alignment(tipStates);
        TreeParser tree = tree(data, FIXED_NEWICK);

        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", hky);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter(Double.toString(CLOCK_RATE)));

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", store,
                "substitutionModel", hky, "constantSites", false);

        Operator op = withOffset(makeOperator(which, tree, store, likelihood), hastingsOffset);

        int site = 0;
        int[] nonRootNodeIds = nonRootNodeIds(tree);
        Map<Integer, Byte> realLeafState = realLeafStates(tree, tipStates);
        byte majority = stateOf("G");

        double[] exitRate = computeExitRates(hky);
        Random rand = new Random(GROUND_TRUTH_SEED);
        Randomizer.setSeed(OPERATOR_SEED);

        int nStats = 3 + nonRootNodeIds.length;
        double sumW = 0.0, sumW2 = 0.0;
        double[] sumWD = new double[nStats];
        double[] sumW2D = new double[nStats];
        double[] sumW2D2 = new double[nStats];
        double[] sumWF = new double[nStats];
        long used = 0, proposed = 0, accepted = 0, restoreMismatches = 0;

        for (byte r = 0; r < NUM_STATES; r++) {
            for (int trial = 0; trial < TRIALS_PER_ROOT_STATE; trial++) {
                Map<Integer, BranchDraw> draws = new HashMap<>();
                Map<Integer, Byte> enteringStates = new HashMap<>();
                double[] logQTotal = {0.0};
                int[] sHolder = {0};
                drawSubtree(tree.getRoot(), r, exitRate, rand, draws, enteringStates, logQTotal, sHolder);

                store.setRootState(site, r);
                for (int nodeId : nonRootNodeIds) {
                    applyDraw(store, nodeId, site, enteringStates.get(nodeId), draws.get(nodeId));
                }
                tagAdjacentReversals(store, nonRootNodeIds);

                double logDensity = likelihood.calculateLogP();
                if (Double.isInfinite(logDensity)
                        || !manuallyConsistent(tree, draws, enteringStates, realLeafState)) {
                    continue;
                }
                double w = Math.exp(logDensity - logQTotal[0]);

                double[] before = features(store, nonRootNodeIds, site, majority);

                // several independent steps from the same x, each started from x again; their
                // mean difference is this sample's contribution (averaging them cuts the noise
                // that comes from the operator's own randomness)
                double[] meanDiff = new double[nStats];
                for (int step = 0; step < STEPS_PER_SAMPLE; step++) {
                    store.store();
                    boolean acceptedStep = false;
                    double logHastings = op.proposal();
                    proposed++;
                    if (!Double.isInfinite(logHastings)) {
                        double proposedLogP = likelihood.calculateLogP();
                        double logAlpha = (proposedLogP - logDensity) + logHastings;
                        acceptedStep = Math.log(Randomizer.nextDouble()) < logAlpha;
                    }

                    // a rejected or impossible proposal leaves the chain at x
                    double[] after = acceptedStep ? features(store, nonRootNodeIds, site, majority) : before;
                    for (int f = 0; f < nStats; f++) {
                        meanDiff[f] += (after[f] - before[f]) / STEPS_PER_SAMPLE;
                    }

                    if (acceptedStep) {
                        accepted++;
                    }
                    // back to x for the next step (a rejected or impossible proposal is undone too)
                    store.restore();

                    // the undo must reproduce x exactly, likelihood included; this also refreshes
                    // the likelihood's caches so the next step starts from a consistent state
                    if (Math.abs(likelihood.calculateLogP() - logDensity) > 1e-6) {
                        restoreMismatches++;
                    }
                }

                used++;
                sumW += w;
                sumW2 += w * w;
                for (int f = 0; f < nStats; f++) {
                    double d = meanDiff[f];
                    sumWD[f] += w * d;
                    sumW2D[f] += w * w * d;
                    sumW2D2[f] += w * w * d * d;
                    sumWF[f] += w * before[f];
                }
            }
        }

        String[] names = new String[nStats];
        names[0] = "S";
        names[1] = "S^2";
        names[2] = "root!=tips";
        for (int i = 0; i < nonRootNodeIds.length; i++) {
            names[3 + i] = "branch" + nonRootNodeIds[i];
        }

        System.out.println("operator=" + which + " tips=" + Arrays.toString(tipStates)
                + " usedSamples=" + used + " proposals=" + proposed + " accepted=" + accepted
                + " restoreMismatches=" + restoreMismatches);
        double worstZ = 0.0;
        String worstName = "";
        for (int f = 0; f < nStats; f++) {
            double d = sumWD[f] / sumW;
            double var = (sumW2D2[f] - 2.0 * d * sumW2D[f] + d * d * sumW2) / (sumW * sumW);
            double se = Math.sqrt(Math.max(var, 0.0));
            double z = se > 0 ? d / se : 0.0;
            System.out.printf("  %-12s E[f]=%.5f  E[f(x')-f(x)]=%+.6f  se=%.6f  z=%+.2f%n",
                    names[f], sumWF[f] / sumW, d, se, z);
            if (Math.abs(z) > Math.abs(worstZ)) {
                worstZ = z;
                worstName = names[f];
            }
        }

        return new Result(worstZ, worstName, accepted, restoreMismatches);
    }

    /** wraps an operator so its returned log Hastings ratio is shifted by a constant */
    private static Operator withOffset(Operator inner, double offset) {
        if (offset == 0.0) {
            return inner;
        }
        return new Operator() {
            @Override
            public void initAndValidate() {
            }

            @Override
            public double proposal() {
                double h = inner.proposal();
                return Double.isInfinite(h) ? h : h + offset;
            }

            @Override
            public List<StateNode> listStateNodes() {
                return inner.listStateNodes();
            }
        };
    }

    private Operator makeOperator(String which, TreeParser tree, MutationStore store, EmatLikelihood likelihood) {
        switch (which) {
            case "class": {
                MutationClassOperator op = new MutationClassOperator();
                op.initByName("tree", tree, "mutationStore", store, "weight", 1.0, "likelihood", likelihood);
                return op;
            }
            case "branch": {
                MutationBranchOperator op = new MutationBranchOperator();
                op.initByName("tree", tree, "mutationStore", store, "weight", 1.0, "likelihood", likelihood);
                return op;
            }
            case "detour": {
                MutationDetourOperator op = new MutationDetourOperator();
                op.initByName("tree", tree, "mutationStore", store, "weight", 1.0);
                return op;
            }
            case "triangle": {
                MutationTriangleOperator op = new MutationTriangleOperator();
                op.initByName("tree", tree, "mutationStore", store, "weight", 1.0, "likelihood", likelihood);
                return op;
            }
            case "rootState": {
                RootStateOperator op = new RootStateOperator();
                op.initByName("tree", tree, "mutationStore", store, "weight", 1.0, "likelihood", likelihood);
                return op;
            }
            case "rootUniform": {
                RootUniformOperator op = new RootUniformOperator();
                op.initByName("tree", tree, "mutationStore", store, "weight", 1.0, "likelihood", likelihood);
                return op;
            }
            case "time": {
                MutationTimeOperator op = new MutationTimeOperator();
                op.initByName("tree", tree, "mutationStore", store, "weight", 1.0);
                return op;
            }
            default:
                throw new IllegalArgumentException(which);
        }
    }

    /** the statistics compared before and after the step */
    private double[] features(MutationStore store, int[] nonRootNodeIds, int site, byte majority) {
        double[] f = new double[3 + nonRootNodeIds.length];
        int s = 0;
        for (int i = 0; i < nonRootNodeIds.length; i++) {
            int count = 0;
            int nodeId = nonRootNodeIds[i];
            for (int k = 0; k < store.getMutationCount(nodeId); k++) {
                if (store.getSiteIndex(nodeId, k) == site) {
                    count++;
                }
            }
            f[3 + i] = count;
            s += count;
        }
        f[0] = s;
        f[1] = (double) s * s;
        f[2] = store.getRootState(site) != majority ? 1.0 : 0.0;
        return f;
    }

    /**
     * Gives a drawn history the tags the operators would have given it: every adjacent same-branch
     * round trip (x to y, then y to x, nothing between) is a tagged pair. Scans each branch in time
     * order, so a chain like x-y-x-y pairs its first two mutations.
     */
    private void tagAdjacentReversals(MutationStore store, int[] nonRootNodeIds) {
        for (int nodeId : nonRootNodeIds) {
            int count = store.getMutationCount(nodeId);
            if (count < 2) {
                continue;
            }
            Integer[] order = new Integer[count];
            for (int i = 0; i < count; i++) {
                order[i] = i;
            }
            final int fn = nodeId;
            Arrays.sort(order, Comparator.comparingDouble(i -> store.getMutationTimes(fn, i)));
            int i = 0;
            while (i + 1 < count) {
                int a = order[i];
                int b = order[i + 1];
                if (store.getFromState(nodeId, a) == store.getToState(nodeId, b)
                        && store.getToState(nodeId, a) == store.getFromState(nodeId, b)
                        && store.getPairPartner(nodeId, a) == -1 && store.getPairPartner(nodeId, b) == -1) {
                    store.tagAsPair(nodeId, a, b);
                    i += 2;
                } else {
                    i++;
                }
            }
        }
    }

    // ---- helpers ---------------------------------------------------------------------------

    private Alignment alignment(String[] statesByTaxon) {
        Object[] args = new Object[statesByTaxon.length * 2 + 2];
        for (int i = 0; i < statesByTaxon.length; i++) {
            args[i * 2] = "sequence";
            args[i * 2 + 1] = new Sequence("Taxon" + (i + 1), statesByTaxon[i]);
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

    private int[] nonRootNodeIds(TreeParser tree) {
        return Arrays.stream(tree.getNodesAsArray())
                .filter(node -> !node.isRoot())
                .mapToInt(Node::getNr)
                .toArray();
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
    // matches the real alignment data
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






}
