package mixedemat.likelihood;

import static org.junit.Assert.assertTrue;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.Random;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.likelihood.TreeLikelihood;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.EigenDecomposition;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.GTR;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.mutations.MutationStore;

/**
 * Same check as {@link EmatVsFelsensteinFixedTreeTest} (fixed simulation2 tree, real
 * constant/variable sites, Jacobian-aware fractional-time proposal density), but under GTR
 * instead of HKY -- the same GTR exchangeability rates used in
 * {@code my-tests/simulation/test.xml}'s substModel (rateAC=1, rateAG=4, rateAT=1, rateCG=1,
 * rateGT=4, rateCT=1 fixed as the reference rate, equal frequencies) -- to confirm the Jacobian
 * fix holds for a substitution model with state-dependent exit rates, not just HKY's simpler
 * transition/transversion structure.
 *
 * <p>simulation2's own {@code test.xml}/{@code core-test.xml} still use HKY, not GTR -- this
 * test reuses simulation2's real fixed tree and real site patterns, just substitutes GTR as a
 * "what if" check, the same way {@link EmatVsFelsensteinMonteCarloTest} used an arbitrary fixed
 * GTR rate set on a synthetic 2-tip tree.
 */
public class EmatVsFelsensteinFixedTreeGtrTest {

    private static final int NUM_STATES = 4;
    private static final int MAX_MUTATIONS_PER_BRANCH = 6;
    private static final long SEED = 20260828L;
    private static final int TRIALS_PER_ROOT_STATE = 100_000;

    private static final String FIXED_NEWICK =
            "(((Taxon1:0.01,Taxon2:0.01):0.01,Taxon3:0.01):0.01,Taxon4:0.01);";
    private static final double CLOCK_RATE = 1.0;

    // matches my-tests/simulation/test.xml's GTR substModel
    private static final double RATE_AC = 1.0;
    private static final double RATE_AG = 4.0;
    private static final double RATE_AT = 1.0;
    private static final double RATE_CG = 1.0;
    private static final double RATE_GT = 4.0;
    private static final double RATE_CT = 1.0; // fixed reference rate
    private static final String FREQUENCIES = "0.25 0.25 0.25 0.25";

    /** site 0 (0-based) of the real simulation2 alignment: constant, every taxon = G. */
    @Test
    public void constantSiteOnFixedSimulation2TreeUnderGtr() {
        runCheck(new String[] {"G", "G", "G", "G"});
    }

    /** site 53 (0-based) of the real simulation2 alignment: Taxon1/2/3 = C, Taxon4 = T. */
    @Test
    public void variableSiteOnFixedSimulation2TreeUnderGtr() {
        runCheck(new String[] {"C", "C", "C", "T"});
    }

    private void runCheck(String[] tipStatesByTaxon) {
        GTR gtr = newGtr();

        Alignment data = alignment(tipStatesByTaxon);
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
        for (int nodeId : nonRootNodeIds) {
            clearMutations(mutationStore, nodeId);
        }

        // ground truth: a plain, unaugmented TreeLikelihood on the same fixed tree, under GTR
        GTR gtr2 = newGtr();
        SiteModel siteModel2 = new SiteModel();
        siteModel2.initByName("substModel", gtr2);
        StrictClockModel clock2 = new StrictClockModel();
        clock2.initByName("clock.rate", new RealParameter(Double.toString(CLOCK_RATE)));
        TreeParser tree2 = tree(data, FIXED_NEWICK);
        TreeLikelihood plainLikelihood = new TreeLikelihood();
        plainLikelihood.initByName("data", data, "tree", tree2, "siteModel", siteModel2,
                "branchRateModel", clock2);
        double trueValue = Math.exp(plainLikelihood.calculateLogP());

        double[] exitRate = computeExitRates(gtr);
        Map<Integer, Byte> expectedTipState = expectedTipStates(tree, tipStatesByTaxon);

        Random rand = new Random(SEED);
        double totalEstimate = 0.0;
        double totalVariance = 0.0;

        for (byte r = 0; r < NUM_STATES; r++) {
            mutationStore.setRootState(site, r);

            double sumWeight = 0.0;
            double sumWeightSq = 0.0;

            for (int trial = 0; trial < TRIALS_PER_ROOT_STATE; trial++) {
                Map<Integer, BranchDraw> draws = new HashMap<>();
                Map<Integer, Byte> enteringStates = new HashMap<>();
                double[] logQTotal = {0.0};
                drawSubtree(tree.getRoot(), r, exitRate, rand, draws, enteringStates, logQTotal);

                double weight = 0.0;
                if (isConsistentWithTips(expectedTipState, enteringStates, draws)) {
                    for (int nodeId : nonRootNodeIds) {
                        applyDraw(mutationStore, nodeId, site, enteringStates.get(nodeId), draws.get(nodeId));
                    }

                    double logDensity = likelihood.calculateLogP();
                    if (!Double.isInfinite(logDensity)) {
                        weight = Math.exp(logDensity - logQTotal[0]);
                    }
                }
                sumWeight += weight;
                sumWeightSq += weight * weight;
            }

            double mean = sumWeight / TRIALS_PER_ROOT_STATE;
            double variance = Math.max(sumWeightSq / TRIALS_PER_ROOT_STATE - mean * mean, 0.0);
            totalEstimate += mean;
            totalVariance += variance / TRIALS_PER_ROOT_STATE;
        }

        double standardError = Math.sqrt(totalVariance);
        System.out.println("fixed-tree GTR MC check: true=" + trueValue + " estimate=" + totalEstimate
                + " SE=" + standardError + " sigmas=" + (Math.abs(totalEstimate - trueValue) / standardError));

        assertTrue("Monte Carlo standard error too large to be a useful check: " + standardError,
                standardError < 0.2 * trueValue);
        assertTrue("EMAT joint density did not integrate to the standard marginal likelihood on the "
                        + "fixed simulation2 tree under GTR: true=" + trueValue + " estimate=" + totalEstimate,
                Math.abs(totalEstimate - trueValue) < 4 * standardError);
    }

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

    // ---- whole-tree Monte Carlo proposal machinery ---------------------------------------
    // (identical to EmatVsFelsensteinFixedTreeTest -- proposal density is w.r.t. the fractional
    // time coordinate, matching EmatLikelihood.calculateLogP()'s density post Jacobian fix)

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
                              double[] logQTotal) {
        for (Node child : node.getChildren()) {
            double branchLength = child.getLength();
            double lambda = Math.max(exitRate[enteringState] * branchLength, 1e-9);
            BranchDraw draw = drawBranchHistory(enteringState, lambda, rand);
            draws.put(child.getNr(), draw);
            enteringStates.put(child.getNr(), enteringState);
            logQTotal[0] += draw.logProposalDensity;

            byte childEndState = draw.n > 0 ? draw.toStates[draw.n - 1] : enteringState;
            drawSubtree(child, childEndState, exitRate, rand, draws, enteringStates, logQTotal);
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

    private Map<Integer, Byte> expectedTipStates(TreeParser tree, String[] tipStatesByTaxon) {
        Map<Integer, Byte> expected = new HashMap<>();
        for (int i = 0; i < tipStatesByTaxon.length; i++) {
            String taxon = "Taxon" + (i + 1);
            for (Node leaf : tree.getExternalNodes()) {
                if (leaf.getID().equals(taxon)) {
                    expected.put(leaf.getNr(), (byte) "ACGT".indexOf(tipStatesByTaxon[i]));
                    break;
                }
            }
        }
        return expected;
    }

    /**
     * EmatLikelihood.calculateLogP() no longer rejects a drawn history that fails to
     * reproduce the observed tips -- that check was intentionally removed for performance
     * (see df75d94, "removed extra check history consistency function to speed things up")
     * -- so the importance-sampling estimator has to filter those draws itself to still
     * estimate the data-conditioned marginal likelihood rather than an unconditioned one.
     */
    private boolean isConsistentWithTips(Map<Integer, Byte> expectedTipState,
            Map<Integer, Byte> enteringStates, Map<Integer, BranchDraw> draws) {
        for (Map.Entry<Integer, Byte> entry : expectedTipState.entrySet()) {
            BranchDraw draw = draws.get(entry.getKey());
            byte endState = draw.n > 0 ? draw.toStates[draw.n - 1] : enteringStates.get(entry.getKey());
            if (endState != entry.getValue()) {
                return false;
            }
        }
        return true;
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

    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment is padded with an all-A, all-C, all-G and all-T column. Both likelihoods being
     * compared see the same padding and score it identically, so the comparison is unaffected.
     */
    private static final String PAD = "ACGT";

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
