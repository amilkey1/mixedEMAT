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
import beast.base.evolution.substitutionmodel.HKY;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.mutations.MutationStore;

/**
 * Same cross-check as {@link EmatVsFelsensteinMonteCarloTest}, but run against the actual
 * 16-taxon tree, HKY(kappa), and branch lengths sampled partway through
 * {@code my-tests/simulation/test.xml} (taken directly from
 * {@code my-tests/simulation/test.xml.state}, sample 838999), instead of a small illustrative
 * 2-tip tree. The point is to check that the EMAT augmented-history scheme still integrates
 * (via importance sampling over explicit mutation histories on every branch) to the standard
 * Felsenstein marginal likelihood at the branch lengths/rates actually in play in that
 * simulation -- not just in a toy case where mutation counts and branch lengths are large
 * enough to explore easily.
 *
 * <p>Because the real branch lengths are tiny (~0.004-0.01 substitutions/site) and the tree has
 * 30 non-root edges, a flat Poisson(1) per-branch proposal (as used for the 2-tip toy case)
 * would almost never land on a history consistent with 16 tips of observed data -- the chance
 * of the "no mutation anywhere" history under that mismatched proposal alone is
 * (e^-1)^30 ~ 1e-13. Instead each branch's proposal count is Poisson(exitRate[enteringState] *
 * branchLength) -- i.e. calibrated to the branch's own actual expected mutation count under the
 * real model -- which keeps the importance weights well-behaved (close to the exact natural
 * CTMC forward-simulation density) while still being a valid (not exact) proposal.
 */
public class EmatVsFelsensteinRealisticTreeMonteCarloTest {

    private static final int NUM_STATES = 4;
    private static final int MAX_MUTATIONS_PER_BRANCH = 6;
    private static final long SEED = 20260826L;
    private static final int TRIALS_PER_ROOT_STATE = 100_000;

    // taken verbatim from my-tests/simulation/test.xml.state (sample 838999), with the
    // 0-based leaf indices relabeled to the alignment's taxon names (0 -> Taxon1, ..., 15 -> Taxon16)
    private static final String REAL_NEWICK =
            "((((Taxon1:0.004628539360344806,Taxon2:0.004628539360344806)16:0.007334366746196829,"
            + "(Taxon3:0.005389818929668076,Taxon4:0.005389818929668076)17:0.006573087176873559)"
            + "18:0.0044754448044079485,((Taxon5:0.0050622505821475376,Taxon6:0.0050622505821475376)"
            + "19:0.0045377580548451955,(Taxon7:0.007312638613993396,Taxon8:0.007312638613993396)"
            + "20:0.002287370022999337)21:0.006838342273956851)22:0.008016572101320427,"
            + "(((Taxon9:0.004654788691198761,Taxon10:0.004654788691198761)23:0.004328284825664792,"
            + "(Taxon11:0.004318487490188351,Taxon12:0.004318487490188351)24:0.004664586026675202)"
            + "25:0.005968674912369701,((Taxon13:0.005415942610688841,Taxon14:0.005415942610688841)"
            + "26:0.005050130070345163,(Taxon15:0.005672383042858345,Taxon16:0.005672383042858345)"
            + "27:0.0047936896381756584)28:0.0044856757481992506)29:0.009503174583036757)30:0.0";
    private static final double REAL_KAPPA = 1.0566325762970983;
    private static final String REAL_FREQUENCIES = "0.25 0.25 0.25 0.25";
    private static final double REAL_CLOCK_RATE = 1.0;

    /** site 0 (0-based) of the real alignment: constant, every taxon = G. */
    @Test
    public void constantSiteAtRealisticBranchLengths() {
        String[] states = new String[16];
        Arrays.fill(states, "G");
        runCheck(states);
    }

    /** site 22 (0-based) of the real alignment: every taxon G except Taxon13 = C. */
    @Test
    public void singletonSiteAtRealisticBranchLengths() {
        String[] states = new String[16];
        Arrays.fill(states, "G");
        states[12] = "C"; // Taxon13
        runCheck(states);
    }

    private void runCheck(String[] tipStatesByTaxon) {
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter(Double.toString(REAL_KAPPA)),
                "frequencies", frequencies(REAL_FREQUENCIES));

        Alignment data = alignment(tipStatesByTaxon);
        TreeParser tree = tree(data, REAL_NEWICK);

        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", hky);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter(Double.toString(REAL_CLOCK_RATE)));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", data);

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", mutationStore,
                "substitutionModel", hky, "constantSites", false);

        int site = 0;
        int[] nonRootNodeIds = nonRootNodeIds(tree);
        for (int nodeId : nonRootNodeIds) {
            clearMutations(mutationStore, nodeId);
        }

        // ground truth: a plain, unaugmented TreeLikelihood on the same site/tree/model --
        // exactly what "informativeLikelihood" in test.xml computes for its own sites
        SiteModel siteModel2 = new SiteModel();
        siteModel2.initByName("substModel", hky);
        StrictClockModel clock2 = new StrictClockModel();
        clock2.initByName("clock.rate", new RealParameter(Double.toString(REAL_CLOCK_RATE)));
        TreeParser tree2 = tree(data, REAL_NEWICK);
        TreeLikelihood plainLikelihood = new TreeLikelihood();
        plainLikelihood.initByName("data", data, "tree", tree2, "siteModel", siteModel2,
                "branchRateModel", clock2);
        double trueValue = Math.exp(plainLikelihood.calculateLogP());

        double[] exitRate = computeExitRates(hky);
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
        System.out.println("realistic-tree MC check: true=" + trueValue + " estimate=" + totalEstimate
                + " SE=" + standardError + " sigmas=" + (Math.abs(totalEstimate - trueValue) / standardError));

        assertTrue("Monte Carlo standard error too large to be a useful check: " + standardError,
                standardError < 0.2 * trueValue);
        assertTrue("EMAT joint density did not integrate to the standard marginal likelihood at "
                        + "realistic branch lengths: true=" + trueValue + " estimate=" + totalEstimate,
                Math.abs(totalEstimate - trueValue) < 4 * standardError);
    }

    // ---- whole-tree Monte Carlo proposal machinery ---------------------------------------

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

    /**
     * Recursively draws a candidate history for every branch in the subtree rooted at
     * {@code node}, given the state {@code node} itself enters with. Each branch's mutation
     * count is drawn from Poisson(exitRate[enteringState] * branchLength) -- calibrated to that
     * branch's own real expected mutation count -- truncated (by resampling) at
     * MAX_MUTATIONS_PER_BRANCH.
     */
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

    // proposal density is with respect to the fractional time coordinate, matching
    // EmatLikelihood.calculateLogP()'s density since the Jacobian fix in traverse() -- no
    // branchLength conversion, since fractions[k] is drawn and used directly as the stored
    // coordinate (see EmatVsFelsensteinMonteCarloTest.drawBranchHistory's doc comment)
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
