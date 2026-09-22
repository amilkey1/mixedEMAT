package mixedemat.likelihood;

import static org.junit.Assert.assertTrue;

import java.util.Arrays;
import java.util.Random;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.likelihood.TreeLikelihood;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.GTR;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.mutations.MutationStore;

/**
 * Cross-checks {@link EmatLikelihood} against the standard Felsenstein/pruning marginal
 * likelihood (computed exactly the way BEAST's own TreeLikelihood does, via
 * {@code SubstitutionModel.getTransitionProbabilities}).
 *
 * <p>{@code EmatLikelihood.calculateLogP()} is <em>not</em> expected to equal the standard
 * marginal likelihood directly: it returns the joint density of the data AND one specific,
 * fully-explicit mutation history (a fixed root state plus every mutation's exact time and
 * destination state on every branch). The standard pruning likelihood is the marginal
 * P(data), obtained by integrating that joint density over every root state and every
 * possible explicit history consistent with the data:
 *
 * <pre>
 *   P(data) = sum over root states r of [ freq(r) * P(r-&gt;obs1, l1) * P(r-&gt;obs2, l2) ]
 *           = sum over r of the integral, over every explicit per-branch mutation history
 *             CONSISTENT WITH THE OBSERVED TIPS, of EmatLikelihood's joint density
 * </pre>
 *
 * <p>{@code EmatLikelihood.calculateLogP()} itself no longer enforces that consistency --
 * the check was intentionally removed for performance (see df75d94, "removed extra check
 * history consistency function to speed things up"), so it now returns a finite density for
 * a history regardless of whether it reproduces the observed tips. This test therefore
 * filters candidate draws against the observed tip states itself before scoring them, rather
 * than relying on {@code calculateLogP()} to return {@code -Infinity} for the inconsistent
 * ones.
 *
 * <p>This test estimates that integral by self-normalized importance sampling: for each of
 * the 4 possible root states, it draws random candidate mutation histories on each branch
 * from an easy-to-evaluate proposal (mutation count ~ truncated Poisson, times ~ sorted
 * uniforms, destination states ~ uniform over the 3 alternatives), evaluates
 * {@code EmatLikelihood.calculateLogP()} on each candidate that reproduces the observed tips
 * (built via real {@link MutationStore} calls, exactly as MCMC operators would), and averages
 * exp(logP)/proposalDensity. Summed over root states, the Monte Carlo estimate should
 * converge to the true marginal likelihood computed independently via matrix exponentials.
 */
public class EmatVsFelsensteinMonteCarloTest {

    private static final int NUM_STATES = 4;
    private static final double POISSON_LAMBDA = 1.0;
    private static final int MAX_MUTATIONS_PER_BRANCH = 10;
    private static final long SEED = 20260826L;
    private static final int TRIALS_PER_ROOT_STATE = 60_000;

    @Test
    public void ematJointDensityIntegratesToStandardMarginalLikelihood() {
        GTR gtr = newGtr();

        double l1 = 0.15;
        double l2 = 0.25;
        byte obs1 = 0; // A -- t1
        byte obs2 = 2; // G -- t2 (forces a real substitution on at least one branch)

        Alignment data = alignment(state(obs1), state(obs2));
        TreeParser tree = tree(data, "(t1:" + l1 + ",t2:" + l2 + "):0.0");

        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", gtr);

        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", data);

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data,
                "tree", tree,
                "siteModel", siteModel,
                "branchRateModel", clock,
                "mutationStore", mutationStore,
                "substitutionModel", gtr,
                "constantSites", false);

        int t1NodeId = leafNodeId(tree, "t1");
        int t2NodeId = leafNodeId(tree, "t2");
        int site = 0;

        // clear whatever MutationStore's own initializer auto-placed
        clearMutations(mutationStore, t1NodeId);
        clearMutations(mutationStore, t2NodeId);

        // ground truth: a plain, unaugmented TreeLikelihood on the same padded alignment --
        // EmatLikelihood.calculateLogP() scores the padding sites too (they're ordinary
        // patterns in the same alignment), so the reference value has to include them as
        // well, the same way the other EmatVsFelsenstein* tests do, or the two aren't
        // comparable
        SiteModel siteModel2 = new SiteModel();
        siteModel2.initByName("substModel", newGtr());
        StrictClockModel clock2 = new StrictClockModel();
        clock2.initByName("clock.rate", new RealParameter("1.0"));
        TreeParser tree2 = tree(data, "(t1:" + l1 + ",t2:" + l2 + "):0.0");
        TreeLikelihood plainLikelihood = new TreeLikelihood();
        plainLikelihood.initByName("data", data, "tree", tree2, "siteModel", siteModel2,
                "branchRateModel", clock2);
        double trueLikelihood = Math.exp(plainLikelihood.calculateLogP());

        // Monte Carlo estimate of the same quantity, built entirely from EmatLikelihood.calculateLogP()
        Random rand = new Random(SEED);
        double[] poissonPmf = new double[MAX_MUTATIONS_PER_BRANCH + 1];
        double poissonCdfAtMax = 0.0;
        for (int n = 0; n <= MAX_MUTATIONS_PER_BRANCH; n++) {
            poissonPmf[n] = Math.exp(-POISSON_LAMBDA + n * Math.log(POISSON_LAMBDA) - logFactorial(n));
            poissonCdfAtMax += poissonPmf[n];
        }

        double totalEstimate = 0.0;
        double totalVariance = 0.0;

        for (byte r = 0; r < NUM_STATES; r++) {
            mutationStore.setRootState(site, r);

            double sumWeight = 0.0;
            double sumWeightSq = 0.0;

            for (int trial = 0; trial < TRIALS_PER_ROOT_STATE; trial++) {
                BranchDraw draw1 = drawBranchHistory(r, rand, poissonPmf, poissonCdfAtMax);
                BranchDraw draw2 = drawBranchHistory(r, rand, poissonPmf, poissonCdfAtMax);

                double weight = 0.0;
                byte end1 = draw1.n > 0 ? draw1.toStates[draw1.n - 1] : r;
                byte end2 = draw2.n > 0 ? draw2.toStates[draw2.n - 1] : r;
                // EmatLikelihood.calculateLogP() no longer rejects a drawn history that fails
                // to reproduce the observed tips -- that check was intentionally removed for
                // performance (see df75d94, "removed extra check history consistency function
                // to speed things up") -- so the importance-sampling estimator has to filter
                // those draws itself to still estimate the data-conditioned marginal
                // likelihood rather than an unconditioned one.
                if (end1 == obs1 && end2 == obs2) {
                    applyDraw(mutationStore, t1NodeId, site, r, draw1);
                    applyDraw(mutationStore, t2NodeId, site, r, draw2);

                    double logDensity = likelihood.calculateLogP();
                    if (!Double.isInfinite(logDensity)) {
                        weight = Math.exp(logDensity - draw1.logProposalDensity - draw2.logProposalDensity);
                    }
                }
                sumWeight += weight;
                sumWeightSq += weight * weight;
            }

            double mean = sumWeight / TRIALS_PER_ROOT_STATE;
            double variance = sumWeightSq / TRIALS_PER_ROOT_STATE - mean * mean;
            totalEstimate += mean;
            totalVariance += Math.max(variance, 0.0) / TRIALS_PER_ROOT_STATE;
        }

        double standardError = Math.sqrt(totalVariance);

        System.out.println("EMAT/Felsenstein Monte Carlo check: true=" + trueLikelihood
                + " estimate=" + totalEstimate + " SE=" + standardError
                + " relativeSE=" + (standardError / trueLikelihood));

        // the estimator should be precise enough to be a meaningful check, not just a wide interval
        assertTrue("Monte Carlo standard error too large relative to the estimate to be a useful check: "
                        + standardError + " vs true value " + trueLikelihood,
                standardError < 0.2 * trueLikelihood);
        assertTrue("EMAT joint density did not integrate (via importance sampling) to the standard "
                        + "marginal likelihood: true=" + trueLikelihood + " estimate=" + totalEstimate
                        + " (" + Math.abs(totalEstimate - trueLikelihood) / standardError + " SEs away)",
                Math.abs(totalEstimate - trueLikelihood) < 4 * standardError);
    }

    // ---- Monte Carlo proposal machinery -------------------------------------------------

    private static final class BranchDraw {
        final int n;
        final double[] fractionalTimes; // sorted, in [0,1]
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
     * Draws a candidate explicit mutation history for one branch: a mutation count from a
     * (truncated) Poisson(1) proposal, mutation times as sorted uniforms, and a chain of
     * destination states each drawn uniformly from the 3 states other than the current one
     * (mirroring the "no self-transition" convention the rest of the codebase uses). Returns
     * the log density of exactly this proposal, with respect to the *fractional* time
     * coordinate -- matching how {@code EmatLikelihood.calculateLogP()} reports density since
     * the Jacobian fix in {@code traverse()} (the {@code + n*log(branchTime)} term correcting
     * for mutation times being stored as a fraction of branch length, not absolute time). No
     * branchLength conversion here: fractions[k] is drawn and used directly as the stored
     * coordinate, so the proposal density and the target density are already with respect to
     * the same measure.
     */
    private BranchDraw drawBranchHistory(byte rootState, Random rand,
                                          double[] poissonPmf, double poissonCdfAtMax) {
        int n;
        do {
            n = samplePoisson(POISSON_LAMBDA, rand);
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

            byte prev = rootState;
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

    private void applyDraw(MutationStore store, int nodeId, int site, byte rootState, BranchDraw draw) {
        clearMutations(store, nodeId);
        byte prev = rootState;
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

    // ---- helpers (mirroring EmatLikelihoodTest's helpers) -------------------------------

    private GTR newGtr() {
        GTR gtr = new GTR();
        gtr.initByName(
                "rateAC", new RealParameter("1.4"),
                "rateAG", new RealParameter("3.0"),
                "rateAT", new RealParameter("0.8"),
                "rateCG", new RealParameter("1.1"),
                "rateCT", new RealParameter("2.6"),
                "rateGT", new RealParameter("1.0"),
                "frequencies", frequencies("0.4 0.15 0.3 0.15"));
        return gtr;
    }

    private int leafNodeId(TreeParser tree, String taxon) {
        for (Node leaf : tree.getExternalNodes()) {
            if (leaf.getID().equals(taxon)) {
                return leaf.getNr();
            }
        }
        throw new IllegalArgumentException("no leaf named " + taxon);
    }

    private String state(byte code) {
        return "ACGT".substring(code, code + 1);
    }

    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment is padded with an all-A, all-C, all-G and all-T column. Both likelihoods being
     * compared see the same padding and score it identically, so the comparison is unaffected.
     */
    private static final String PAD = "ACGT";

    private Alignment alignment(String s1, String s2) {
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("t1", s1 + PAD),
                "sequence", new Sequence("t2", s2 + PAD),
                "dataType", "nucleotide");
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

    private beast.base.evolution.substitutionmodel.Frequencies frequencies(String values) {
        beast.base.evolution.substitutionmodel.Frequencies freqs =
                new beast.base.evolution.substitutionmodel.Frequencies();
        freqs.initByName("frequencies", new RealParameter(values));
        return freqs;
    }

}
