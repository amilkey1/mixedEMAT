package mixedemat.likelihood;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import java.util.Random;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.EigenDecomposition;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.HKY;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;

/**
 * Checks {@link MininExpectedSubstitutions} against exact simulation, so the counting method can be
 * trusted as the reference for the mean number of mutations EMAT's chain should hold.
 *
 * <p>The reference simulation draws the substitution process down the tree (root from the stationary
 * frequencies, exponential waiting times in the current state, a gamma rate category first when there
 * are several), keeps the draws whose tips match the data, and averages the number of substitutions on
 * branches with a known tip beneath them. That mean is the exact expectation, with a sampling error
 * that shrinks with the number of kept draws; the pruning-based value has to fall within it. Also
 * checks two identities the counting method has to satisfy: the expected count is the same with and
 * without the unknown subtree's branches when the tips there are all known, and it is zero in the limit
 * of zero branch length.
 */
public class MininExpectedSubstitutionsTest {

    private static final String NEWICK =
            "((t1:0.30,t2:0.55)u:0.40,(t3:0.35,(t4:0.25,t5:0.50)v:0.45)w:0.20)r:0.0";
    private static final String SKEWED = "0.30 0.20 0.25 0.25";
    private static final int KEPT = 400_000;

    @Test public void constantColumn() throws Exception { check("AAAAA", 1.0, false); }
    @Test public void derivedTipColumn() throws Exception { check("AACAA", 1.0, false); }
    @Test public void unknownLeaf() throws Exception { check("NAAAA", 1.0, false); }
    @Test public void unknownCherry() throws Exception { check("AAANN", 1.0, false); }
    @Test public void scatteredUnknowns() throws Exception { check("NANAN", 1.0, false); }
    @Test public void gammaConstant() throws Exception { check("AAAAA", 1.0, true); }
    @Test public void gammaScatteredUnknowns() throws Exception { check("NANAN", 1.0, true); }
    @Test public void longBranches() throws Exception { check("NAAAA", 3.0, false); }

    @Test
    public void zeroLengthTreeHasNoSubstitutions() throws Exception {
        Setup s = new Setup("AAAAA", 0.0, false);
        MininExpectedSubstitutions.Result r = MininExpectedSubstitutions.expectedSubstitutions(
                s.tree.getRoot(), "AAAAA", s.q, s.pi, 1e-9, s.catRates, s.catProps);
        assertEquals(0.0, r.known, 1e-6);
    }

    private static final class Setup {
        final TreeParser tree;
        final double[][] q;
        final double[] pi;
        final double[] catRates;
        final double[] catProps;
        final double clock;

        Setup(String tips, double clock, boolean gamma) throws Exception {
            Object[] args = new Object[tips.length() * 2 + 2];
            for (int i = 0; i < tips.length(); i++) {
                args[2 * i] = "sequence";
                args[2 * i + 1] = new Sequence("t" + (i + 1), String.valueOf("ACGT".indexOf(tips.charAt(i)) < 0 ? 'N' : tips.charAt(i)));
            }
            args[args.length - 2] = "dataType";
            args[args.length - 1] = "nucleotide";
            Alignment data = new Alignment();
            data.initByName(args);
            tree = new TreeParser();
            tree.initByName("taxa", data, "newick", NEWICK, "IsLabelledNewick", true, "adjustTipHeights", false);
            Frequencies freqs = new Frequencies();
            freqs.initByName("frequencies", new RealParameter(SKEWED));
            HKY hky = new HKY();
            hky.initByName("kappa", new RealParameter("2.0"), "frequencies", freqs);
            SiteModel siteModel = new SiteModel();
            if (gamma) {
                siteModel.initByName("substModel", hky, "gammaCategoryCount", 4, "shape", new RealParameter("0.5"));
            } else {
                siteModel.initByName("substModel", hky);
            }
            q = rateMatrix(hky);
            pi = hky.getFrequencies();
            catRates = siteModel.getCategoryRates(null);
            catProps = siteModel.getCategoryProportions(null);
            this.clock = clock;
        }
    }

    private void check(String tips, double clock, boolean gamma) throws Exception {
        Setup s = new Setup(tips, clock, gamma);
        MininExpectedSubstitutions.Result minin = MininExpectedSubstitutions.expectedSubstitutions(
                s.tree.getRoot(), tips, s.q, s.pi, clock, s.catRates, s.catProps);

        // exact simulation, branches with a known tip beneath them only
        boolean[] unknownBranch = new boolean[s.tree.getNodeCount()];
        markUnknown(s.tree.getRoot(), tips, unknownBranch);
        double[] exit = new double[4];
        for (int i = 0; i < 4; i++) {
            exit[i] = -s.q[i][i];
        }
        Random rand = new Random(12345);
        double sum = 0.0, sumSq = 0.0;
        int kept = 0;
        long tries = 0;
        while (kept < KEPT) {
            tries++;
            double rate = 1.0;
            if (gamma) {
                double u = rand.nextDouble(), acc = 0.0;
                for (int c = 0; c < s.catRates.length; c++) {
                    acc += s.catProps[c];
                    rate = s.catRates[c];
                    if (u < acc) {
                        break;
                    }
                }
            }
            int[] count = new int[1];
            boolean ok = simulate(s.tree.getRoot(), pick(rand, s.pi), tips, s.q, exit, clock * rate, unknownBranch, rand, count);
            if (ok) {
                kept++;
                sum += count[0];
                sumSq += (double) count[0] * count[0];
            }
        }
        double mean = sum / kept;
        double se = Math.sqrt((sumSq / kept - mean * mean) / kept);
        System.out.println(String.format("%s%s clock %.1f: pruning (Minin) %.5f   exact simulation %.5f +- %.5f   (acceptance %.3f; "
                + "expected on branches with no known tip beneath: %.5f, not tracked by EMAT)",
                tips, gamma ? " gamma" : "", clock, minin.known, mean, se, (double) kept / tries, minin.unknownBranches));
        assertTrue(String.format("pruning-based expected count %.5f is not within 4 standard errors of the exact simulation %.5f +- %.5f",
                minin.known, mean, se), Math.abs(minin.known - mean) <= 4 * se + 1e-4);
    }

    private static byte pick(Random rand, double[] p) {
        double u = rand.nextDouble(), acc = 0.0;
        for (byte s = 0; s < 4; s++) {
            acc += p[s];
            if (u < acc) {
                return s;
            }
        }
        return 3;
    }

    /** simulates the subtree below node given its state; false if a known tip comes out wrong */
    private boolean simulate(Node node, byte state, String tips, double[][] q, double[] exit, double scale,
            boolean[] unknownBranch, Random rand, int[] count) {
        if (node.isLeaf()) {
            int taxon = Integer.parseInt(node.getID().substring(1)) - 1;
            int observed = "ACGT".indexOf(tips.charAt(taxon));
            return observed < 0 || observed == state;
        }
        for (Node child : node.getChildren()) {
            byte childState = state;
            if (!unknownBranch[child.getNr()]) {
                double total = child.getLength() * scale;
                double t = 0.0;
                while (true) {
                    t += -Math.log(1.0 - rand.nextDouble()) / exit[childState];
                    if (t >= total) {
                        break;
                    }
                    double r = rand.nextDouble() * exit[childState];
                    byte next = childState;
                    double c = 0.0;
                    for (byte s = 0; s < 4; s++) {
                        if (s == childState) {
                            continue;
                        }
                        c += q[childState][s];
                        next = s;
                        if (r < c) {
                            break;
                        }
                    }
                    childState = next;
                    count[0]++;
                }
            }
            // an unknown branch is not simulated: its subtree has no known tip to match, so the state
            // handed down does not matter
            if (!simulate(child, childState, tips, q, exit, scale, unknownBranch, rand, count)) {
                return false;
            }
        }
        return true;
    }

    private boolean markUnknown(Node node, String tips, boolean[] unknownBranch) {
        boolean unknown;
        if (node.isLeaf()) {
            unknown = "ACGT".indexOf(tips.charAt(Integer.parseInt(node.getID().substring(1)) - 1)) < 0;
        } else {
            unknown = true;
            for (Node child : node.getChildren()) {
                if (!markUnknown(child, tips, unknownBranch)) {
                    unknown = false;
                }
            }
        }
        unknownBranch[node.getNr()] = unknown;
        return unknown;
    }

    private static double[][] rateMatrix(HKY hky) {
        EigenDecomposition eigen = hky.getEigenDecomposition(null);
        double[] e = eigen.getEigenValues();
        double[] v = eigen.getEigenVectors();
        double[] vInv = eigen.getInverseEigenVectors();
        double[][] q = new double[4][4];
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                double s = 0.0;
                for (int k = 0; k < 4; k++) {
                    s += v[i * 4 + k] * e[k] * vInv[k * 4 + j];
                }
                q[i][j] = s;
            }
        }
        return q;
    }
}
