package mixedemat.likelihood;

import static org.junit.Assert.assertEquals;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.JukesCantor;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.mutations.MutationStore;

/**
 * Hand-checkable regression test for {@code +G} active-site marginalization
 * ({@code EmatLikelihood.computeLogPForMutationsWithGamma}/{@code traverseWithGamma}). The
 * expected value in each test is computed independently (plain per-branch, per-category
 * accumulation, log-sum-exp taken once at the end) using the real category rates/proportions from
 * the same {@code SiteModel} the production code uses -- it never calls the production
 * traversal, so it can't share its bugs.
 */
public class EmatGammaActiveSiteMarginalizationTest {

    private static final double DELTA = 1e-9;

    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so that
     * non-constant patterns can be folded onto the one for their majority state. These little
     * hand-built alignments do not contain all four, so every one is padded with an all-A,
     * all-C, all-G and all-T column. They are ordinary observed constant sites, so each
     * expected value below adds what they contribute.
     */
    private static final String PAD = "ACGT";
    private static final byte A = 0;
    private static final byte C = 1;

    /** Two-leaf tree; round-trip mutation pair on Taxon A's branch only. */
    @Test
    public void twoLeafRoundTripMatchesIndependentMixtureReference() {
        String newick = "(TaxonA:1.0,TaxonB:1.0);";
        SiteModel siteModel = gammaSiteModel(2, 0.5);

        double logP = calculateLogP(newick, siteModel,
                mutation("TaxonA", 0.3, A, C),
                mutation("TaxonA", 0.7, C, A));

        // one branch (TaxonA) carries the round trip, the other (TaxonB) is a plain
        // zero-mutation branch of length 1.0
        double[] rates = siteModel.getCategoryRates(null);
        double[] proportions = siteModel.getCategoryProportions(null);
        double expected = referenceLogP(rates, proportions, /* branchesWithoutMutation */ 1)
                + paddingLogP(siteModel, newick);

        assertEquals(expected, logP, DELTA);
    }

    /**
     * Three-leaf tree; round-trip mutation pair on X->TaxonB only. TaxonA and TaxonC's branches,
     * plus root->X, are all zero-mutation -- the site must inherit their accumulated group total
     * at the moment it diverges on X->TaxonB.
     */
    @Test
    public void threeLeafRoundTripOnInternalChildInheritsGroupPrefix() {
        String newick = "(TaxonA:1.0,(TaxonB:1.0,TaxonC:1.0):1.0);";
        SiteModel siteModel = gammaSiteModel(2, 0.5);

        double logP = calculateLogP(newick, siteModel,
                mutation("TaxonB", 0.3, A, C),
                mutation("TaxonB", 0.7, C, A));

        // three zero-mutation branches (root->TaxonA, root->X, X->TaxonC) plus the one round-trip
        // branch (X->TaxonB) -- all length 1.0
        double[] rates = siteModel.getCategoryRates(null);
        double[] proportions = siteModel.getCategoryProportions(null);
        double expected = referenceLogP(rates, proportions, /* branchesWithoutMutation */ 3)
                + paddingLogP(siteModel, newick);

        assertEquals(expected, logP, DELTA);
    }

    /** Sanity check: with a single category (no +G), the gamma path must fall through unchanged. */
    @Test
    public void singleCategoryMatchesPlainSingleRateFormula() {
        String newick = "(TaxonA:1.0,TaxonB:1.0);";
        SiteModel siteModel = gammaSiteModel(1, 0.5); // gammaCategoryCount <= 1 => single category, rate 1.0

        double logP = calculateLogP(newick, siteModel,
                mutation("TaxonA", 0.3, A, C),
                mutation("TaxonA", 0.7, C, A));

        // JC69, exitRate=1, off-diagonal=1/3, single category (rate 1.0, proportion 1.0):
        // round-trip branch (length 1.0) + one plain zero-mutation branch (length 1.0)
        double logFreq = Math.log(0.25);
        double logOffDiag = Math.log(1.0 / 3.0);
        double roundTripBranch = -1.0 + 2 * logOffDiag; // r=1.0, so 2*log(r)=0
        double plainBranch = -1.0;
        double expected = logFreq + roundTripBranch + plainBranch
                + paddingLogP(siteModel, newick);

        assertEquals(expected, logP, DELTA);
    }

    /**
     * Two active sites (different site indices, both starting in the same state) diverging on
     * different branches under the same internal node, plus a branch processed only after BOTH
     * sites have already diverged. Specifically targets the fixed indexing bug where the
     * zero-mutation-branch "already diverged" update wrote into {@code siteTotal[state]} instead
     * of {@code siteTotal[site]} -- with two different site indices sharing the same state (0),
     * that bug would corrupt one site's total using the other's, or silently drop a contribution.
     *
     * <p>Tree: {@code (TaxonA:1.0,((TaxonB:1.0,TaxonC:1.0):1.0,TaxonD:1.0):1.0)}. Site 0 round-trips
     * on X->TaxonB; site 1 round-trips on X->TaxonC (different timing, so the two sites' histories
     * aren't accidentally identical). Y->TaxonD is a zero-mutation branch processed as a sibling of
     * X, strictly after both sites have diverged in X's subtree -- every active site still needs a
     * contribution from it.
     */
    @Test
    public void multipleActiveSitesWithDifferentIndicesMatchIndependentReference() {
        String newick = "(TaxonA:1.0,((TaxonB:1.0,TaxonC:1.0):1.0,TaxonD:1.0):1.0);";
        SiteModel siteModel = gammaSiteModel(2, 0.5);

        double logP = calculateLogP(newick, siteModel, 2,
                mutation(0, "TaxonB", 0.3, A, C),
                mutation(0, "TaxonB", 0.7, C, A),
                mutation(1, "TaxonC", 0.2, A, C),
                mutation(1, "TaxonC", 0.6, C, A));

        // each site sees 5 zero-mutation branches (root->TaxonA, root->Y, Y->X, Y->TaxonD, and the
        // OTHER site's own round-trip branch, which carries no mutation for THIS site) plus its own
        // round-trip branch -- symmetric between the two sites, so the total is twice one site's value
        double[] rates = siteModel.getCategoryRates(null);
        double[] proportions = siteModel.getCategoryProportions(null);
        double expected = 2 * referenceLogP(rates, proportions, /* branchesWithoutMutation */ 5)
                + paddingLogP(siteModel, newick);

        assertEquals(expected, logP, DELTA);
    }

    // ---- independent reference (JC69: exitRate=1, off-diagonal rate=1/3, freq=0.25 everywhere) --

    /** What the four padding columns contribute: constant, fully observed, over the whole tree. */
    private static double paddingLogP(SiteModel siteModel, String newick) {
        double[] rates = siteModel.getCategoryRates(null);
        double[] proportions = siteModel.getCategoryProportions(null);
        return PAD.length() * referenceConstantLogP(rates, proportions, totalBranchLength(newick));
    }

    /** A single constant, fully observed site: log(freq) + the mixture over categories. */
    private static double referenceConstantLogP(double[] rates, double[] proportions,
                                                double totalBranchLength) {
        double logFreq = Math.log(0.25);
        int numCat = rates.length;
        double max = Double.NEGATIVE_INFINITY;
        double[] terms = new double[numCat];
        for (int c = 0; c < numCat; c++) {
            terms[c] = Math.log(proportions[c]) + (-1.0 * totalBranchLength * rates[c]);
            if (terms[c] > max) max = terms[c];
        }
        double sumExp = 0.0;
        for (int c = 0; c < numCat; c++) sumExp += Math.exp(terms[c] - max);
        return logFreq + max + Math.log(sumExp);
    }

    private static double totalBranchLength(String newick) {
        double total = 0.0;
        java.util.regex.Matcher m = java.util.regex.Pattern.compile(":([0-9.]+)").matcher(newick);
        while (m.find()) {
            total += Double.parseDouble(m.group(1));
        }
        return total;
    }

    private static double referenceLogP(double[] rates, double[] proportions, int branchesWithoutMutation) {
        double logFreq = Math.log(0.25);
        double logOffDiag = Math.log(1.0 / 3.0);
        int numCat = rates.length;
        double max = Double.NEGATIVE_INFINITY;
        double[] terms = new double[numCat];
        for (int c = 0; c < numCat; c++) {
            double r = rates[c];
            // round-trip branch (length 1.0): two events at fractions 0.3, 0.7, plus final segment
            double roundTripBranch = -1.0 * r + 2 * logOffDiag + 2 * Math.log(r);
            // each plain zero-mutation branch (length 1.0): -exitRate * (length * r)
            double plainBranches = branchesWithoutMutation * (-1.0 * r);
            terms[c] = Math.log(proportions[c]) + roundTripBranch + plainBranches;
            if (terms[c] > max) max = terms[c];
        }
        double sumExp = 0.0;
        for (int c = 0; c < numCat; c++) sumExp += Math.exp(terms[c] - max);
        return logFreq + max + Math.log(sumExp);
    }

    // ---- construction helpers, matching EmatRoundTripMutationTest's pattern ------------------

    private static SiteModel gammaSiteModel(int categoryCount, double shape) {
        JukesCantor jc = new JukesCantor();
        jc.initAndValidate();
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", jc,
                "gammaCategoryCount", categoryCount,
                "shape", new RealParameter(Double.toString(shape)));
        return siteModel;
    }

    private static double calculateLogP(String newick, SiteModel siteModel, Mutation... mutations) {
        return calculateLogP(newick, siteModel, 1, mutations);
    }

    private static double calculateLogP(String newick, SiteModel siteModel, int numSites, Mutation... mutations) {
        String[] allTaxa = {"TaxonA", "TaxonB", "TaxonC", "TaxonD"};
        String sequence = repeat("A", numSites) + PAD;

        java.util.List<Sequence> sequences = new java.util.ArrayList<>();
        for (String taxon : allTaxa) {
            if (newick.contains(taxon)) {
                sequences.add(new Sequence(taxon, sequence));
            }
        }
        Alignment data = new Alignment();
        Object[] args = new Object[sequences.size() * 2 + 2];
        for (int i = 0; i < sequences.size(); i++) {
            args[i * 2] = "sequence";
            args[i * 2 + 1] = sequences.get(i);
        }
        args[args.length - 2] = "dataType";
        args[args.length - 1] = "nucleotide";
        data.initByName(args);

        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", newick, "IsLabelledNewick", true,
                "adjustTipHeights", false);

        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", data);

        for (Mutation m : mutations) {
            int nodeId = leafNodeId(tree, m.taxon);
            mutationStore.addMutationToNode(nodeId, m.site, m.fromState, m.toState, m.time);
        }

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data,
                "tree", tree,
                "siteModel", siteModel,
                "branchRateModel", clock,
                "mutationStore", mutationStore,
                "substitutionModel", siteModel.substModelInput.get());

        return likelihood.calculateLogP();
    }

    private static String repeat(String s, int times) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < times; i++) sb.append(s);
        return sb.toString();
    }

    private static Mutation mutation(String taxon, double time, byte fromState, byte toState) {
        return new Mutation(0, taxon, time, fromState, toState);
    }

    private static Mutation mutation(int site, String taxon, double time, byte fromState, byte toState) {
        return new Mutation(site, taxon, time, fromState, toState);
    }

    private static int leafNodeId(TreeParser tree, String taxon) {
        for (Node leaf : tree.getExternalNodes()) {
            if (leaf.getID().equals(taxon)) {
                return leaf.getNr();
            }
        }
        throw new IllegalArgumentException("no leaf named " + taxon);
    }

    private static final class Mutation {
        final int site;
        final String taxon;
        final double time;
        final byte fromState;
        final byte toState;

        Mutation(int site, String taxon, double time, byte fromState, byte toState) {
            this.site = site;
            this.taxon = taxon;
            this.time = time;
            this.fromState = fromState;
            this.toState = toState;
        }
    }
}
