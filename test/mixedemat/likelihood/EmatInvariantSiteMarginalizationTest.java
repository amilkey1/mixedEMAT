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
 * Hand-checkable regression test for {@code +I} (proportion invariant) support in
 * {@code EmatLikelihood}. Unlike {@code +G}, {@code +I} required no new marginalization code --
 * BEAST2's {@link SiteModel} folds the invariant class into the SAME
 * {@code categoryRates}/{@code categoryProportions} arrays as a rate-0 category (see
 * {@code SiteModel.calculateCategoryRates}), and {@code EmatLikelihood}'s existing generic
 * category-mixing code ({@code computeConstantLogP}, {@code traverseWithGamma}) already handles a
 * rate-0 category correctly by construction: a zero rate makes any observed mutation event
 * contribute {@code -Infinity} to that category (via {@code Math.log(categoryBranchTime)} with
 * {@code categoryBranchTime = branchTime * 0}), correctly dropping out of the log-sum-exp mixture.
 * These tests confirm that reasoning empirically, independent of the production code.
 */
public class EmatInvariantSiteMarginalizationTest {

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

    /**
     * Genuinely constant site (0 mutations, both branches). Reference follows
     * {@code EmatLikelihood.computeConstantLogP}'s own formula: log(freq) + log-sum-exp over
     * categories of [log(proportion) + (-exitRate * totalBranchLength * rate)] -- generic over any
     * category rate, including the invariant category's rate=0 (contributing simply
     * log(proportion), i.e. probability 1 of "no change" under a truly zero rate).
     */
    @Test
    public void constantSiteMatchesInvariantMixtureReference() {
        String newick = "(TaxonA:1.0,TaxonB:1.0);";
        double pInvar = 0.4;
        SiteModel siteModel = invariantSiteModel(pInvar);

        double logP = calculateLogP(newick, siteModel); // no mutations at all -> constant site

        double[] rates = siteModel.getCategoryRates(null);
        double[] proportions = siteModel.getCategoryProportions(null);
        double expected = referenceConstantLogP(rates, proportions, /* totalBranchLength */ 2.0)
                + paddingLogP(siteModel, newick);

        assertEquals(expected, logP, DELTA);
    }

    /**
     * Active site (round-trip pair on TaxonA's branch, TaxonB has no mutation). The invariant
     * category must contribute exactly 0 probability (its log-term is -Infinity, correctly
     * excluded from the log-sum-exp), leaving only the (rate-boosted) variable category.
     */
    @Test
    public void invariantCategoryCorrectlyExcludedForActiveSite() {
        String newick = "(TaxonA:1.0,TaxonB:1.0);";
        double pInvar = 0.4;
        SiteModel siteModel = invariantSiteModel(pInvar);

        double logP = calculateLogP(newick, siteModel,
                mutation("TaxonA", 0.3, A, C),
                mutation("TaxonA", 0.7, C, A));

        double[] rates = siteModel.getCategoryRates(null);
        double[] proportions = siteModel.getCategoryProportions(null);
        double expected = referenceActiveLogP(rates, proportions, /* branchesWithoutMutation */ 1)
                + paddingLogP(siteModel, newick);

        assertEquals(expected, logP, DELTA);

        // independent cross-check: since the invariant category is fully excluded, the result must
        // equal a plain (no +I) single-rate computation at the "variable" category's own boosted
        // rate, plus log(1 - pInvar) for that category's own mixture weight.
        double variableRate = 1.0 / (1.0 - pInvar);
        double logFreq = Math.log(0.25);
        double logOffDiag = Math.log(1.0 / 3.0);
        double roundTripBranch = -1.0 * variableRate + 2 * logOffDiag + 2 * Math.log(variableRate);
        double plainBranch = -1.0 * variableRate;
        double crossCheck = logFreq + Math.log(1.0 - pInvar) + roundTripBranch + plainBranch
                + paddingLogP(siteModel, newick);
        assertEquals(crossCheck, logP, DELTA);
    }

    /** Sanity check: pInvar=0 must reduce to the plain, no-rate-heterogeneity formula. */
    @Test
    public void zeroProportionInvariantMatchesPlainFormula() {
        String newick = "(TaxonA:1.0,TaxonB:1.0);";
        SiteModel siteModel = invariantSiteModel(0.0);

        double logP = calculateLogP(newick, siteModel,
                mutation("TaxonA", 0.3, A, C),
                mutation("TaxonA", 0.7, C, A));

        double logFreq = Math.log(0.25);
        double logOffDiag = Math.log(1.0 / 3.0);
        double roundTripBranch = -1.0 + 2 * logOffDiag; // rate=1, so 2*log(1)=0
        double plainBranch = -1.0;
        double expected = logFreq + roundTripBranch + plainBranch
                + paddingLogP(siteModel, newick);

        assertEquals(expected, logP, DELTA);
    }

    /** +I and +G combined (the eventual GTR+I+G target): invariant category alongside 2 gamma bins. */
    @Test
    public void invariantCombinedWithGammaMatchesReference() {
        String newick = "(TaxonA:1.0,TaxonB:1.0);";
        double pInvar = 0.3;
        SiteModel siteModel = invariantGammaSiteModel(pInvar, 2, 0.5);

        double logP = calculateLogP(newick, siteModel,
                mutation("TaxonA", 0.3, A, C),
                mutation("TaxonA", 0.7, C, A));

        double[] rates = siteModel.getCategoryRates(null);
        double[] proportions = siteModel.getCategoryProportions(null);
        double expected = referenceActiveLogP(rates, proportions, /* branchesWithoutMutation */ 1)
                + paddingLogP(siteModel, newick);

        assertEquals(expected, logP, DELTA);
    }

    /**
     * +I and +G combined, constant (zero-mutation) site: covers the other half of the
     * {@code invariantCombinedWithGammaMatchesReference}/active-site case above. Exercises the
     * reserved invariant category (rate=0, proportion=pInvar) alongside multiple gamma bins in
     * {@code computeConstantLogP}'s log-sum-exp, which the active-site case above never touches.
     */
    @Test
    public void invariantCombinedWithGammaConstantSiteMatchesReference() {
        String newick = "(TaxonA:1.0,TaxonB:1.0);";
        double pInvar = 0.3;
        SiteModel siteModel = invariantGammaSiteModel(pInvar, 2, 0.5);

        double logP = calculateLogP(newick, siteModel); // no mutations at all -> constant site

        double[] rates = siteModel.getCategoryRates(null);
        double[] proportions = siteModel.getCategoryProportions(null);
        double expected = referenceConstantLogP(rates, proportions, /* totalBranchLength */ 2.0)
                + paddingLogP(siteModel, newick);

        assertEquals(expected, logP, DELTA);
    }

    // ---- independent references (JC69: exitRate=1, off-diagonal rate=1/3, freq=0.25 everywhere) --

    /** What the four padding columns contribute: constant, fully observed, over the whole tree. */
    private static double paddingLogP(SiteModel siteModel, String newick) {
        double[] rates = siteModel.getCategoryRates(null);
        double[] proportions = siteModel.getCategoryProportions(null);
        return PAD.length() * referenceConstantLogP(rates, proportions, totalBranchLength(newick));
    }

    private static double totalBranchLength(String newick) {
        double total = 0.0;
        java.util.regex.Matcher m = java.util.regex.Pattern.compile(":([0-9.]+)").matcher(newick);
        while (m.find()) {
            total += Double.parseDouble(m.group(1));
        }
        return total;
    }

    private static double referenceConstantLogP(double[] rates, double[] proportions, double totalBranchLength) {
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

    private static double referenceActiveLogP(double[] rates, double[] proportions, int branchesWithoutMutation) {
        double logFreq = Math.log(0.25);
        double logOffDiag = Math.log(1.0 / 3.0);
        int numCat = rates.length;
        double max = Double.NEGATIVE_INFINITY;
        double[] terms = new double[numCat];
        for (int c = 0; c < numCat; c++) {
            double r = rates[c];
            // round-trip branch (length 1.0): two events at fractions 0.3, 0.7, plus final segment.
            // when r=0 (invariant category), 2*Math.log(r) is -Infinity, correctly excluding this
            // category from the mixture since a truly-zero rate cannot produce any event.
            double roundTripBranch = -1.0 * r + 2 * logOffDiag + 2 * Math.log(r);
            double plainBranches = branchesWithoutMutation * (-1.0 * r);
            terms[c] = Math.log(proportions[c]) + roundTripBranch + plainBranches;
            if (terms[c] > max) max = terms[c];
        }
        double sumExp = 0.0;
        for (int c = 0; c < numCat; c++) sumExp += Math.exp(terms[c] - max);
        return logFreq + max + Math.log(sumExp);
    }

    // ---- construction helpers, matching EmatGammaActiveSiteMarginalizationTest's pattern -------

    private static SiteModel invariantSiteModel(double pInvar) {
        JukesCantor jc = new JukesCantor();
        jc.initAndValidate();
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", jc,
                "proportionInvariant", new RealParameter(Double.toString(pInvar)));
        return siteModel;
    }

    private static SiteModel invariantGammaSiteModel(double pInvar, int gammaCategoryCount, double shape) {
        JukesCantor jc = new JukesCantor();
        jc.initAndValidate();
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", jc,
                "proportionInvariant", new RealParameter(Double.toString(pInvar)),
                "gammaCategoryCount", gammaCategoryCount,
                "shape", new RealParameter(Double.toString(shape)));
        return siteModel;
    }

    private static double calculateLogP(String newick, SiteModel siteModel, Mutation... mutations) {
        String[] allTaxa = {"TaxonA", "TaxonB", "TaxonC", "TaxonD"};

        java.util.List<Sequence> sequences = new java.util.ArrayList<>();
        for (String taxon : allTaxa) {
            if (newick.contains(taxon)) {
                sequences.add(new Sequence(taxon, "A" + PAD));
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

    private static Mutation mutation(String taxon, double time, byte fromState, byte toState) {
        return new Mutation(0, taxon, time, fromState, toState);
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
