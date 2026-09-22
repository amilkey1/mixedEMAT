package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import java.util.Arrays;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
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

/**
 * Differential consistency check for EmatLikelihood's constant-site cache
 * ({@code cacheMutationLikelihood} input): two EmatLikelihood instances share one
 * MutationStore -- one with the cache off (full recompute every call, the trusted
 * baseline), one with it on -- and are driven through the same long sequence of real
 * operator proposals (accept/reject decided once, from the no-cache instance, and
 * applied identically to both, since they share state). At every single step, both
 * instances' logP must agree, within floating-point tolerance.
 *
 * <p>Deliberately exercises all three cases the cache has to get right: a site staying
 * constant across a proposal that doesn't touch it (MutationBranchOperator/
 * MutationDetourOperator/MutationTriangleOperator/MutationTimeOperator all only ever
 * touch already-active sites), a site leaving the constant class (MutationClassOperator/
 * RootStateOperator up-moves), and a site entering the constant class (their down-moves).
 * Uses the long-branch (0.1) fixed tree, not the tiny real one, specifically because it
 * produces enough class-crossing traffic to hit both boundary cases many times over a
 * moderate number of iterations (see MutationOperatorsExploreLongBranchPosteriorTest).
 */
public class EmatLikelihoodConstantSiteCacheConsistencyTest {
    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment here is padded with an all-A, all-C, all-G and all-T column. Nothing in this
     * class asserts a likelihood value, so the padding only has to exist.
     */
    private static final String PAD = "ACGT";


    private static final long SEED = 20260831L;
    private static final int ITERATIONS = 50_000;
    private static final double TOLERANCE = 1e-9;

    private static final String LONG_BRANCH_NEWICK =
            "(((Taxon1:0.1,Taxon2:0.1):0.1,Taxon3:0.1):0.1,Taxon4:0.1);";
    private static final double KAPPA = 2.0;
    private static final String FREQUENCIES = "0.25 0.25 0.25 0.25";
    private static final byte G = 2;

    @Test
    public void cachedAndUncachedLikelihoodsAgreeAtEveryStep() {
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter(Double.toString(KAPPA)),
                "frequencies", frequencies(FREQUENCIES));

        Alignment data = alignment(new String[] {"G", "G", "G", "G"});
        TreeParser tree = tree(data, LONG_BRANCH_NEWICK);

        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", hky);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", data);

        int site = 0;
        int[] nonRootNodeIds = Arrays.stream(tree.getNodesAsArray())
                .filter(n -> !n.isRoot()).mapToInt(Node::getNr).toArray();
        for (int nodeId : nonRootNodeIds) {
            clearMutations(mutationStore, nodeId);
        }
        mutationStore.setRootState(site, G);

        EmatLikelihood noCache = new EmatLikelihood();
        noCache.initByName("data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", mutationStore,
                "substitutionModel", hky, "cacheMutationLikelihood", false);

        EmatLikelihood withCache = new EmatLikelihood();
        withCache.initByName("data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", mutationStore,
                "substitutionModel", hky, "cacheMutationLikelihood", true);

        MutationClassOperator classOp = new MutationClassOperator();
        classOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0,
                "likelihood", withCache);
        MutationBranchOperator branchOp = new MutationBranchOperator();
        branchOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0,
                "likelihood", withCache);
        MutationDetourOperator detourOp = new MutationDetourOperator();
        detourOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0);
        MutationTriangleOperator triangleOp = new MutationTriangleOperator();
        triangleOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0,
                "likelihood", withCache);
        RootStateOperator rootStateOp = new RootStateOperator();
        rootStateOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0,
                "likelihood", withCache);
        MutationTimeOperator timeOp = new MutationTimeOperator();
        timeOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0);

        Operator[] operators = {classOp, branchOp, detourOp, triangleOp, rootStateOp, timeOp};

        Randomizer.setSeed(SEED);

        double currentLogPNoCache = noCache.calculateLogP();
        double currentLogPWithCache = withCache.calculateLogP();
        assertClose(currentLogPNoCache, currentLogPWithCache, "initial evaluation");

        double maxAbsDiff = 0.0;
        long classCrossingsSeen = 0;
        long unaffectedProposalsSeen = 0;

        for (int iter = 1; iter <= ITERATIONS; iter++) {
            mutationStore.store();
            noCache.store();
            withCache.store();

            boolean wasConstantBefore = mutationStore.getMutationCountsPerSite()[site] == 0;

            int opIndex = Randomizer.nextInt(operators.length);
            double logHastings = operators[opIndex].proposal();

            if (Double.isInfinite(logHastings)) {
                mutationStore.restore();
                noCache.restore();
                withCache.restore();
                continue;
            }

            double proposedLogPNoCache = noCache.calculateLogP();
            double proposedLogPWithCache = withCache.calculateLogP();

            assertClose(proposedLogPNoCache, proposedLogPWithCache,
                    "iteration " + iter + " (operator " + operators[opIndex].getClass().getSimpleName() + ")");
            maxAbsDiff = Math.max(maxAbsDiff, Math.abs(proposedLogPNoCache - proposedLogPWithCache));

            boolean isConstantAfter = mutationStore.getMutationCountsPerSite()[site] == 0;
            if (wasConstantBefore != isConstantAfter) {
                classCrossingsSeen++;
            } else {
                unaffectedProposalsSeen++;
            }

            double logAlpha = (proposedLogPNoCache - currentLogPNoCache) + logHastings;
            if (Math.log(Randomizer.nextDouble()) < logAlpha) {
                currentLogPNoCache = proposedLogPNoCache;
                currentLogPWithCache = proposedLogPWithCache;
            } else {
                mutationStore.restore();
                noCache.restore();
                withCache.restore();
            }
        }

        System.out.println("iterations=" + ITERATIONS + " classCrossingsSeen=" + classCrossingsSeen
                + " unaffectedProposalsSeen=" + unaffectedProposalsSeen + " maxAbsDiff=" + maxAbsDiff);

        assertTrue("test never exercised a constant/active boundary crossing -- strengthen the setup "
                        + "so this actually validates both cache-update branches, not just the no-op one",
                classCrossingsSeen > 0);
        assertTrue("test never exercised a proposal that leaves the constant class untouched -- "
                        + "strengthen the setup so this actually validates the cache-reuse branch too",
                unaffectedProposalsSeen > 0);
    }

    private void assertClose(double a, double b, String context) {
        // two -Infinity results agree, but their difference is NaN, and NaN fails every
        // comparison. A rejected proposal scores -Infinity whenever the mutation history is
        // one the likelihood has no closed form for, so both paths land there together.
        if (Double.compare(a, b) == 0) {
            return;
        }
        assertTrue("cached and uncached logP diverged at " + context + ": noCache=" + a
                        + " withCache=" + b + " diff=" + Math.abs(a - b),
                Math.abs(a - b) < TOLERANCE);
    }

    private void clearMutations(MutationStore store, int nodeId) {
        for (int i = store.getMutationCount(nodeId) - 1; i >= 0; i--) {
            store.removeMutation(nodeId, i);
        }
    }

    private Alignment alignment(String[] statesByTaxon) {
        Object[] a = new Object[statesByTaxon.length * 2 + 2];
        for (int i = 0; i < statesByTaxon.length; i++) {
            a[i * 2] = "sequence";
            a[i * 2 + 1] = new Sequence("Taxon" + (i + 1), statesByTaxon[i] + PAD);
        }
        a[a.length - 2] = "dataType";
        a[a.length - 1] = "nucleotide";
        Alignment data = new Alignment();
        data.initByName(a);
        return data;
    }

    private TreeParser tree(Alignment data, String newick) {
        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", newick, "IsLabelledNewick", true, "adjustTipHeights", false);
        return tree;
    }

    private Frequencies frequencies(String values) {
        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", new RealParameter(values));
        return freqs;
    }
}
