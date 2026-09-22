package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.operator.Exchange;
import beast.base.evolution.operator.ScaleOperator;
import beast.base.evolution.operator.Uniform;
import beast.base.evolution.operator.WilsonBalding;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.GTR;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.Operator;
import beast.base.inference.operator.DeltaExchangeOperator;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;
import mixedemat.alignment.ParsimonyFilteredAlignment;
import mixedemat.likelihood.EmatLikelihood;
import mixedemat.operators.MutationBranchOperator;
import mixedemat.operators.MutationClassOperator;
import mixedemat.operators.MutationDetourOperator;
import mixedemat.operators.MutationTimeOperator;
import mixedemat.operators.MutationTriangleOperator;
import mixedemat.operators.RootStateOperator;

/**
 * Differential consistency check for the "skip the O(tips x nConstantSites)
 * checkTipConsistency re-verification on a tree/rate/model-only move" optimization added
 * to {@code EmatLikelihood.computeConstantLogP()} (constantSiteConsistencyVerified field).
 *
 * <p>The existing {@code EmatLikelihoodConstantSiteCacheConsistencyTest} only exercises
 * the six mutation operators, so it never drives {@code super.requiresRecalculation()}
 * true and never touches this optimization's code path at all. This test adds the real
 * tree/rate/frequency operators from {@code my-tests/simulation/test.xml} (same weights:
 * Uniform=10, WilsonBalding/TreeScaler/TreeRootScaler/Narrow/Wide/the 5 GTR rate
 * scalers/FrequenciesExchanger=1 each, the 6 mutation operators=1 each -- SubtreeSlide and
 * ClockRateScaler are skipped, both weight 0 in the real XML) on the real 16-taxon/
 * 5000-site alignment, and drives two EmatLikelihood instances (cache off vs on) through
 * the same operator sequence, asserting identical logP at every step.
 *
 * <p>Deliberately does NOT use BEAST2's real {@code State} object (its {@code initialise()}
 * calls {@code StateNode.copy()} on every registered node, which {@code MutationStore}
 * still stubs out to {@code null} -- see CLAUDE.md). Instead this replicates
 * {@code MCMC.propagateState()}'s exact per-iteration store/restore/dirty-reset protocol
 * by hand, one call per touched StateNode: each operator's own edit methods call
 * {@code startEditing()} internally (so no manual pre-store is needed -- confirmed against
 * {@code MutationStore}'s add/remove/setRootState methods and BEAST2's {@code Tree}/
 * {@code Parameter} operators, which all follow the same contract), a rejected proposal is
 * rolled back via the public, final {@code StateNode.restoreStateNode()} (guaranteed to
 * reset the dirty flag, unlike calling the protected {@code restore()} override directly),
 * and -- critically, matching {@code MCMC.propagateState()} line
 * {@code state.setEverythingDirty(false)} -- every node's dirty flag is explicitly reset
 * after every iteration regardless of accept/reject. Skipping that last step would leave
 * {@code somethingIsDirty()} permanently stuck true after the first edit, silently making
 * this test (and the optimization's skip-eligibility) untestable.
 */
public class EmatLikelihoodTreeMoveConstantSiteSkipConsistencyTest {
    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment here is padded with an all-A, all-C, all-G and all-T column. Nothing in this
     * class asserts a likelihood value, so the padding only has to exist.
     */
    private static final String PAD = "ACGT";


    private static final long SEED = 20260831L;
    private static final int ITERATIONS = 20_000;
    private static final double TOLERANCE = 1e-9;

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

    @Test
    public void cachedAndUncachedAgreeAcrossTreeAndRateMovesToo() throws Exception {
        String[][] taxaAndSequences = parseAlignmentFromXml("my-tests/simulation/test.xml");

        RealParameter rateAC = new RealParameter("1.0");
        RealParameter rateAG = new RealParameter("4.0");
        RealParameter rateAT = new RealParameter("1.0");
        RealParameter rateCG = new RealParameter("1.0");
        RealParameter rateGT = new RealParameter("4.0");
        RealParameter rateCT = new RealParameter("1.0");
        RealParameter freqParameter = new RealParameter("0.25 0.25 0.25 0.25");

        GTR gtr = new GTR();
        gtr.initByName(
                "rateAC", rateAC, "rateAG", rateAG, "rateAT", rateAT,
                "rateCG", rateCG, "rateGT", rateGT, "rateCT", rateCT,
                "frequencies", frequencies(freqParameter));

        Alignment fullAlignment = alignment(taxaAndSequences);
        TreeParser tree = tree(fullAlignment, REAL_NEWICK);

        ParsimonyFilteredAlignment uninformativeSites = new ParsimonyFilteredAlignment();
        uninformativeSites.initByName(
                "alignment", fullAlignment,
                "keepInformative", false,
                "keepConstant", false,
                "includeConstantSites", true);

        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", gtr);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", uninformativeSites);

        EmatLikelihood noCache = new EmatLikelihood();
        noCache.initByName("data", uninformativeSites, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", mutationStore,
                "substitutionModel", gtr, "cacheMutationLikelihood", false);

        EmatLikelihood withCache = new EmatLikelihood();
        withCache.initByName("data", uninformativeSites, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", mutationStore,
                "substitutionModel", gtr, "cacheMutationLikelihood", true);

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

        WilsonBalding wilsonBalding = new WilsonBalding();
        wilsonBalding.initByName("tree", tree, "weight", 1.0);
        Uniform uniform = new Uniform();
        uniform.initByName("tree", tree, "weight", 10.0);
        ScaleOperator treeScaler = new ScaleOperator();
        treeScaler.initByName("tree", tree, "scaleFactor", 0.5, "weight", 1.0);
        ScaleOperator treeRootScaler = new ScaleOperator();
        treeRootScaler.initByName("tree", tree, "scaleFactor", 0.5, "weight", 1.0, "rootOnly", true);
        Exchange narrow = new Exchange();
        narrow.initByName("tree", tree, "isNarrow", true, "weight", 1.0);
        Exchange wide = new Exchange();
        wide.initByName("tree", tree, "isNarrow", false, "weight", 1.0);

        ScaleOperator rateACScaler = new ScaleOperator();
        rateACScaler.initByName("parameter", rateAC, "scaleFactor", 0.75, "weight", 1.0);
        ScaleOperator rateAGScaler = new ScaleOperator();
        rateAGScaler.initByName("parameter", rateAG, "scaleFactor", 0.75, "weight", 1.0);
        ScaleOperator rateATScaler = new ScaleOperator();
        rateATScaler.initByName("parameter", rateAT, "scaleFactor", 0.75, "weight", 1.0);
        ScaleOperator rateCGScaler = new ScaleOperator();
        rateCGScaler.initByName("parameter", rateCG, "scaleFactor", 0.75, "weight", 1.0);
        ScaleOperator rateGTScaler = new ScaleOperator();
        rateGTScaler.initByName("parameter", rateGT, "scaleFactor", 0.75, "weight", 1.0);
        DeltaExchangeOperator freqExchanger = new DeltaExchangeOperator();
        freqExchanger.initByName("parameter", freqParameter, "delta", 0.01, "weight", 1.0);

        Operator[] operators = {
                classOp, branchOp, detourOp, triangleOp, rootStateOp, timeOp,
                wilsonBalding, uniform, treeScaler, treeRootScaler, narrow, wide,
                rateACScaler, rateAGScaler, rateATScaler, rateCGScaler, rateGTScaler, freqExchanger,
        };
        double[] weights = {
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                1.0, 10.0, 1.0, 1.0, 1.0, 1.0,
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        };
        double totalWeight = 0.0;
        for (double w : weights) {
            totalWeight += w;
        }

        beast.base.inference.StateNode[] stateNodes = {
                tree, rateAC, rateAG, rateAT, rateCG, rateGT, freqParameter, mutationStore,
        };

        Randomizer.setSeed(SEED);

        double currentLogPOff = noCache.calculateLogP();
        double currentLogPOn = withCache.calculateLogP();
        assertClose(currentLogPOff, currentLogPOn, "initial evaluation");

        double maxAbsDiff = 0.0;
        long treeOrRateMovesSeen = 0;
        long mutationMovesSeen = 0;

        for (int iter = 1; iter <= ITERATIONS; iter++) {
            // MutationStore's construction routes every initial mutation through
            // startEditing(), whose "already editing" guard means only the FIRST such call
            // ever triggers store() -- capturing an empty pre-construction snapshot that's
            // never refreshed by the (guarded) startEditing() path again. Call the protected
            // store() directly (same package) every iteration so restoreStateNode() below
            // always has an up-to-date snapshot to fall back to, matching the pattern already
            // proven correct in EmatLikelihoodConstantSiteCacheConsistencyTest.
            mutationStore.store();
            noCache.store();
            withCache.store();

            int opIndex = selectWeighted(weights, totalWeight);
            Operator operator = operators[opIndex];
            double logHastings = operator.proposal();

            if (Double.isInfinite(logHastings)) {
                restoreTouchedStateNodes(stateNodes);
                noCache.restore();
                withCache.restore();
                for (beast.base.inference.StateNode sn : stateNodes) {
                    sn.setEverythingDirty(false);
                }
                continue;
            }

            if (opIndex < 6) {
                mutationMovesSeen++;
            } else {
                treeOrRateMovesSeen++;
            }

            double proposedLogPOff = noCache.calculateLogP();
            double proposedLogPOn = withCache.calculateLogP();

            assertClose(proposedLogPOff, proposedLogPOn,
                    "iteration " + iter + " (operator " + operator.getClass().getSimpleName() + ")");
            if (proposedLogPOff != proposedLogPOn) {
                maxAbsDiff = Math.max(maxAbsDiff, Math.abs(proposedLogPOff - proposedLogPOn));
            }

            double logAlpha = (proposedLogPOff - currentLogPOff) + logHastings;
            if (Math.log(Randomizer.nextDouble()) < logAlpha) {
                currentLogPOff = proposedLogPOff;
                currentLogPOn = proposedLogPOn;
            } else {
                restoreTouchedStateNodes(stateNodes);
                noCache.restore();
                withCache.restore();
            }

            for (beast.base.inference.StateNode sn : stateNodes) {
                sn.setEverythingDirty(false);
            }
        }

        System.out.println("iterations=" + ITERATIONS + " treeOrRateMovesSeen=" + treeOrRateMovesSeen
                + " mutationMovesSeen=" + mutationMovesSeen + " maxAbsDiff=" + maxAbsDiff);

        assertTrue("test never exercised a tree/rate move -- strengthen the setup so this actually "
                        + "validates the new skip-consistency-check path", treeOrRateMovesSeen > 0);
        assertTrue("test never exercised a mutation-operator move -- strengthen the setup so this "
                        + "actually validates the existing per-touched-site cache path too",
                mutationMovesSeen > 0);
    }

    // Tree.restore()/Parameter.restore() are true buffer swaps, not copy-backs: calling
    // restoreStateNode() on a node that wasn't actually edited this iteration blindly swaps in
    // whatever its "stored" snapshot happened to hold from the last time it WAS genuinely
    // edited -- which can be a stale, already-rejected proposal from several iterations back,
    // silently resurrecting it as the "current" state. Only restore nodes startEditing()
    // actually touched this round (mirrors BEAST2's own State.restore(), which tracks exactly
    // which StateNodes changed via changeStateNodes rather than restoring everything blindly).
    private void restoreTouchedStateNodes(beast.base.inference.StateNode[] stateNodes) {
        for (beast.base.inference.StateNode sn : stateNodes) {
            if (sn.somethingIsDirty()) {
                sn.restoreStateNode();
            }
        }
    }

    private int selectWeighted(double[] weights, double totalWeight) {
        double r = Randomizer.nextDouble() * totalWeight;
        double cumulative = 0.0;
        for (int i = 0; i < weights.length; i++) {
            cumulative += weights[i];
            if (r < cumulative) {
                return i;
            }
        }
        return weights.length - 1;
    }

    private void assertClose(double a, double b, String context) {
        if (a == b) {
            return; // covers both sides agreeing on -Infinity, where a - b would be NaN
        }
        assertTrue("cached and uncached logP diverged at " + context + ": noCache=" + a
                        + " withCache=" + b + " diff=" + Math.abs(a - b),
                Math.abs(a - b) < TOLERANCE);
    }

    private String[][] parseAlignmentFromXml(String xmlPath) throws Exception {
        String text = new String(java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(xmlPath)));
        Pattern p = Pattern.compile(
                "<sequence id=\"seq_(\\w+)\" taxon=\"(\\w+)\" totalcount=\"4\">([ACGT?]+)</sequence>");
        Matcher m = p.matcher(text);
        java.util.List<String[]> rows = new java.util.ArrayList<>();
        while (m.find()) {
            rows.add(new String[] {m.group(2), m.group(3)});
        }
        return rows.toArray(new String[0][]);
    }

    private Alignment alignment(String[][] taxaAndSequences) {
        Object[] args = new Object[taxaAndSequences.length * 2 + 2];
        for (int i = 0; i < taxaAndSequences.length; i++) {
            args[i * 2] = "sequence";
            args[i * 2 + 1] = new Sequence(taxaAndSequences[i][0], taxaAndSequences[i][1] + PAD);
        }
        args[args.length - 2] = "dataType";
        args[args.length - 1] = "nucleotide";
        Alignment data = new Alignment();
        data.initByName(args);
        return data;
    }

    private TreeParser tree(Alignment data, String newick) {
        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", newick, "IsLabelledNewick", true, "adjustTipHeights", false);
        return tree;
    }

    private Frequencies frequencies(RealParameter freqParameter) {
        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", freqParameter);
        return freqs;
    }
}
