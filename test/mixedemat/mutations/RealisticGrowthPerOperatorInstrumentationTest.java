package mixedemat.mutations;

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
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.evolution.tree.coalescent.Coalescent;
import beast.base.evolution.tree.coalescent.ConstantPopulation;
import beast.base.inference.Operator;
import beast.base.inference.StateNode;
import beast.base.inference.distribution.OneOnX;
import beast.base.inference.distribution.Prior;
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
import mixedemat.operators.RootUniformOperator;

/**
 * INSTRUMENTATION-ONLY diagnostic (no production code changes) for the live MPOX runaway tree/
 * popSize growth report. Builds a realistic combined posterior surrogate -- Coalescent +
 * ConstantPopulation(popSize) + PopSizePrior(OneOnX) + EmatLikelihood (real 16-taxon/5000-site
 * alignment, ~384 naturally-seeded mutations) -- driven by the real operator set (6 mixedEMAT
 * mutation operators + standard BEAST-core tree topology/height operators + a popSize scaler),
 * and logs per-operator-TYPE accept/reject counts and mean delta-logP, watching specifically for
 * the window where treeLength/popSize start climbing, to localize which operator's proposals are
 * being accepted more than a correctly-calibrated Hastings ratio should allow.
 *
 * Deliberately omits the informative-sites TreeLikelihood (core, unmodified, heavily tested
 * elsewhere) -- if growth reproduces on Coalescent+PopSizePrior+EmatLikelihood alone, that
 * directly implicates the EMAT-specific pieces (constant/active site handling, or -- the
 * coordinator's specific suspicion -- the 5 mixedEMAT mutation operators' Hastings ratios)
 * without needing to also account for the (unmodified, unlikely) informative-sites term.
 */
public class RealisticGrowthPerOperatorInstrumentationTest {

    private static final long SEED = 20260918L;
    private static final int ITERATIONS = 200_000;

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
    public void instrumentPerOperatorGrowthDynamics() throws Exception {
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
        // deliberately mismatched vs this alignment's natural ~1.0-scale divergence (100x too
        // small) -- forces the tree to need ~100x MORE height to reach the same substitutions/
        // site, testing whether the search for that larger equilibrium is STABLE (converges near
        // the expected ~100x) or UNSTABLE (runs away unboundedly), mirroring the real XML's fixed,
        // never-estimated, and (relative to this synthetic alignment) analogously mismatched
        // clockRate=6e-5
        clock.initByName("clock.rate", new RealParameter("0.01"));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", uninformativeSites);

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName("data", uninformativeSites, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", mutationStore,
                "substitutionModel", gtr, "cacheMutationLikelihood", true);

        RealParameter popSize = new RealParameter();
        popSize.initByName("value", "10.0", "lower", 0.0);
        ConstantPopulation popModel = new ConstantPopulation();
        popModel.initByName("popSize", popSize);
        Coalescent coalescent = new Coalescent();
        coalescent.initByName("treeIntervals", intervals(tree), "populationModel", popModel);

        OneOnX oneOnX = new OneOnX();
        Prior popSizePrior = new Prior();
        popSizePrior.initByName("x", popSize, "distr", oneOnX);

        MutationClassOperator classOp = new MutationClassOperator();
        classOp.initByName("tree", tree, "mutationStore", mutationStore, "likelihood", likelihood, "weight", 1.0);
        MutationBranchOperator branchOp = new MutationBranchOperator();
        branchOp.initByName("tree", tree, "mutationStore", mutationStore, "likelihood", likelihood, "weight", 1.0);
        MutationDetourOperator detourOp = new MutationDetourOperator();
        detourOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0);
        MutationTriangleOperator triangleOp = new MutationTriangleOperator();
        triangleOp.initByName("tree", tree, "mutationStore", mutationStore, "likelihood", likelihood, "weight", 1.0);
        RootStateOperator rootStateOp = new RootStateOperator();
        rootStateOp.initByName("tree", tree, "mutationStore", mutationStore, "likelihood", likelihood, "weight", 1.0);
        RootUniformOperator rootUniformOp = new RootUniformOperator();
        rootUniformOp.initByName("tree", tree, "mutationStore", mutationStore, "likelihood", likelihood, "weight", 1.0);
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
        ScaleOperator popSizeScaler = new ScaleOperator();
        popSizeScaler.initByName("parameter", popSize, "scaleFactor", 0.75, "weight", 3.0);

        String[] names = {
                "MutationClassOperator", "MutationBranchOperator", "MutationDetourOperator",
                "MutationTriangleOperator", "RootStateOperator", "RootUniformOperator", "MutationTimeOperator",
                "WilsonBalding", "Uniform", "TreeScaler", "TreeRootScaler", "Narrow", "Wide", "PopSizeScaler",
        };
        Operator[] operators = {
                classOp, branchOp, detourOp, triangleOp, rootStateOp, rootUniformOp, timeOp,
                wilsonBalding, uniform, treeScaler, treeRootScaler, narrow, wide, popSizeScaler,
        };
        double[] weights = {
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                1.0, 10.0, 1.0, 1.0, 1.0, 1.0, 3.0,
        };
        double totalWeight = 0.0;
        for (double w : weights) {
            totalWeight += w;
        }

        int nOps = operators.length;
        long[] attempts = new long[nOps];
        long[] accepts = new long[nOps];
        double[] sumDeltaLogPAccepted = new double[nOps];
        double[] sumDeltaLogPAll = new double[nOps]; // includes rejects (delta counted as 0 impact on state, but track proposed delta anyway for non -inf proposals

        StateNode[] stateNodes = {tree, popSize, mutationStore};

        Randomizer.setSeed(SEED);

        double currentLogP = coalescent.calculateLogP() + popSizePrior.calculateLogP() + likelihood.calculateLogP();
        System.out.println("initial: coalescent=" + coalescent.getCurrentLogP() + " popSizePrior=" + popSizePrior.getCurrentLogP()
                + " likelihood=" + likelihood.getCurrentLogP() + " popSize=" + popSize.getValue()
                + " treeLength=" + totalLength(tree) + " totalMutations=" + totalMutations(mutationStore));

        for (int iter = 1; iter <= ITERATIONS; iter++) {
            // tree.store()/popSize.store() are protected (StateNode), different package -- not
            // callable directly here. Not needed anyway: StateNode.startEditing() (called
            // internally by whichever operator actually touches that StateNode this iteration)
            // snapshots the pre-edit value via its own store() call before any edit takes effect,
            // exactly like the established pattern in EmatLikelihoodTreeMoveConstantSiteSkip
            // ConsistencyTest (which similarly only calls .store() on same-package/public objects).
            mutationStore.store();
            coalescent.store();
            popSizePrior.store();
            likelihood.store();

            int opIndex = selectWeighted(weights, totalWeight);
            Operator operator = operators[opIndex];
            attempts[opIndex]++;

            double logHastings = operator.proposal();

            if (Double.isInfinite(logHastings)) {
                restoreTouched(stateNodes);
                coalescent.restore();
                popSizePrior.restore();
                likelihood.restore();
                resetDirty(stateNodes);
                continue;
            }

            double proposedLogP = coalescent.calculateLogP() + popSizePrior.calculateLogP() + likelihood.calculateLogP();
            double delta = proposedLogP - currentLogP;
            double logAlpha = delta + logHastings;

            if (Math.log(Randomizer.nextDouble()) < logAlpha) {
                accepts[opIndex]++;
                sumDeltaLogPAccepted[opIndex] += delta;
                currentLogP = proposedLogP;
            } else {
                restoreTouched(stateNodes);
                coalescent.restore();
                popSizePrior.restore();
                likelihood.restore();
            }
            sumDeltaLogPAll[opIndex] += delta;

            resetDirty(stateNodes);

            if (iter % 5_000 == 0) {
                System.out.println("iter=" + iter + " popSize=" + popSize.getValue()
                        + " treeLength=" + totalLength(tree) + " totalMutations=" + totalMutations(mutationStore)
                        + " logP=" + currentLogP);
            }
        }

        System.out.println();
        System.out.println("FINAL: popSize=" + popSize.getValue() + " treeLength=" + totalLength(tree)
                + " totalMutations=" + totalMutations(mutationStore));
        System.out.println();
        System.out.println(String.format("%-24s %10s %10s %10s %14s %14s", "operator", "attempts", "accepts",
                "acceptPct", "meanDeltaAcc", "meanDeltaAll"));
        for (int i = 0; i < nOps; i++) {
            double acceptPct = attempts[i] == 0 ? 0.0 : 100.0 * accepts[i] / attempts[i];
            double meanDeltaAcc = accepts[i] == 0 ? 0.0 : sumDeltaLogPAccepted[i] / accepts[i];
            double meanDeltaAll = attempts[i] == 0 ? 0.0 : sumDeltaLogPAll[i] / attempts[i];
            System.out.println(String.format("%-24s %10d %10d %9.2f%% %14.4f %14.4f",
                    names[i], attempts[i], accepts[i], acceptPct, meanDeltaAcc, meanDeltaAll));
        }
    }

    private int totalMutations(MutationStore mutationStore) {
        int total = 0;
        for (int c : mutationStore.getAllMutationCounts()) {
            total += c;
        }
        return total;
    }

    private double totalLength(TreeParser tree) {
        double total = 0.0;
        for (Node n : tree.getNodesAsArray()) {
            if (!n.isRoot()) {
                total += n.getLength();
            }
        }
        return total;
    }

    private void restoreTouched(StateNode[] stateNodes) {
        for (StateNode sn : stateNodes) {
            if (sn.somethingIsDirty()) {
                sn.restoreStateNode();
            }
        }
    }

    private void resetDirty(StateNode[] stateNodes) {
        for (StateNode sn : stateNodes) {
            sn.setEverythingDirty(false);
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

    private beast.base.evolution.tree.TreeIntervals intervals(TreeParser tree) {
        beast.base.evolution.tree.TreeIntervals treeIntervals = new beast.base.evolution.tree.TreeIntervals();
        treeIntervals.initByName("tree", tree);
        return treeIntervals;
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
            args[i * 2 + 1] = new Sequence(taxaAndSequences[i][0], taxaAndSequences[i][1]);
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
