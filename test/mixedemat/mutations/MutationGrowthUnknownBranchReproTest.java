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
 * Scratch reproduction for the live "mutation count keeps growing" bug report on the real
 * MPOX empirical run. Same harness/protocol as
 * EmatLikelihoodTreeMoveConstantSiteSkipConsistencyTest (manual MCMC store/restore/dirty-reset
 * cycle), but with missing data (N) injected into two taxa for the first 40% of sites, so the
 * isUnknownBranch guards are actually exercised, and tracking total mutation count over the run
 * instead of a cache-consistency comparison.
 */
public class MutationGrowthUnknownBranchReproTest {

    private static final long SEED = 20260918L;
    private static final int ITERATIONS = 2_000_000;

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
    public void mutationCountTrajectoryWithUnknownBranches() throws Exception {
        String[][] taxaAndSequences = parseAlignmentFromXml("test/resources/test.xml");

        // inject missing data into Taxon1 and Taxon2 for the first 40% of sites, so that the
        // (Taxon1,Taxon2) clade's branch, and the internal branch above it, are "unknown" for
        // those sites while sibling clades stay known -- the exact asymmetric scenario needed
        // to exercise MutationTriangleOperator's pushUp (checks both children) vs pushDown
        // (checks only parent) guard.
        int nSites = taxaAndSequences[0][1].length();
        int missingCutoff = (int) (nSites * 0.4);
        for (String[] row : taxaAndSequences) {
            if (row[0].equals("Taxon1") || row[0].equals("Taxon2")) {
                StringBuilder sb = new StringBuilder(row[1]);
                for (int i = 0; i < missingCutoff; i++) {
                    sb.setCharAt(i, 'N');
                }
                row[1] = sb.toString();
            }
        }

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

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName("data", uninformativeSites, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", mutationStore,
                "substitutionModel", gtr, "cacheMutationLikelihood", true);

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

        // the handshake BEAST does for the initial state: everything dirty, calculate, accept, clean
        for (beast.base.inference.StateNode sn : stateNodes) {
            sn.setEverythingDirty(true);
        }
        TreeOperatorJointInvarianceTest.callOnCalculationNode(likelihood, "checkDirtiness");
        double currentLogP = likelihood.calculateLogP();
        TreeOperatorJointInvarianceTest.callOnCalculationNode(likelihood, "accept");
        for (beast.base.inference.StateNode sn : stateNodes) {
            sn.setEverythingDirty(false);
        }

        for (int iter = 1; iter <= ITERATIONS; iter++) {
            mutationStore.store();
            likelihood.store();

            int opIndex = selectWeighted(weights, totalWeight);
            Operator operator = operators[opIndex];
            double logHastings = operator.proposal();

            if (Double.isInfinite(logHastings)) {
                restoreTouchedStateNodes(stateNodes);
                likelihood.restore();
                for (beast.base.inference.StateNode sn : stateNodes) {
                    sn.setEverythingDirty(false);
                }
                continue;
            }

            TreeOperatorJointInvarianceTest.callOnCalculationNode(likelihood, "checkDirtiness");
            double proposedLogP = likelihood.calculateLogP();

            double logAlpha = (proposedLogP - currentLogP) + logHastings;
            if (Math.log(Randomizer.nextDouble()) < logAlpha) {
                currentLogP = proposedLogP;
                TreeOperatorJointInvarianceTest.callOnCalculationNode(likelihood, "accept");
            } else {
                restoreTouchedStateNodes(stateNodes);
                likelihood.restore();
            }

            for (beast.base.inference.StateNode sn : stateNodes) {
                sn.setEverythingDirty(false);
            }

            checkNoMutationOnUnknownBranch(mutationStore, likelihood, tree, iter, operator);

            if (iter % 100_000 == 0) {
                System.out.println("iter=" + iter + " totalMutations=" + totalMutationCount(mutationStore)
                        + " logP=" + currentLogP);
            }
        }

        System.out.println("FINAL totalMutations=" + totalMutationCount(mutationStore));
    }

    // direct invariant check: no existing mutation should ever sit on a branch that
    // isUnknownBranch() reports as unknown for that mutation's site. Add-path operators guard
    // against creating such a placement, but nothing currently checks whether a TREE TOPOLOGY
    // change (WilsonBalding/Exchange/Uniform/ScaleOperator -- none of which know about
    // MutationStore/EmatLikelihood's "unknown" concept at all) strands an EXISTING mutation onto
    // a branch that becomes unknown as a side effect of the topology change.
    private void checkNoMutationOnUnknownBranch(MutationStore mutationStore, EmatLikelihood likelihood,
            beast.base.evolution.tree.TreeInterface tree, int iter, Operator operator) {
        for (beast.base.evolution.tree.Node node : tree.getNodesAsArray()) {
            if (node.isRoot()) {
                continue;
            }
            int nodeId = node.getNr();
            int count = mutationStore.getMutationCount(nodeId);
            for (int i = 0; i < count; i++) {
                int site = mutationStore.getSiteIndex(nodeId, i);
                if (likelihood.isUnknownBranch(nodeId, site)) {
                    throw new AssertionError("INVARIANT VIOLATED at iter=" + iter
                            + " operator=" + operator.getClass().getSimpleName()
                            + " nodeId=" + nodeId + " site=" + site
                            + " mutationIndex=" + i
                            + " -- existing mutation sits on a branch isUnknownBranch() now reports "
                            + "as unknown");
                }
            }
        }
    }

    private int totalMutationCount(MutationStore mutationStore) {
        int total = 0;
        for (int c : mutationStore.getAllMutationCounts()) {
            total += c;
        }
        return total;
    }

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
