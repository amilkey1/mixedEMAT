package mixedemat.mutations;

import java.lang.reflect.Method;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.HKY;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;
import mixedemat.likelihood.EmatLikelihood;
import mixedemat.operators.MutationClassOperator;

/**
 * TEMPORARY DIAGNOSTIC (not part of the permanent suite): isolates
 * {@code MutationClassOperator.proposeClassUp} (via reflection, bypassing the operator's own 50/50
 * up/down coin flip) against the exact scenario from
 * {@code MutationOperatorsExpectedMutationCountTest#operatorsSampleTrueExpectedMutationCount_ConstantSite},
 * to determine whether its Metropolis-Hastings acceptance rate for inserting the first round-trip
 * pair into a genuinely constant site is a small-but-plausible value, or effectively zero (pointing
 * to a real bug rather than a rare-event sampling artifact).
 */
public class ConstantSiteClassUpAcceptanceDiagnosticTest {
    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment here is padded with an all-A, all-C, all-G and all-T column. Nothing in this
     * class asserts a likelihood value, so the padding only has to exist.
     */
    private static final String PAD = "ACGT";


    @Test
    public void diagnoseClassUpAcceptanceRate() throws Exception {
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter("2.0"),
                "frequencies", frequencies("0.25 0.25 0.25 0.25"));

        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("Taxon1", "G" + PAD),
                "sequence", new Sequence("Taxon2", "G" + PAD),
                "sequence", new Sequence("Taxon3", "G" + PAD),
                "sequence", new Sequence("Taxon4", "G" + PAD),
                "dataType", "nucleotide");

        TreeParser tree = new TreeParser();
        tree.initByName(
                "taxa", data,
                "newick", "(((Taxon1:0.1,Taxon2:0.1):0.1,Taxon3:0.1):0.1,Taxon4:0.1);",
                "IsLabelledNewick", true,
                "adjustTipHeights", false);

        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", hky);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", store,
                "substitutionModel", hky, "constantSites", false);

        MutationClassOperator classOp = new MutationClassOperator();
        classOp.initByName("tree", tree, "mutationStore", store, "weight", 1.0,
                "likelihood", likelihood);

        Method proposeClassUp = MutationClassOperator.class.getDeclaredMethod("proposeClassUp", double.class);
        proposeClassUp.setAccessible(true);

        Randomizer.setSeed(999);
        double currentLogP = likelihood.calculateLogP();
        System.out.println("starting logP = " + currentLogP);

        int trials = 200_000;
        int accepted = 0;
        double sumLogAlpha = 0.0;
        double maxLogAlpha = Double.NEGATIVE_INFINITY;
        double sumHastings = 0.0;
        double sumDelta = 0.0;
        int negInfCount = 0;

        for (int i = 0; i < trials; i++) {
            if (i < 20) {
                System.out.println("trial " + i + " BEFORE store(): rootState=" + store.getRootState(0)
                        + " mutationCountAtSite(0)=" + store.getMutationCountAtSite(0));
            }
            store.store();
            if (i < 20) {
                System.out.println("trial " + i + " AFTER store(): rootState=" + store.getRootState(0));
            }
            double logHastings = (double) proposeClassUp.invoke(classOp, 0.5);

            if (Double.isInfinite(logHastings)) {
                negInfCount++;
                store.restore();
                continue;
            }

            if (i < 5) {
                for (int[] pair : store.getAddedMutationPairs()) {
                    int nodeId = pair[0];
                    int idx1 = pair[1];
                    int idx2 = pair[2];
                    System.out.println("trial " + i + " pair on node " + nodeId
                            + ": idx" + idx1 + "=(" + store.getFromState(nodeId, idx1) + "->"
                            + store.getToState(nodeId, idx1) + " @" + store.getMutationTimes(nodeId, idx1) + ")"
                            + " idx" + idx2 + "=(" + store.getFromState(nodeId, idx2) + "->"
                            + store.getToState(nodeId, idx2) + " @" + store.getMutationTimes(nodeId, idx2) + ")"
                            + " tipEndState=" + store.getStateAtTime(nodeId, 0, 1.0)
                            + " rootState=" + store.getRootState(0));
                }
            }

            double proposedLogP = likelihood.calculateLogP();
            double delta = proposedLogP - currentLogP;
            double logAlpha = delta + logHastings;

            sumLogAlpha += logAlpha;
            sumHastings += logHastings;
            sumDelta += delta;
            if (logAlpha > maxLogAlpha) {
                maxLogAlpha = logAlpha;
            }

            if (Math.log(Randomizer.nextDouble()) < logAlpha) {
                currentLogP = proposedLogP;
                accepted++;
                // revert immediately so every trial starts from the same S=0 baseline
                store.restore();
                currentLogP = likelihood.calculateLogP();
            } else {
                store.restore();
            }
            if (i < 20) {
                System.out.println("trial " + i + " AFTER restore(): rootState=" + store.getRootState(0)
                        + " mutationCountAtSite(0)=" + store.getMutationCountAtSite(0));
            }
        }

        int finiteTrials = trials - negInfCount;
        System.out.println("trials=" + trials + " negInf(no eligible site)=" + negInfCount
                + " finiteProposals=" + finiteTrials + " accepted=" + accepted);
        System.out.println("mean logHastings=" + (sumHastings / finiteTrials)
                + " mean delta(logP)=" + (sumDelta / finiteTrials)
                + " mean logAlpha=" + (sumLogAlpha / finiteTrials)
                + " max logAlpha=" + maxLogAlpha);
        System.out.println("empirical acceptance rate = " + ((double) accepted / finiteTrials));

        for (String fieldName : new String[] {"rejectedBranchTimeOverflow", "rejectedOutOfOrderOnBranch",
                "rejectedImpossibleSubstitution", "rejectedTipMismatch", "totalCalls"}) {
            java.lang.reflect.Field f = EmatLikelihood.class.getDeclaredField(fieldName);
            f.setAccessible(true);
            System.out.println(fieldName + " = " + f.get(likelihood));
        }
    }

    private beast.base.evolution.substitutionmodel.Frequencies frequencies(String values) {
        beast.base.evolution.substitutionmodel.Frequencies freqs = new beast.base.evolution.substitutionmodel.Frequencies();
        freqs.initByName("frequencies", new RealParameter(values));
        return freqs;
    }
}
