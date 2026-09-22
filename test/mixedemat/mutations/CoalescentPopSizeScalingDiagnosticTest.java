package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.evolution.tree.coalescent.Coalescent;
import beast.base.evolution.tree.coalescent.ConstantPopulation;
import beast.base.inference.distribution.OneOnX;
import beast.base.inference.distribution.Prior;
import beast.base.inference.parameter.RealParameter;

/**
 * Diagnostic for the coordinator's "genuine flat coalescent/popSize ridge" hypothesis for the
 * live MPOX runaway-tree-growth report: with tree height and popSize scaling up together
 * (proportionally, same topology), does Coalescent+PopSizePrior(OneOnX) logP stay flat (a ridge
 * that costs nothing to climb) or does it properly penalize larger scale?
 *
 * By hand: Kingman's coalescent logP per interval is -C(k,2)/N * w + log(C(k,2)/N). Scaling both
 * w and N by s: the first term is scale-invariant (s cancels), but the second term decreases by
 * log(s) per coalescent interval (n-1 of them for n taxa). OneOnX(N) contributes another -log(s).
 * Combined: -n*log(s) -- NOT flat, should strictly penalize larger s. This test verifies that
 * derivation empirically against the real BEAST2 classes actually used in the XML.
 */
public class CoalescentPopSizeScalingDiagnosticTest {

    @Test
    public void coalescentPlusPopSizePriorPenalizesProportionalScaling() throws Exception {
        Alignment fullAlignment = alignment(new String[] {"A", "B", "C", "D", "E", "F", "G", "H"});
        TreeParser tree = tree(fullAlignment,
                "(((A:1.0,B:1.0):1.0,(C:1.0,D:1.0):1.0):1.0,((E:1.0,F:1.0):1.0,(G:1.0,H:1.0):1.0):1.0):0.0");

        // new RealParameter(String) sets lower=upper=0.0 (a raw init() shortcut, not
        // initAndValidate()'s "default -infinity/+infinity" path) -- explicitly widen bounds via
        // initByName, matching the real XML's popSize (lower="0.0", no explicit upper)
        RealParameter popSize = new RealParameter();
        popSize.initByName("value", "10.0", "lower", 0.0);
        ConstantPopulation popModel = new ConstantPopulation();
        popModel.initByName("popSize", popSize);

        Coalescent coalescent = new Coalescent();
        coalescent.initByName("treeIntervals", intervals(tree), "populationModel", popModel);

        OneOnX oneOnX = new OneOnX();
        Prior popSizePrior = new Prior();
        popSizePrior.initByName("x", popSize, "distr", oneOnX);

        double basePopSize = 10.0;
        double[] scales = {1.0, 10.0, 100.0, 1000.0};
        double[] combinedLogPs = new double[scales.length];

        Node root = tree.getRoot();
        double[] baseHeights = new double[tree.getNodeCount()];
        for (Node n : tree.getNodesAsArray()) {
            baseHeights[n.getNr()] = n.getHeight();
        }

        for (int i = 0; i < scales.length; i++) {
            double s = scales[i];
            for (Node n : tree.getNodesAsArray()) {
                if (!n.isLeaf()) {
                    n.setHeight(baseHeights[n.getNr()] * s);
                }
            }
            popSize.setValue(basePopSize * s);

            double coalLogP = coalescent.calculateLogP();
            double priorLogP = popSizePrior.calculateLogP();
            combinedLogPs[i] = coalLogP + priorLogP;

            System.out.println("scale=" + s + " popSize=" + popSize.getValue()
                    + " treeHeight=" + root.getHeight()
                    + " coalescent.logP=" + coalLogP + " popSizePrior.logP=" + priorLogP
                    + " combined=" + combinedLogPs[i]);
        }

        for (int i = 1; i < scales.length; i++) {
            assertTrue("coalescent+popSizePrior combined logP must strictly DECREASE as tree height "
                            + "and popSize scale up together proportionally (scale " + scales[i - 1]
                            + "x -> " + scales[i] + "x) -- got " + combinedLogPs[i - 1] + " -> "
                            + combinedLogPs[i] + " -- if this is flat or increasing, that's a real, "
                            + "pre-existing (not mixedEMAT-caused) ridge that would let tree height/"
                            + "popSize grow together for free",
                    combinedLogPs[i] < combinedLogPs[i - 1]);
        }
    }

    private beast.base.evolution.tree.TreeIntervals intervals(TreeParser tree) {
        beast.base.evolution.tree.TreeIntervals treeIntervals = new beast.base.evolution.tree.TreeIntervals();
        treeIntervals.initByName("tree", tree);
        return treeIntervals;
    }

    private Alignment alignment(String[] taxa) {
        Object[] args = new Object[taxa.length * 2 + 2];
        for (int i = 0; i < taxa.length; i++) {
            args[i * 2] = "sequence";
            args[i * 2 + 1] = new Sequence(taxa[i], "A");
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
}
