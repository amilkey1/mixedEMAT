package mixedemat.mutations;

import java.io.File;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

import org.junit.Test;

import beast.base.core.BEASTInterface;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeInterface;
import beast.base.inference.Logger;
import beast.base.inference.Runnable;
import beast.base.parser.XMLParser;

/**
 * One-off diagnostic (not an assertion-based test): runs fresh, increasing-chainLength
 * copies of my-tests/simulation2/test.xml (now gap-free, per the ruled-out gap hypothesis)
 * and reports tree.treeLength / tree.height / totalMutations at each length, to see
 * whether growth is bounded or unbounded. Meant to be run twice -- once with the current
 * code, once with EmatLikelihood.traverse()'s Jacobian term
 * ({@code logPHolder[0] += nMutationsOnBranch * Math.log(branchTime);}) temporarily
 * commented out -- comparing the two trends against each other.
 */
public class JacobianTermGrowthDiagnosticTest {

    @Test
    public void reportTreeAndMutationGrowth() throws Exception {
        Logger.FILE_MODE = Logger.LogFileMode.overwrite;

        File sourceXml = new File("my-tests/simulation2/test.xml");
        String xmlText = Files.readString(sourceXml.toPath());

        int[] chainLengths = {2000, 10000, 30000, 60000};

        System.out.println();
        System.out.println("chainLength\ttreeHeight\ttreeLength\ttotalMutations");

        for (int chainLength : chainLengths) {
            File tmpXml = patchXml(xmlText, chainLength);

            XMLParser parser = new XMLParser();
            Runnable runnable = parser.parseFile(tmpXml);
            runnable.run();

            Map<String, BEASTInterface> idMap = parser.getIDMap();
            TreeInterface tree = (TreeInterface) idMap.get("tree");
            MutationStore mutationStore = (MutationStore) idMap.get("mutationStore");

            double treeLength = 0.0;
            for (Node node : tree.getNodesAsArray()) {
                if (!node.isRoot()) {
                    treeLength += node.getLength();
                }
            }
            double treeHeight = tree.getRoot().getHeight();

            long totalMutations = 0;
            for (int count : mutationStore.getMutationCountsPerSite()) {
                totalMutations += count;
            }

            System.out.println(chainLength + "\t" + treeHeight + "\t" + treeLength + "\t" + totalMutations);
        }
    }

    /** Reduce chainLength and redirect logger output to scratch files so we don't touch the real run's output. */
    private File patchXml(String xmlText, int chainLength) throws Exception {
        String patched = xmlText
                .replaceAll("chainLength=\"\\d+\"", "chainLength=\"" + chainLength + "\"")
                .replaceAll("fileName=\"sim\\.log\"", "fileName=\"/tmp/jac-diag-sim-" + chainLength + ".log\"")
                .replaceAll("fileName=\"sample\\.trees\"", "fileName=\"/tmp/jac-diag-sample-" + chainLength + ".trees\"");

        Path tmp = Files.createTempFile("jac-diag-", ".xml");
        try (PrintWriter out = new PrintWriter(tmp.toFile())) {
            out.print(patched);
        }
        return tmp.toFile();
    }
}
