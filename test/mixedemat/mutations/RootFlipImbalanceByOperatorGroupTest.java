package mixedemat.mutations;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.PrintStream;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.junit.Test;

import beast.base.core.BEASTInterface;
import beast.base.inference.Logger;
import beast.base.inference.Runnable;
import beast.base.parser.XMLParser;
import mixedemat.operators.RootStateOperator;

/**
 * One-off diagnostic (not an assertion-based test): isolates which companion operator
 * group, when combined with RootStateOperator, produces the rootFlipUp > rootFlipDown
 * acceptance imbalance observed on my-tests/simulation2/test.xml (RootStateOperator alone
 * is balanced, per its own Hastings-balance test; the imbalance only appears "combined with
 * other operators" per the user). Runs several operator-weight variants of the same XML and
 * reports each variant's final rootFlipUp/rootFlipDown accept tally, parsed directly from
 * RootStateOperator's own debug System.err output.
 */
public class RootFlipImbalanceByOperatorGroupTest {

    private static final String[] MUTATION_OPS = {
            "MutationTimeOperator", "MutationBranchOperator", "MutationClassOperator",
            "MutationTriangleOperator", "MutationDetourOperator"
    };
    private static final String[] TREE_OPS = {
            "WilsonBalding", "SubtreeSlide", "Uniform", "TreeScaler", "TreeRootScaler",
            "Narrow", "Wide"
    };
    private static final String[] PARAM_OPS = {
            "KappaScaler", "FrequenciesExchanger", "ClockRateScaler"
    };

    // original weight for each operator id, as it appears in test.xml (0.0 disables it)
    private static final Map<String, String> ORIGINAL_WEIGHT = new LinkedHashMap<>();
    static {
        ORIGINAL_WEIGHT.put("MutationTimeOperator", "1.0");
        ORIGINAL_WEIGHT.put("MutationBranchOperator", "1.0");
        ORIGINAL_WEIGHT.put("MutationClassOperator", "1.0");
        ORIGINAL_WEIGHT.put("MutationTriangleOperator", "1.0");
        ORIGINAL_WEIGHT.put("MutationDetourOperator", "1.0");
        ORIGINAL_WEIGHT.put("RootStateOperator", "1.0");
        ORIGINAL_WEIGHT.put("WilsonBalding", "1.0");
        ORIGINAL_WEIGHT.put("SubtreeSlide", "0.0");
        ORIGINAL_WEIGHT.put("Uniform", "10.0");
        ORIGINAL_WEIGHT.put("TreeScaler", "1.0");
        ORIGINAL_WEIGHT.put("TreeRootScaler", "1.0");
        ORIGINAL_WEIGHT.put("Narrow", "1.0");
        ORIGINAL_WEIGHT.put("Wide", "1.0");
        ORIGINAL_WEIGHT.put("KappaScaler", "1.0");
        ORIGINAL_WEIGHT.put("FrequenciesExchanger", "0.0");
        ORIGINAL_WEIGHT.put("ClockRateScaler", "0.0");
    }

    private static final Pattern ROOT_FLIP_LINE = Pattern.compile(
            "rootFlipUp=(\\d+)/(\\d+) rootFlipDown=(\\d+)/(\\d+)");

    @Test
    public void reportImbalanceByOperatorGroup() throws Exception {
        Logger.FILE_MODE = Logger.LogFileMode.overwrite;

        File sourceXml = new File("my-tests/simulation2/test.xml");
        String xmlText = Files.readString(sourceXml.toPath());

        System.out.println();
        System.out.println("variant\tupAccepts\tupAttempts\tdownAccepts\tdownAttempts");

        String[] half1 = {"MutationTimeOperator", "MutationBranchOperator", "MutationClassOperator"};
        String[] half2 = {"MutationTriangleOperator", "MutationDetourOperator"};

        runVariant("RootPlusTreePlus_Half1", xmlText, 150000, concat(TREE_OPS, half1));
        runVariant("RootPlusTreePlus_Half2", xmlText, 150000, concat(TREE_OPS, half2));
    }

    private static String[] concat(String[] a, String[] b) {
        String[] result = new String[a.length + b.length];
        System.arraycopy(a, 0, result, 0, a.length);
        System.arraycopy(b, 0, result, a.length, b.length);
        return result;
    }

    /** Runs one variant: RootStateOperator at its original weight, extraOpsToKeep at their
     * original weights, every other operator forced to weight 0. */
    private void runVariant(String label, String xmlText, int chainLength, String[] extraOpsToKeep) throws Exception {
        String patched = xmlText;

        java.util.Set<String> keep = new java.util.HashSet<>();
        keep.add("RootStateOperator");
        for (String id : extraOpsToKeep) {
            keep.add(id);
        }

        for (String id : ORIGINAL_WEIGHT.keySet()) {
            String weight = keep.contains(id) ? ORIGINAL_WEIGHT.get(id) : "0.0";
            patched = setOperatorWeight(patched, id, weight);
        }

        patched = patched.replaceAll("chainLength=\"\\d+\"", "chainLength=\"" + chainLength + "\"")
                .replaceAll("fileName=\"sim\\.log\"", "fileName=\"/tmp/rootflip-diag-sim-" + label + ".log\"")
                .replaceAll("fileName=\"sample\\.trees\"", "fileName=\"/tmp/rootflip-diag-sample-" + label + ".trees\"");

        Path tmp = Files.createTempFile("rootflip-diag-" + label + "-", ".xml");
        try (PrintWriter out = new PrintWriter(tmp.toFile())) {
            out.print(patched);
        }

        ByteArrayOutputStream captured = new ByteArrayOutputStream();
        PrintStream realErr = System.err;
        System.setErr(new PrintStream(captured));
        try {
            XMLParser parser = new XMLParser();
            Runnable runnable = parser.parseFile(tmp.toFile());
            Map<String, BEASTInterface> idMap = parser.getIDMap();
            ((RootStateOperator) idMap.get("RootStateOperator")).setDebug(true);
            runnable.run();
        } finally {
            System.setErr(realErr);
        }

        String output = captured.toString();
        Matcher m = ROOT_FLIP_LINE.matcher(output);
        int upAccepts = -1, upAttempts = -1, downAccepts = -1, downAttempts = -1;
        while (m.find()) {
            upAccepts = Integer.parseInt(m.group(1));
            upAttempts = Integer.parseInt(m.group(2));
            downAccepts = Integer.parseInt(m.group(3));
            downAttempts = Integer.parseInt(m.group(4));
        }

        System.out.println(label + "\t" + upAccepts + "\t" + upAttempts + "\t" + downAccepts + "\t" + downAttempts);
    }

    private String setOperatorWeight(String xmlText, String operatorId, String newWeight) {
        Pattern p = Pattern.compile(
                "(<operator\\s+id=\"" + Pattern.quote(operatorId) + "\"[^>]*?weight=\")[0-9.]+(\")",
                Pattern.DOTALL);
        Matcher m = p.matcher(xmlText);
        if (!m.find()) {
            throw new IllegalStateException("could not find operator " + operatorId + " to set its weight");
        }
        return m.replaceFirst(Matcher.quoteReplacement(m.group(1)) + newWeight + Matcher.quoteReplacement(m.group(2)));
    }
}
