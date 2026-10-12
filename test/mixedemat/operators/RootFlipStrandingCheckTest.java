package mixedemat.operators;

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
import beast.base.evolution.tree.TreeInterface;
import beast.base.inference.Logger;
import beast.base.inference.Runnable;
import beast.base.parser.XMLParser;
import mixedemat.mutations.MutationStore;

/**
 * One-off diagnostic (not an assertion-based test): directly checks whether
 * RootStateOperator's up/down accept imbalance (confirmed via
 * RootFlipImbalanceByOperatorGroupTest to appear specifically with
 * MutationTriangleOperator + MutationDetourOperator present) is actually caused by root-flip
 * pairs being permanently stranded -- i.e. one side's tag released (via
 * releaseRootFlipCompensation, called when Triangle/Detour touch a tagged mutation) while the
 * other side is left untouched, so the flip can never be matched and reversed by
 * RootStateOperator.proposeDown again.
 *
 * <p>Method: after a run, (upAccepts - downAccepts) is the net number of "open" flips --
 * either still-tagged-and-not-yet-reversed, or permanently stranded. Separately,
 * MutationMoveController.findRootFlipDownEligibleSites(...) counts flips that are STILL
 * properly tagged and matchable right now. If (net open) is much larger than (still
 * matchable), the gap is the stranded count -- flips that used to be reversible but no longer
 * are, with no tag left to explain why.
 */
public class RootFlipStrandingCheckTest {

    private static final String[] TREE_OPS = {
            "WilsonBalding", "SubtreeSlide", "Uniform", "TreeScaler", "TreeRootScaler",
            "Narrow", "Wide"
    };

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
    public void checkForStrandedRootFlips() throws Exception {
        Logger.FILE_MODE = Logger.LogFileMode.overwrite;

        File sourceXml = new File("my-tests/simulation2/test.xml");
        String xmlText = Files.readString(sourceXml.toPath());

        System.out.println();
        System.out.println("variant\tupAccepts\tdownAccepts\tnetOpen\tstillMatchable\tstrandedEstimate");

        // confirmed imbalance-producing combo
        runVariant("TrianglePlusDetour", xmlText, 150000,
                new String[] {"MutationTriangleOperator", "MutationDetourOperator"});

        // confirmed-balanced combo, as a control on the methodology itself
        runVariant("TimeBranchClass_control", xmlText, 150000,
                new String[] {"MutationTimeOperator", "MutationBranchOperator", "MutationClassOperator"});
    }

    private void runVariant(String label, String xmlText, int chainLength, String[] extraOpsToKeep) throws Exception {
        String patched = xmlText;

        java.util.Set<String> keep = new java.util.HashSet<>();
        keep.add("RootStateOperator");
        for (String id : TREE_OPS) {
            keep.add(id);
        }
        for (String id : extraOpsToKeep) {
            keep.add(id);
        }

        for (String id : ORIGINAL_WEIGHT.keySet()) {
            String weight = keep.contains(id) ? ORIGINAL_WEIGHT.get(id) : "0.0";
            patched = setOperatorWeight(patched, id, weight);
        }

        patched = patched.replaceAll("chainLength=\"\\d+\"", "chainLength=\"" + chainLength + "\"")
                .replaceAll("fileName=\"sim\\.log\"", "fileName=\"/tmp/rootflip-strand-" + label + ".log\"")
                .replaceAll("fileName=\"sample\\.trees\"", "fileName=\"/tmp/rootflip-strand-" + label + ".trees\"");

        Path tmp = Files.createTempFile("rootflip-strand-" + label + "-", ".xml");
        try (PrintWriter out = new PrintWriter(tmp.toFile())) {
            out.print(patched);
        }

        ByteArrayOutputStream captured = new ByteArrayOutputStream();
        PrintStream realErr = System.err;
        System.setErr(new PrintStream(captured));

        XMLParser parser = new XMLParser();
        Map<String, BEASTInterface> idMap;
        try {
            Runnable runnable = parser.parseFile(tmp.toFile());
            idMap = parser.getIDMap();
            ((RootStateOperator) idMap.get("RootStateOperator")).setDebug(true);
            runnable.run();
        } finally {
            System.setErr(realErr);
        }

        String output = captured.toString();
        Matcher m = ROOT_FLIP_LINE.matcher(output);
        int upAccepts = -1, downAccepts = -1;
        while (m.find()) {
            upAccepts = Integer.parseInt(m.group(1));
            downAccepts = Integer.parseInt(m.group(3));
        }

        MutationStore mutationStore = (MutationStore) idMap.get("mutationStore");
        TreeInterface tree = (TreeInterface) idMap.get("tree");
        int stillMatchable = MutationMoveController.findRootFlipDownEligibleSites(mutationStore, tree,
                ((RootStateOperator) idMap.get("RootStateOperator")).likelihoodInput).size();

        int netOpen = upAccepts - downAccepts;
        int strandedEstimate = netOpen - stillMatchable;

        System.out.println(label + "\t" + upAccepts + "\t" + downAccepts + "\t" + netOpen
                + "\t" + stillMatchable + "\t" + strandedEstimate);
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
