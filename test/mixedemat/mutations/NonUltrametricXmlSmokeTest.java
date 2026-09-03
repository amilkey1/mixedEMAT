package mixedemat.mutations;

import java.io.File;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;

import org.junit.Test;

import beast.base.inference.Logger;
import beast.base.inference.Runnable;
import beast.base.parser.XMLParser;

/**
 * One-off smoke test (not meant to stay in the tree): confirms my-tests/simulation3/test.xml
 * and core-test.xml, after adding per-tip MRCAPrior tip-height priors and a TipDatesRandomWalker
 * operator to allow non-ultrametric trees, actually parse and run a short chain without
 * exceptions.
 */
public class NonUltrametricXmlSmokeTest {

    @Test
    public void testXmlRunsShortChain() throws Exception {
        runShort(new File("my-tests/simulation3/test.xml"), "test");
    }

    @Test
    public void coreTestXmlRunsShortChain() throws Exception {
        runShort(new File("my-tests/simulation3/core-test.xml"), "core-test");
    }

    private void runShort(File sourceXml, String label) throws Exception {
        Logger.FILE_MODE = Logger.LogFileMode.overwrite;

        String xmlText = Files.readString(sourceXml.toPath());
        String patched = xmlText
                .replaceAll("chainLength=\"\\d+\"", "chainLength=\"200\"")
                .replaceAll("fileName=\"sim\\.log\"", "fileName=\"/tmp/nonultra-smoke-" + label + ".log\"")
                .replaceAll("fileName=\"core-test\\.log\"", "fileName=\"/tmp/nonultra-smoke-" + label + ".log\"")
                .replaceAll("fileName=\"sample\\.trees\"", "fileName=\"/tmp/nonultra-smoke-" + label + ".trees\"")
                .replaceAll("fileName=\"core-test\\.trees\"", "fileName=\"/tmp/nonultra-smoke-" + label + ".trees\"");

        Path tmp = Files.createTempFile("nonultra-smoke-" + label + "-", ".xml");
        try (PrintWriter out = new PrintWriter(tmp.toFile())) {
            out.print(patched);
        }

        XMLParser parser = new XMLParser();
        Runnable runnable = parser.parseFile(tmp.toFile());
        runnable.run();

        System.out.println(label + ": completed without exception");
    }
}
