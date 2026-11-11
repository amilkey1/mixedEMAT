package mixedemat.likelihood;

import static org.junit.Assume.assumeTrue;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import org.junit.Test;

import beast.base.inference.Logger;
import beast.base.inference.MCMC;
import beast.base.parser.XMLParser;
import beast.base.util.Randomizer;

/**
 * Runs a real analysis XML through BEAST's own MCMC loop (store, propose, calculate, accept or
 * restore) with a {@link ConsistencyChecker} attached as a logger, so every step checks that the
 * compound likelihood's cached value still matches its children and that a full recompute agrees.
 *
 * <p>This is the check behind the "Likelihood incorrectly calculated" report, where the compound
 * {@code likelihood} held a value that was not the sum of the tree likelihood and the EMAT
 * likelihood although each of them was right on its own. BEAST itself only looks every 10,000
 * samples (and every sample for the first 6,000 with {@code -Dbeast.debug=true}); this looks at
 * every step for as long as it runs.
 *
 * <p>It needs an analysis XML with unknown bases and a gamma site model, such as a subsample of the
 * H3N2 data. It does not run unless the XML is given:
 * <pre>
 * python3 my-tests/empirical-tests/h3n2/make_h3n2_xmls.py --taxa 300
 * java -Dconsistency.xml=my-tests/empirical-tests/h3n2/H3N2_coalescent_mixedemat_gamma4_300taxa.xml \
 *      -Dconsistency.chain=200000 -Dconsistency.seed=1 \
 *      -cp "build:build-test:lib/*:beast-source/lib/*:beast-source/lib/junit/*:../beast2/build:&lt;feast.jar&gt;" \
 *      org.junit.runner.JUnitCore mixedemat.likelihood.CompoundLikelihoodConsistencyTest
 * </pre>
 * Properties: {@code consistency.xml} (required), {@code consistency.chain} (default 100000),
 * {@code consistency.seed} (default 1), {@code consistency.fullEvery} (default 1000). The XML's
 * data file is looked up next to the XML, so run it from the XML's own directory or give an
 * absolute path to the data in the XML.
 */
public class CompoundLikelihoodConsistencyTest {

    @Test
    public void compoundLikelihoodStaysEqualToItsParts() throws Exception {
        String xmlPath = System.getProperty("consistency.xml");
        assumeTrue("set -Dconsistency.xml=<analysis xml> to run this test", xmlPath != null);

        long chain = Long.getLong("consistency.chain", 100_000L);
        long seed = Long.getLong("consistency.seed", 1L);
        int fullEvery = Integer.getInteger("consistency.fullEvery", 1000);

        File xml = new File(xmlPath).getAbsoluteFile();
        String text = new String(Files.readAllBytes(xml.toPath()), StandardCharsets.UTF_8);

        String swapped = text.replaceFirst("chainLength=\"\\d+\"", "chainLength=\"" + chain + "\"");

        // work in a scratch copy next to the XML so its relative data file and its log files
        // resolve, without overwriting the real logs
        Path dir = xml.getParentFile().toPath();
        Path scratch = Files.createTempFile(dir, "consistency-", ".xml");
        try {
            Files.write(scratch, swapped.getBytes(StandardCharsets.UTF_8));
            Randomizer.setSeed(seed);
            XMLParser parser = new XMLParser();
            MCMC mcmc = (MCMC) parser.parseFile(scratch.toFile());
            mcmc.setStateFile(scratch.toString() + ".state", false);

            // checked at the end of every step, once the proposal has been accepted or restored
            ConsistencyChecker checker = new ConsistencyChecker(
                    mcmc.posteriorInput.get(), mcmc.startStateInput.get(), fullEvery);
            Logger checkerLogger = new Logger();
            checkerLogger.initByName("logEvery", 1, "log", checker,
                    "fileName", scratch.toString() + ".checker.log");
            mcmc.loggersInput.get().add(checkerLogger);

            mcmc.run();
        } finally {
            String base = scratch.getFileName().toString().replace(".xml", "");
            File[] leftovers = dir.toFile().listFiles((d, n) -> n.startsWith(base));
            if (leftovers != null) {
                for (File f : leftovers) {
                    f.delete();
                }
            }
        }
    }
}
