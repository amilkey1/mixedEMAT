package mixedemat.mutations;

import java.io.File;

import beast.base.inference.Logger;
import beast.base.inference.Runnable;
import beast.base.parser.XMLParser;

/**
 * Standalone runner (not a JUnit test) that parses a real BEAST2 XML analysis file and
 * times a full {@code run()} of its MCMC chain, for comparing the mixedEMAT split
 * (cached EmatLikelihood + parsimony-informative TreeLikelihood, {@code test.xml}'s
 * approach) against the plain core-BEAST2 single-TreeLikelihood approach
 * ({@code core-test.xml}) end to end, using each analysis's own real, differently
 * weighted operator schedule -- not just a single likelihood's calculateLogP() in
 * isolation, since the two approaches explore different operator spaces (test.xml adds
 * six mutation-specific operators core-test.xml doesn't have at all).
 *
 * <p>Usage: {@code java ... XmlPosteriorBenchmarkRunner <path-to-xml> <label>}. The
 * caller is expected to have already prepared a working copy of the XML with a reduced
 * {@code chainLength} and logger {@code fileName}s redirected away from the repo's real
 * output files -- this class doesn't modify the file itself.
 */
public class XmlPosteriorBenchmarkRunner {

    public static void main(String[] args) throws Exception {
        String xmlPath = args[0];
        String label = args.length > 1 ? args[1] : xmlPath;

        Logger.FILE_MODE = Logger.LogFileMode.overwrite;

        XMLParser parser = new XMLParser();
        Runnable runnable = parser.parseFile(new File(xmlPath));

        long start = System.nanoTime();
        runnable.run();
        long elapsedNanos = System.nanoTime() - start;

        System.out.println();
        System.out.println("BENCHMARK_RESULT label=" + label
                + " elapsedMs=" + (elapsedNanos / 1_000_000.0));
    }
}
