package mixedemat.mutations;

import java.io.File;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;

import org.junit.Test;

import beast.base.core.BEASTInterface;
import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.datatype.DataType;
import beast.base.inference.Logger;
import beast.base.inference.Runnable;
import beast.base.parser.XMLParser;

/**
 * One-off diagnostic (not an assertion-based test) investigating why
 * my-tests/simulation2/test.xml's uninformativeLikelihood declines while totalMutations
 * grows: runs fresh, reduced-chainLength copies of that XML at a few increasing lengths
 * and reports, at the end of each, total mutation count split by whether a site has a
 * gap/N in at least one taxon ("gapped-somewhere") vs never-gapped -- to check whether
 * gapped sites accumulate mutations disproportionately relative to their share of sites.
 */
public class GapMutationGrowthDiagnosticTest {

    @Test
    public void reportMutationGrowthByGapStatus() throws Exception {
        Logger.FILE_MODE = Logger.LogFileMode.overwrite;

        File sourceXml = new File("my-tests/simulation2/test.xml");
        String xmlText = Files.readString(sourceXml.toPath());

        int[] chainLengths = {2000, 10000, 30000};

        System.out.println();
        System.out.println("chainLength\tgappedSites\tnonGappedSites\tgappedMutSum\tnonGappedMutSum"
                + "\tgappedAvg\tnonGappedAvg\tratio(gapped/nonGapped)");

        for (int chainLength : chainLengths) {
            File tmpXml = patchXml(xmlText, chainLength);

            XMLParser parser = new XMLParser();
            Runnable runnable = parser.parseFile(tmpXml);
            runnable.run();

            Map<String, BEASTInterface> idMap = parser.getIDMap();
            MutationStore mutationStore = (MutationStore) idMap.get("mutationStore");
            // MutationStore's site indices are reindexed by the "uninformativeSites"
            // ParsimonyFilteredAlignment (its "data" input), not the raw "alignment"
            Alignment alignment = (Alignment) idMap.get("uninformativeSites");

            boolean[] gappedSomewhere = classifySites(alignment);
            int[] mutationCountsPerSite = mutationStore.getMutationCountsPerSite();

            long gappedMutSum = 0, nonGappedMutSum = 0;
            int gappedSites = 0, nonGappedSites = 0;
            for (int site = 0; site < gappedSomewhere.length; site++) {
                if (gappedSomewhere[site]) {
                    gappedMutSum += mutationCountsPerSite[site];
                    gappedSites++;
                } else {
                    nonGappedMutSum += mutationCountsPerSite[site];
                    nonGappedSites++;
                }
            }

            double gappedAvg = gappedSites == 0 ? 0.0 : (double) gappedMutSum / gappedSites;
            double nonGappedAvg = nonGappedSites == 0 ? 0.0 : (double) nonGappedMutSum / nonGappedSites;
            double ratio = nonGappedAvg == 0.0 ? Double.NaN : gappedAvg / nonGappedAvg;

            System.out.println(chainLength + "\t" + gappedSites + "\t" + nonGappedSites + "\t"
                    + gappedMutSum + "\t" + nonGappedMutSum + "\t" + gappedAvg + "\t" + nonGappedAvg
                    + "\t" + ratio);
        }
    }

    /** Site is "gapped-somewhere" if any taxon is ambiguous (gap/N) at that site. */
    private boolean[] classifySites(Alignment alignment) {
        int siteCount = alignment.getSiteCount();
        int taxonCount = alignment.getTaxonCount();
        DataType dataType = alignment.getDataType();
        int stateCount = dataType.getStateCount();

        boolean[] gappedSomewhere = new boolean[siteCount];
        for (int site = 0; site < siteCount; site++) {
            int patternIndex = alignment.getPatternIndex(site);
            for (int taxon = 0; taxon < taxonCount; taxon++) {
                if (alignment.getPattern(taxon, patternIndex) >= stateCount) {
                    gappedSomewhere[site] = true;
                    break;
                }
            }
        }
        return gappedSomewhere;
    }

    /** Reduce chainLength and redirect logger output to scratch files so we don't touch the real run's output. */
    private File patchXml(String xmlText, int chainLength) throws Exception {
        String patched = xmlText
                .replaceAll("chainLength=\"\\d+\"", "chainLength=\"" + chainLength + "\"")
                .replaceAll("fileName=\"sim\\.log\"", "fileName=\"/tmp/gap-diag-sim-" + chainLength + ".log\"")
                .replaceAll("fileName=\"sample\\.trees\"", "fileName=\"/tmp/gap-diag-sample-" + chainLength + ".trees\"");

        Path tmp = Files.createTempFile("gap-diag-", ".xml");
        try (PrintWriter out = new PrintWriter(tmp.toFile())) {
            out.print(patched);
        }
        return tmp.toFile();
    }
}
