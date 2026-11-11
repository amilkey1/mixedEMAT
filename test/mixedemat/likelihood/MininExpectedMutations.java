package mixedemat.likelihood;

import java.io.BufferedReader;
import java.io.FileReader;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.EigenDecomposition;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.HKY;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;

/**
 * The expected number of mutations EMAT's chain should hold, from Felsenstein pruning with the counting
 * method of Minin and Suchard, for a real analysis.
 *
 * <p>For each tree in a BEAST {@code .trees} file, and the parameters on the matching row of the
 * {@code .log} (kappa, gamma shape, frequencies), it sums the expected number of substitutions over the
 * columns EMAT tracks, counting only branches with a known tip beneath them. The columns EMAT tracks are
 * the ones {@code ParsimonyFilteredAlignment} sends to it: constant columns (with or without unknowns)
 * and singleton columns with no unknowns. Columns that are entirely unknown, and the variable columns
 * the Felsenstein side takes, contribute nothing. The mean of that expectation over the sampled trees is
 * what the chain's mean {@code totalMutations} should equal.
 *
 * <pre>
 * java -cp ... mixedemat.likelihood.MininExpectedMutations data.fasta chain.trees chain.log clockRate [burnInFraction]
 * clockRate is a number, or the word "log" to use each sample's own clockRate column from the log
 * -Dminin.gammaCategories=N sets the number of gamma rate categories (default 4; a large N approximates continuous gamma)
 * </pre>
 * HKY with a gamma(4) site model, as in the nicola-test XMLs; a log without a gammaShape column is read as a
 * single rate.
 */
public final class MininExpectedMutations {

    private MininExpectedMutations() {
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 4) {
            System.err.println("usage: MininExpectedMutations data.fasta chain.trees chain.log clockRate|log [burnInFraction]");
            System.exit(1);
        }
        String fasta = args[0];
        String treesFile = args[1];
        String logFile = args[2];
        boolean clockFromLog = args[3].equalsIgnoreCase("log");
        double clock = clockFromLog ? Double.NaN : Double.parseDouble(args[3]);
        double burnIn = args.length > 4 ? Double.parseDouble(args[4]) : 0.2;

        // ---- data: distinct columns with their counts, sorted into the classes EMAT cares about ----
        List<String> names = new ArrayList<>();
        List<StringBuilder> seqs = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(new FileReader(fasta))) {
            String line;
            while ((line = r.readLine()) != null) {
                line = line.trim();
                if (line.startsWith(">")) {
                    names.add(line.substring(1));
                    seqs.add(new StringBuilder());
                } else if (!line.isEmpty()) {
                    seqs.get(seqs.size() - 1).append(line.toUpperCase());
                }
            }
        }
        int nTaxa = names.size();
        int nSites = seqs.get(0).length();
        Map<String, Integer> columnCounts = new LinkedHashMap<>();
        char[] column = new char[nTaxa];
        for (int j = 0; j < nSites; j++) {
            for (int t = 0; t < nTaxa; t++) {
                column[t] = seqs.get(t).charAt(j);
            }
            columnCounts.merge(new String(column), 1, Integer::sum);
        }
        // class: 0 constant, 1 constant with unknowns, 2 singleton (no unknowns), -1 not tracked by EMAT
        String[] patterns = columnCounts.keySet().toArray(new String[0]);
        int[] weight = new int[patterns.length];
        int[] kind = new int[patterns.length];
        int[][] states = new int[patterns.length][nTaxa];
        long[] sitesOfKind = new long[3];
        long untracked = 0;
        for (int p = 0; p < patterns.length; p++) {
            weight[p] = columnCounts.get(patterns[p]);
            int[] counts = new int[4];
            int unknown = 0;
            for (int t = 0; t < nTaxa; t++) {
                int s = "ACGT".indexOf(patterns[p].charAt(t));
                states[p][t] = s;
                if (s < 0) {
                    unknown++;
                } else {
                    counts[s]++;
                }
            }
            int known = nTaxa - unknown, distinct = 0, majority = 0;
            for (int c : counts) {
                if (c > 0) {
                    distinct++;
                }
                majority = Math.max(majority, c);
            }
            if (known == 0) {
                kind[p] = -1;
            } else if (distinct == 1) {
                kind[p] = unknown > 0 ? 1 : 0;
            } else if (unknown == 0 && known - majority == 1) {
                kind[p] = 2;
            } else {
                kind[p] = -1;
            }
            if (kind[p] >= 0) {
                sitesOfKind[kind[p]] += weight[p];
            } else {
                untracked += weight[p];
            }
        }
        System.out.printf("%d taxa, %d columns, %d distinct patterns; EMAT columns: %d constant, %d constant with unknowns, "
                + "%d singleton; not tracked (all unknown or variable): %d%n", nTaxa, nSites, patterns.length,
                sitesOfKind[0], sitesOfKind[1], sitesOfKind[2], untracked);

        // ---- the chain's log, by sample number ----
        Map<Long, Map<String, Double>> logRows = new HashMap<>();
        List<String> header = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(new FileReader(logFile))) {
            String line;
            while ((line = r.readLine()) != null) {
                if (line.startsWith("#") || line.isEmpty()) {
                    continue;
                }
                String[] f = line.split("\t");
                if (header.isEmpty()) {
                    for (String h : f) {
                        header.add(h);
                    }
                    continue;
                }
                Map<String, Double> row = new HashMap<>();
                for (int i = 0; i < f.length && i < header.size(); i++) {
                    try {
                        row.put(header.get(i), Double.parseDouble(f[i]));
                    } catch (NumberFormatException e) {
                        // not a number
                    }
                }
                logRows.put((long) (double) row.get("Sample"), row);
            }
        }
        boolean hasGamma = header.contains("gammaShape");

        // ---- the trees ----
        String text;
        try (BufferedReader r = new BufferedReader(new FileReader(treesFile))) {
            StringBuilder sb = new StringBuilder();
            String line;
            while ((line = r.readLine()) != null) {
                sb.append(line).append('\n');
            }
            text = sb.toString();
        }
        Map<String, String> translate = new HashMap<>();
        int tr = text.indexOf("Translate");
        if (tr >= 0) {
            String block = text.substring(tr + "Translate".length(), text.indexOf(';', tr));
            Matcher m = Pattern.compile("(\\d+)\\s+([^,;\\s]+)").matcher(block);
            while (m.find()) {
                translate.put(m.group(1), m.group(2));
            }
        }
        Matcher treeMatcher = Pattern.compile("tree\\s+STATE_(\\d+)\\s*=\\s*(?:\\[[^\\]]*\\]\\s*)?([^;]*);").matcher(text);
        List<long[]> dummy = new ArrayList<>();
        List<Long> sampleNumbers = new ArrayList<>();
        List<String> newicks = new ArrayList<>();
        while (treeMatcher.find()) {
            sampleNumbers.add(Long.parseLong(treeMatcher.group(1)));
            newicks.add(treeMatcher.group(2));
        }
        long last = sampleNumbers.get(sampleNumbers.size() - 1);
        long first = (long) (burnIn * last);

        Object[] alignmentArgs = new Object[nTaxa * 2 + 2];
        for (int i = 0; i < nTaxa; i++) {
            alignmentArgs[2 * i] = "sequence";
            alignmentArgs[2 * i + 1] = new Sequence(names.get(i), "A");
        }
        alignmentArgs[alignmentArgs.length - 2] = "dataType";
        alignmentArgs[alignmentArgs.length - 1] = "nucleotide";
        Alignment taxaOnly = new Alignment();
        taxaOnly.initByName(alignmentArgs);
        Map<String, Integer> taxonIndex = new HashMap<>();
        for (int i = 0; i < nTaxa; i++) {
            taxonIndex.put(names.get(i), i);
        }

        System.out.printf("%d trees; using samples %d to %d (first %.0f%% dropped); clock rate %s%n",
                newicks.size(), first, last, burnIn * 100, clockFromLog ? "(each sample's own, from the log)" : String.valueOf(clock));
        double sumTracked = 0.0, sumUntracked = 0.0, sumSq = 0.0, sumChain = 0.0;
        double[] sumKind = new double[3];
        int used = 0;
        for (int k = 0; k < newicks.size(); k++) {
            long sample = sampleNumbers.get(k);
            Map<String, Double> row = logRows.get(sample);
            if (sample < first || row == null) {
                continue;
            }
            String newick = newicks.get(k).replaceAll("\\[[^\\]]*\\]", "");
            if (!translate.isEmpty()) {
                Matcher m = Pattern.compile("(?<=[(,])(\\d+)(?=:)").matcher(newick);
                StringBuffer sb = new StringBuffer();
                while (m.find()) {
                    m.appendReplacement(sb, Matcher.quoteReplacement(translate.get(m.group(1))));
                }
                m.appendTail(sb);
                newick = sb.toString();
            }
            TreeParser tree = new TreeParser();
            tree.initByName("taxa", taxaOnly, "newick", newick + ";", "IsLabelledNewick", true, "adjustTipHeights", false);

            Frequencies freqs = new Frequencies();
            freqs.initByName("frequencies", new RealParameter(row.get("freqParameter.1") + " " + row.get("freqParameter.2")
                    + " " + row.get("freqParameter.3") + " " + row.get("freqParameter.4")));
            HKY hky = new HKY();
            hky.initByName("kappa", new RealParameter(Double.toString(row.get("kappa"))), "frequencies", freqs);
            SiteModel siteModel = new SiteModel();
            if (hasGamma) {
                siteModel.initByName("substModel", hky, "gammaCategoryCount", Integer.getInteger("minin.gammaCategories", 4), "shape",
                        new RealParameter(Double.toString(row.get("gammaShape"))));
            } else {
                siteModel.initByName("substModel", hky);
            }
            double[][] q = rateMatrix(hky);
            double clockRate = clockFromLog ? row.get("clockRate") : clock;
            MininExpectedSubstitutions counter = new MininExpectedSubstitutions(tree.getRoot(), q, hky.getFrequencies(), clockRate,
                    siteModel.getCategoryRates(null), siteModel.getCategoryProportions(null),
                    leaf -> taxonIndex.get(leaf.getID()));

            double tracked = 0.0, untrackedBranches = 0.0;
            double[] byKind = new double[3];
            for (int p = 0; p < patterns.length; p++) {
                if (kind[p] < 0) {
                    continue;
                }
                MininExpectedSubstitutions.Result res = counter.expected(states[p]);
                tracked += weight[p] * res.known;
                untrackedBranches += weight[p] * res.unknownBranches;
                byKind[kind[p]] += weight[p] * res.known;
            }
            sumTracked += tracked;
            sumSq += tracked * tracked;
            sumUntracked += untrackedBranches;
            for (int i = 0; i < 3; i++) {
                sumKind[i] += byKind[i];
            }
            if (row.containsKey("totalMutations")) {
                sumChain += row.get("totalMutations");
            }
            used++;
        }
        double mean = sumTracked / used;
        double sd = Math.sqrt(Math.max(0.0, sumSq / used - mean * mean));
        System.out.printf("%n%d samples%n", used);
        System.out.printf("expected mutations tracked by EMAT (known branches, EMAT columns): mean %.2f over the sampled trees "
                + "(sd across trees %.2f)%n", mean, sd);
        System.out.printf("   of which: constant columns %.2f, constant columns with unknowns %.2f, singleton columns %.2f%n",
                sumKind[0] / used, sumKind[1] / used, sumKind[2] / used);
        System.out.printf("expected substitutions on branches with no known tip (not tracked, NOT in the number above): %.2f%n",
                sumUntracked / used);
        if (sumChain > 0) {
            System.out.printf("the chain's own mean totalMutations over the same samples: %.2f%n", sumChain / used);
            System.out.printf("chain minus expectation: %+.2f (%+.1f%%)%n", sumChain / used - mean, 100.0 * (sumChain / used - mean) / mean);
        }
    }

    private static double[][] rateMatrix(HKY hky) {
        EigenDecomposition eigen = hky.getEigenDecomposition(null);
        double[] e = eigen.getEigenValues();
        double[] v = eigen.getEigenVectors();
        double[] vInv = eigen.getInverseEigenVectors();
        double[][] q = new double[4][4];
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                double s = 0.0;
                for (int k = 0; k < 4; k++) {
                    s += v[i * 4 + k] * e[k] * vInv[k * 4 + j];
                }
                q[i][j] = s;
            }
        }
        return q;
    }
}
