package mixedemat.logger;

import java.io.PrintStream;
import java.util.List;

import beast.base.core.BEASTObject;
import beast.base.core.Input;
import beast.base.core.Loggable;
import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.tree.TreeInterface;

import mixedemat.mutations.MutationStore;
import mixedemat.operators.MutationMoveController;

public class MutationCountLogger extends BEASTObject implements Loggable {

    final public Input<MutationStore> mutationStoreInput = new Input<>(
            "mutationStore", "mutation history being logged", Input.Validate.REQUIRED);
    final public Input<TreeInterface> treeInput = new Input<>(
            "tree", "tree the mutation history is defined on", Input.Validate.REQUIRED);
    final public Input<String> taxonInput = new Input<>(
            "taxon", "taxon whose branch is logged (unused when mode is 'total' or 'totalroundtrips')");
    final public Input<Integer> siteInput = new Input<>(
            "site", "site index within the alignment (unused when mode is 'total' or 'totalroundtrips')", 0);
    final public Input<String> modeInput = new Input<>(
            "mode", "'mutations' (raw count on taxon's branch/site), 'roundtrips' (self-cancelling pair "
                    + "count on taxon's branch/site), 'total' (raw mutation count across the whole tree), "
                    + "'totalroundtrips' (self-cancelling pair count across the whole tree), "
                    + "'totalconstant' (mutations at sites whose observed pattern is constant, so every "
                    + "one of them is reverted or hidden in an unknown subtree and leaves no footprint "
                    + "in the data), or 'totalsingleton' (mutations at sites with exactly one derived "
                    + "taxon, the visible ones)", "roundtrips");

    private MutationStore mutationStore;
    private int nodeId;
    private int site;
    private String mode;

    // which sites the 'totalconstant' / 'totalsingleton' modes sum over, worked out once
    private boolean[] siteSelected;

    @Override
    public void initAndValidate() {
        mutationStore = mutationStoreInput.get();
        site = siteInput.get();
        mode = modeInput.get();

        if (!mode.equals("mutations") && !mode.equals("roundtrips")
                && !mode.equals("total") && !mode.equals("totalroundtrips")
                && !mode.equals("totalconstant") && !mode.equals("totalsingleton")) {
            throw new IllegalArgumentException("mode must be 'mutations', 'roundtrips', 'total', "
                    + "'totalroundtrips', 'totalconstant', or 'totalsingleton', got '" + mode + "'");
        }

        if (mode.equals("totalconstant") || mode.equals("totalsingleton")) {
            siteSelected = classifySites(mode.equals("totalconstant"));
        }

        if (mode.equals("mutations") || mode.equals("roundtrips")) {
            if (taxonInput.get() == null) {
                throw new IllegalArgumentException("taxon is required when mode is '" + mode + "'");
            }
            TreeInterface tree = treeInput.get();
            int taxonIndex = tree.getTaxonset().getTaxonIndex(taxonInput.get());
            nodeId = tree.getNode(taxonIndex).getNr();
        }
    }

    @Override
    public void init(PrintStream out) {
        String label = switch (mode) {
            case "roundtrips" -> "roundTripPairs." + taxonInput.get();
            case "mutations" -> "mutations." + taxonInput.get();
            case "totalroundtrips" -> "totalRoundTripPairs";
            case "totalconstant" -> "mutationsOnConstantSites";
            case "totalsingleton" -> "mutationsOnSingletonSites";
            default -> "totalMutations";
        };
        out.print(label + "\t");
    }

    @Override
    public void log(long sample, PrintStream out) {
        switch (mode) {
            case "roundtrips" -> {
                List<int[]> pairs = MutationMoveController.findMutationPairsAtSite(mutationStore, nodeId, site);
                out.print(pairs.size() + "\t");
            }
            case "mutations" -> out.print(countMutationsAtSite() + "\t");
            case "totalroundtrips" -> out.print(mutationStore.getMutationPairs().size() + "\t");
            case "totalconstant", "totalsingleton" -> out.print(countSelectedMutations() + "\t");
            default -> out.print(countTotalMutations() + "\t");
        }
    }

    private int countTotalMutations() {
        int total = 0;
        for (int count : mutationStore.getMutationCountsPerSiteReadOnly()) {
            total += count;
        }
        return total;
    }

    // constant: the observed pattern shows at most one state, so every mutation the history
    // puts there is self-cancelling or sits inside an unknown subtree, and none of them is
    // visible in the data. singleton: exactly one taxon carries a derived state
    private boolean[] classifySites(boolean wantConstant) {
        Alignment data = mutationStore.dataInput.get();
        int nSites = data.getSiteCount();
        int nTaxa = data.getTaxonCount();
        int stateCount = data.getDataType().getStateCount();

        // classify once per pattern, then fan out to the sites that use it
        int nPatterns = data.getPatternCount();
        boolean[] patternSelected = new boolean[nPatterns];
        int[] counts = new int[stateCount];
        for (int p = 0; p < nPatterns; p++) {
            java.util.Arrays.fill(counts, 0);
            int known = 0;
            for (int taxon = 0; taxon < nTaxa; taxon++) {
                int code = data.getPattern(taxon, p);
                if (code < stateCount) {
                    counts[code]++;
                    known++;
                }
            }
            int distinct = 0;
            int majority = 0;
            for (int k = 0; k < stateCount; k++) {
                if (counts[k] > 0) {
                    distinct++;
                }
                if (counts[k] > majority) {
                    majority = counts[k];
                }
            }
            boolean constant = distinct <= 1;
            patternSelected[p] = wantConstant ? constant : (!constant && known - majority == 1);
        }

        boolean[] selected = new boolean[nSites];
        for (int s = 0; s < nSites; s++) {
            selected[s] = patternSelected[data.getPatternIndex(s)];
        }
        return selected;
    }

    private int countSelectedMutations() {
        int total = 0;
        int[] perSite = mutationStore.getMutationCountsPerSiteReadOnly();
        for (int s = 0; s < perSite.length && s < siteSelected.length; s++) {
            if (siteSelected[s]) {
                total += perSite[s];
            }
        }
        return total;
    }

    private int countMutationsAtSite() {
        int count = 0;
        int total = mutationStore.getMutationCount(nodeId);
        for (int i = 0; i < total; i++) {
            if (mutationStore.getSiteIndex(nodeId, i) == site) {
                count++;
            }
        }
        return count;
    }

    @Override
    public void close(PrintStream out) {
    }
}