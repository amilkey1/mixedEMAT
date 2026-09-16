package mixedemat.logger;

import java.io.PrintStream;
import java.util.List;

import beast.base.core.BEASTObject;
import beast.base.core.Input;
import beast.base.core.Loggable;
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
                    + "or 'totalroundtrips' (self-cancelling pair count across the whole tree)", "roundtrips");

    private MutationStore mutationStore;
    private int nodeId;
    private int site;
    private String mode;

    @Override
    public void initAndValidate() {
        mutationStore = mutationStoreInput.get();
        site = siteInput.get();
        mode = modeInput.get();

        if (!mode.equals("mutations") && !mode.equals("roundtrips")
                && !mode.equals("total") && !mode.equals("totalroundtrips")) {
            throw new IllegalArgumentException(
                    "mode must be 'mutations', 'roundtrips', 'total', or 'totalroundtrips', got '" + mode + "'");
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