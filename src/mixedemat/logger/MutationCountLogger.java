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
            "taxon", "taxon whose branch is logged", Input.Validate.REQUIRED);
    final public Input<Integer> siteInput = new Input<>(
            "site", "site index within the alignment", 0);
    final public Input<String> modeInput = new Input<>(
            "mode", "'mutations' (raw count) or 'roundtrips' (self-cancelling pair count)", "roundtrips");

    private MutationStore mutationStore;
    private int nodeId;
    private int site;
    private boolean logRoundTrips;

    @Override
    public void initAndValidate() {
        mutationStore = mutationStoreInput.get();
        site = siteInput.get();

        String mode = modeInput.get();
        if (mode.equals("roundtrips")) {
            logRoundTrips = true;
        } else if (mode.equals("mutations")) {
            logRoundTrips = false;
        } else {
            throw new IllegalArgumentException("mode must be 'mutations' or 'roundtrips', got '" + mode + "'");
        }

        TreeInterface tree = treeInput.get();
        int taxonIndex = tree.getTaxonset().getTaxonIndex(taxonInput.get());
        nodeId = tree.getNode(taxonIndex).getNr();
    }

    @Override
    public void init(PrintStream out) {
        out.print((logRoundTrips ? "roundTripPairs." : "mutations.") + taxonInput.get() + "\t");
    }

    @Override
    public void log(long sample, PrintStream out) {
        if (logRoundTrips) {
            List<int[]> pairs = MutationMoveController.findMutationPairsAtSite(mutationStore, nodeId, site);
            out.print(pairs.size() + "\t");
        } else {
            out.print(countMutationsAtSite() + "\t");
        }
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