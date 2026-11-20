package mixedemat.mutations;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.io.PrintStream;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.core.Input.Validate;
import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.Tree;
import beast.base.evolution.tree.TreeInterface;
import beast.base.inference.StateNode;

@Description("This class stores information about mutations")

public class MutationStore extends StateNode {
	
	// Inputs for XML parsing
    public final Input<Tree> treeInput = new Input<>(
        "tree", "Tree used to structure branch arrays", Validate.REQUIRED);

    public final Input<Alignment> dataInput = new Input<>(
        "data", "Sequence data used to initialize sites and taxons", Validate.OPTIONAL);
    
	// [nodeId][index]
    // index corresponds to the mutation event we are discussing
	public int[][] siteIndices;
	private byte[][] fromStates;
	private byte[][] toStates;
	private int[] mutationCounts; // number of mutations per branch
	private double[][] mutationTimes; // relative position of each mutation along its branch
	// (fraction in [0,1] where 0 = parent end, 1 = child end)
	private byte[] rootStates; // ancestral states for sites
	
	// save gamma site categories
	private byte[] siteCategory;
	private byte[] storedSiteCategory;
	
	private int[] mutationCountsPerSiteCache;

	// the sites carrying two or more mutations, and each site's slot in that list, -1 when
	// it is not in it. kept up to date as the counts move, since the consumers want the
	// handful of sites in the set and rebuilding it means scanning every site in the
	// alignment, which costs far more than the work it feeds
	private int[] multiMutationSites;
	private int[] multiMutationSlot;
	private int multiMutationCount;

	// the sites carrying at least one mutation. same bookkeeping as above with a threshold
	// of one, so an operator can draw a site that actually has something to move instead of
	// scanning the whole alignment
	private int[] activeSites;
	private int[] activeSlot;
	private int activeCount;
	private int[] storedMutationCountsPerSiteCache;
	
	// these variables track which branches mutations are on
	// can look this up when calculating likelihoods instead of iterating through tree
	private int[][] siteMutationNodeIds;
	private int[][] storedSiteMutationNodeIds;

	// Backup state arrays for MCMC store/restore operations
    private int[][] storedSiteIndices;
    private byte[][] storedFromStates;
    private byte[][] storedToStates;
    private int[] storedMutationCounts;
    private double[][] storedMutationTimes;
    private byte[] storedRootStates;
    
    private Integer touchedSite = null;
    private boolean touchedSiteWasConstant = false;
    private byte touchedSiteOldRootState = -1;
    
    // caching
    int[] savedNodes;
    int nSavedNodes;
    boolean[] nodeSaved;
    
    int[] savedSites;
    int nSavedSites;
    boolean[] siteSaved;
    
    public Integer getTouchedSite() { return touchedSite; }
    public boolean wasTouchedSiteConstant() { return touchedSiteWasConstant; }
    public byte getTouchedSiteOldRootState() { return touchedSiteOldRootState; }
    
    private boolean undoLogOpen = false;
    
    // starts true so the very first store() call always takes a real snapshot
    private boolean changedSinceLastStore = true;

    // make a mutation object to hold information about a single mutation event
    public record Mutation(int nodeId, int site, byte fromState, byte toState, double time) {}
    
    public Mutation getMutation(int nodeId, int index) {
    	return new Mutation(nodeId, siteIndices[nodeId][index], fromStates[nodeId][index],
    			toStates[nodeId][index], mutationTimes[nodeId][index]);
    }
    
    public List <Mutation> getMutationOnBranch(int nodeId) {
    	int count = mutationCounts[nodeId];
    	List<Mutation> mutations = new ArrayList<>(count);
    	for (int index = 0; index < count; index++) {
    		mutations.add(getMutation(nodeId, index));
    	}
    	return mutations;
    }
	
	private final int initialCapacityPerBranch = 16; // 16 may be a safe start since most branches won't have near 16 mutations
	private final int initialCapacityPerSite = 4; // most sites won't have near this many mutations
	
	public MutationStore() {	
		
	}
	
	public MutationStore(int maxNodeCount, int initialCapacityPerBranch) {
	}
	
	public void setRootState(int site, byte newState) {
		startEditing(null);
		
		// mark site and node as touched
		touchSite(site);
		
		rootStates[site] = newState;
		setEverythingDirty(true);
		
		changedSinceLastStore = true;
	}
	
	public void setSiteCategory(int site, byte category) {
		startEditing(null);
		
		touchSite(site);
		
		siteCategory[site] = category;
		setEverythingDirty(true);
	}

	@Override
	public void initAndValidate() {
		if (treeInput.get() == null) {
			return;
		}
		
		// set sizes based on number of nodes in tree
		int maxNodes = treeInput.get().getNodeCount();
		
		if (treeInput.get() == null || dataInput.get() == null) {
			throw new IllegalArgumentException("dataInput and treeInput must be provided in " + getClass().getName());
		}
		
		initializeArrays(maxNodes);	
		
		// initialize random mutations
		initializeMutations();
	}

	private void initializeMutations() {
		// start by checking for 0 site alignment or no tree
		if (dataInput.get() == null || treeInput.get() == null) {
			return;
		}
		
		Alignment alignment = dataInput.get();
		TreeInterface tree = treeInput.get();
		
		int siteCount = alignment.getSiteCount();
		int taxonCount = alignment.getTaxonCount();
		
		// initialize mutations on tip branches
		// start by mapping taxon indices to nodes
		
		Node[] taxonNodes = new Node[taxonCount];
		for (Node leaf : tree.getExternalNodes()) {
			// map by name
		    int taxon = alignment.getTaxonIndex(leaf.getID());
		    if (taxon < 0) {
		        throw new IllegalArgumentException("Tree tip \"" + leaf.getID() + "\" not found in alignment taxa");
		    }
		    taxonNodes[taxon] = leaf;
		}
		
		for (int site = 0; site < siteCount; site++) {
			int patternIndex = alignment.getPatternIndex(site);
			
			// find the most common state (default to ancestral state for initialization)
			int[] stateCounts = new int[4];
			for (int taxon = 0; taxon < taxonCount; taxon++) {
				byte state = (byte) alignment.getPattern(patternIndex)[taxon];
				if (state >= 0&& state < 4) {
					// TODO: don't use unknown state for now
					stateCounts[state]++;
				}
			}
			
			// take maximum of state list
			byte baseState = 0;
			int maxCount = -1;
			for (byte s = 0; s < 4; s++) {
				if (stateCounts[s] > maxCount) {
					maxCount = stateCounts[s];
					baseState = s;
				}
			}
			assert (maxCount != -1);
			
			rootStates[site] = baseState; // populate rootStates
			
			// add mutation to top of the tip branches for any taxon that has a derived state
			// t = 0 is at parent node, t = 1 is at end of branch (fraction of branch's current length)
			for (int taxon = 0; taxon < taxonCount; taxon++) {
				byte observedState = (byte) alignment.getPattern(taxon, patternIndex);
				
				// if the state is not unknown and different from the base state
				if (observedState >= 0 && observedState < 4 && observedState != baseState) {
					Node tipNode = taxonNodes[taxon];
					addMutationToNode(tipNode.getNr(), site, baseState, observedState);
				}
			}
		}
	}
	
	public void addMutationToNode(int nodeId, int site, byte fromState, byte toState) {
		int count = mutationCounts[nodeId];

		// expand if > 16 mutations
		if (count >= siteIndices[nodeId].length) {
			int newCapacity = siteIndices[nodeId].length * 2;
			siteIndices[nodeId] = Arrays.copyOf(siteIndices[nodeId], newCapacity);
			fromStates[nodeId] = Arrays.copyOf(fromStates[nodeId], newCapacity);
			toStates[nodeId] = Arrays.copyOf(toStates[nodeId], newCapacity);
			mutationTimes[nodeId] = Arrays.copyOf(mutationTimes[nodeId], newCapacity);
		}

		// update arrays containing mutation information
		siteIndices[nodeId][count] = site;
		fromStates[nodeId][count] = fromState;
		toStates[nodeId][count] = toState;
		mutationCounts[nodeId] = count + 1;
		mutationCountsPerSiteCache[site]++;
		refreshMultiMutationMembership(site);
		mutationTimes[nodeId][count] = 0.5; // initialize mutation times to 0.5 (exactly halfway between root and tip; time goes root --> tips)
		addSiteMutationNodeId(site, nodeId);

		changedSinceLastStore = true;
	}

	private void addSiteMutationNodeId(int site, int nodeId) {
		int siteCount = mutationCountsPerSiteCache[site]; // already incremented by the caller
		if (siteCount > siteMutationNodeIds[site].length) {
			siteMutationNodeIds[site] = Arrays.copyOf(siteMutationNodeIds[site], siteMutationNodeIds[site].length * 2);
		}
		siteMutationNodeIds[site][siteCount - 1] = nodeId;
	}

	// swaps with the last valid entry and shrinks the list
	// order doesn't matter
	private void removeSiteMutationNodeId(int site, int nodeId, int oldSiteCount) {
		int[] nodeIds = siteMutationNodeIds[site];
		for (int i = 0; i < oldSiteCount; i++) {
			if (nodeIds[i] == nodeId) {
				nodeIds[i] = nodeIds[oldSiteCount - 1];
				break;
			}
		}
	}

	private void initializeArrays(int maxNodes) {
		siteIndices = new int[maxNodes][initialCapacityPerBranch];
        fromStates = new byte[maxNodes][initialCapacityPerBranch];
        toStates = new byte[maxNodes][initialCapacityPerBranch];
        mutationCounts = new int[maxNodes];
        mutationTimes = new double[maxNodes][initialCapacityPerBranch];

        int siteCount = dataInput.get().getSiteCount();
        siteCategory = new byte[siteCount];
        storedSiteCategory = new byte[siteCount];
        
        rootStates = new byte[siteCount];
        storedRootStates = new byte[siteCount];
        
        mutationCountsPerSiteCache = new int[siteCount];
        storedMutationCountsPerSiteCache = new int[siteCount];

        multiMutationSites = new int[siteCount];
        multiMutationSlot = new int[siteCount];
        Arrays.fill(multiMutationSlot, -1);
        multiMutationCount = 0;

        activeSites = new int[siteCount];
        activeSlot = new int[siteCount];
        Arrays.fill(activeSlot, -1);
        activeCount = 0;
        
        siteMutationNodeIds = new int[siteCount][initialCapacityPerSite];
        storedSiteMutationNodeIds = new int[siteCount][initialCapacityPerSite];

        storedSiteIndices = new int[maxNodes][initialCapacityPerBranch];
        storedFromStates = new byte[maxNodes][initialCapacityPerBranch];
        storedToStates = new byte[maxNodes][initialCapacityPerBranch];
        storedMutationCounts = new int[maxNodes];
        storedMutationTimes = new double[maxNodes][initialCapacityPerBranch];
        
        nodeSaved = new boolean[maxNodes];
        savedNodes = new int[maxNodes];
        siteSaved = new boolean[siteCount];
        savedSites = new int[siteCount];
        nSavedNodes = 0;
        nSavedSites = 0;
	}
	
	// save branch nodeId's mutations before this proposal changes them
	private void touchNode(int nodeId) {
	    if (nodeSaved[nodeId]) {
	        return;
	    }
	    nodeSaved[nodeId] = true;
	    savedNodes[nSavedNodes++] = nodeId;

	    int count = mutationCounts[nodeId];
	    storedMutationCounts[nodeId] = count;
	    if (storedSiteIndices[nodeId].length < count) {
	        // the live rows may have grown; size the save rows to match
	        int capacity = siteIndices[nodeId].length;
	        storedSiteIndices[nodeId] = new int[capacity];
	        storedFromStates[nodeId] = new byte[capacity];
	        storedToStates[nodeId] = new byte[capacity];
	        storedMutationTimes[nodeId] = new double[capacity];
	    }
	    System.arraycopy(siteIndices[nodeId], 0, storedSiteIndices[nodeId], 0, count);
	    System.arraycopy(fromStates[nodeId], 0, storedFromStates[nodeId], 0, count);
	    System.arraycopy(toStates[nodeId], 0, storedToStates[nodeId], 0, count);
	    System.arraycopy(mutationTimes[nodeId], 0, storedMutationTimes[nodeId], 0, count);
	}
	
	// save site's per-site data before this proposal changes it
	private void touchSite(int site) {
	    if (siteSaved[site]) {
	        return;
	    }
	    siteSaved[site] = true;
	    savedSites[nSavedSites++] = site;

	    storedRootStates[site] = rootStates[site];
	    storedSiteCategory[site] = siteCategory[site];
	    int count = mutationCountsPerSiteCache[site];
	    storedMutationCountsPerSiteCache[site] = count;
	    if (storedSiteMutationNodeIds[site].length < count) {
	        storedSiteMutationNodeIds[site] = new int[siteMutationNodeIds[site].length];
	    }
	    System.arraycopy(siteMutationNodeIds[site], 0, storedSiteMutationNodeIds[site], 0, count);
	}
	
	// net change in total mutations since store(), from the branches the current proposal touched (diagnostics only)
	public int pendingCountDelta() {
		int delta = 0;
		for (int k = 0; k < nSavedNodes; k++) {
			int n = savedNodes[k];
			delta += mutationCounts[n] - storedMutationCounts[n];
		}
		return delta;
	}

	// accessors
	public int getMutationCount(int nodeId) {
		return mutationCounts[nodeId];
	}
	
	public int[] getAllMutationCounts() {
		return mutationCounts;
	}
	
	public int getSiteIndex(int nodeId, int index) {
		return siteIndices[nodeId][index];
	}
	
	public byte getFromState(int nodeId, int index) {
		return fromStates[nodeId][index];
	}
	
	/**
	 * The state a mutation really starts from: the to-state of the previous mutation at its site on the
	 * branch, or, for the first one, the state the branch inherits from above. The stored fromState is only a
	 * label: nothing updates it when the tree changes, and a topology move can change what a branch inherits
	 * (a moved subtree now hangs from a parent in a different state) without touching the label. The
	 * likelihood already works from the inherited state, so anything that decides what is a chain, a round
	 * trip or an allowed intermediate state has to as well.
	 */
	public byte getTrueFromState(int nodeId, int index) {
		int site = siteIndices[nodeId][index];
		double time = mutationTimes[nodeId][index];
		int count = mutationCounts[nodeId];
		int previous = -1;
		double previousTime = -1.0;
		for (int i = 0; i < count; i++) {
			if (i != index && siteIndices[nodeId][i] == site
					&& mutationTimes[nodeId][i] < time && mutationTimes[nodeId][i] > previousTime) {
				previous = i;
				previousTime = mutationTimes[nodeId][i];
			}
		}
		if (previous >= 0) {
			return toStates[nodeId][previous];
		}
		return getStateAtTime(nodeId, site, -1.0); // before any mutation on the branch: what it inherits
	}

	public byte getToState(int nodeId, int index) {
		return toStates[nodeId][index];
	}
	
	public double getMutationTimes(int nodeId, int index) {
		return mutationTimes[nodeId][index];
	}
	
	public double[] getAllMutationTimesOnBranch(int nodeId) {
		return mutationTimes[nodeId];
	}
	
	public void setNewTime(int nodeId, int mutationIndex, double newTime) {
		// update mutation position (fraction of branch length in [0,1])
		startEditing(null);
		
		touchNode(nodeId);
		
		mutationTimes[nodeId][mutationIndex] = newTime;
		
		setEverythingDirty(true); // mark as dirty for likelihood calculations
		changedSinceLastStore = true;
	}

	@Override
	public void init(PrintStream out) {
		// TODO Auto-generated method stub
	}

	@Override
	public void log(long sample, PrintStream out) {
		// TODO Auto-generated method stub
		
	}

	@Override
	public void close(PrintStream out) {
		// TODO Auto-generated method stub
		
	}

	@Override
	public int getDimension() {
		// TODO Auto-generated method stub
		return 0;
	}

	@Override
	public double getArrayValue(int dim) {
		// TODO Auto-generated method stub
		return 0;
	}

	@Override
	public void setEverythingDirty(boolean isDirty) {
		// TODO Auto-generated method stub
		super.setSomethingIsDirty(isDirty);
		if (!isDirty) {
			undoLogOpen = false; // BEAST calls state.setEverythingDirty(false) after every accept or reject
		}
	}

	// ---------------------------------------------------------------------------------------------
	// state file support, so that beast -resume can restore the mutation history.
	// mutations saved by clade, not node number
	// clade is saved as 64-bit hash of tip set
	//
	// Layout of the text of the state node (whitespace separated):
	//   sites <nSites>  roots <nSites ints>  cats <nSites ints>  branches <k>
	//   then k times:  b <cladeHash> <count>  followed by count times  <site> <from> <to> <time>
	// Doubles are written with Double.toString, which restores them exactly.
	// ---------------------------------------------------------------------------------------------

	private static final class Branch {
		int[] sites; byte[] from; byte[] to; double[] times;
	}

	// the contents of a state file entry, parsed but not yet placed on a tree
	private static final class Snapshot {
		byte[] roots; byte[] cats;
		Map<Long, Branch> branches = new HashMap<>();
	}

	private Snapshot pendingSnapshot = null; // set by fromXML on the copy; consumed by assignFromFragile

	// splitmix64 finaliser: spreads tip numbers over 64 bits so that sums of them identify a set of tips
	private static long mixTip(int tip) {
		long z = (tip + 1) * 0x9E3779B97F4A7C15L;
		z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
		z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
		return z ^ (z >>> 31);
	}

	// clade key of every node of the tree, indexed by node number
	private static long[] cladeKeys(Tree tree) {
		long[] keys = new long[tree.getNodeCount()];
		fillCladeKeys(tree.getRoot(), keys);
		return keys;
	}

	private static long fillCladeKeys(Node node, long[] keys) {
		long key;
		if (node.isLeaf()) {
			key = mixTip(node.getNr());
		} else {
			key = 0;
			for (Node child : node.getChildren()) {
				key += fillCladeKeys(child, keys);
			}
		}
		keys[node.getNr()] = key;
		return key;
	}

	@Override
	public String toXML() {
		StringBuilder sb = new StringBuilder();
		int nSites = rootStates.length;
		long[] keys = cladeKeys(treeInput.get());
		int branches = 0;
		for (int nodeId = 0; nodeId < mutationCounts.length; nodeId++) {
			if (mutationCounts[nodeId] > 0) branches++;
		}
		sb.append("sites ").append(nSites).append(" roots");
		for (int site = 0; site < nSites; site++) sb.append(' ').append(rootStates[site]);
		sb.append(" cats");
		for (int site = 0; site < nSites; site++) sb.append(' ').append(siteCategory[site]);
		sb.append(" branches ").append(branches);
		for (int nodeId = 0; nodeId < mutationCounts.length; nodeId++) {
			int count = mutationCounts[nodeId];
			if (count == 0) continue;
			long key = keys[nodeId];
			sb.append(" b ").append(key).append(' ').append(count);
			for (int i = 0; i < count; i++) {
				sb.append(' ').append(siteIndices[nodeId][i])
				  .append(' ').append(fromStates[nodeId][i])
				  .append(' ').append(toStates[nodeId][i])
				  .append(' ').append(mutationTimes[nodeId][i]);
			}
		}
		return "<statenode id='" + getID() + "'>" + sb + "</statenode>\n";
	}

	// parses the text written by toXML. The tree is not needed here: placing the mutations on it is
	// assignFromFragile's job (the copy that fromXML is called on has no tree of its own).
	@Override
	public void fromXML(org.w3c.dom.Node node) {
		java.util.StringTokenizer tok = new java.util.StringTokenizer(node.getTextContent());
		Snapshot snap = new Snapshot();
		expectToken(tok, "sites");
		int nSites = Integer.parseInt(tok.nextToken());
		expectToken(tok, "roots");
		snap.roots = new byte[nSites];
		for (int site = 0; site < nSites; site++) snap.roots[site] = Byte.parseByte(tok.nextToken());
		expectToken(tok, "cats");
		snap.cats = new byte[nSites];
		for (int site = 0; site < nSites; site++) snap.cats[site] = Byte.parseByte(tok.nextToken());
		expectToken(tok, "branches");
		int branches = Integer.parseInt(tok.nextToken());
		for (int b = 0; b < branches; b++) {
			expectToken(tok, "b");
			long key = Long.parseLong(tok.nextToken());
			int count = Integer.parseInt(tok.nextToken());
			Branch br = new Branch();
			br.sites = new int[count];
			br.from = new byte[count];
			br.to = new byte[count];
			br.times = new double[count];
			for (int i = 0; i < count; i++) {
				br.sites[i] = Integer.parseInt(tok.nextToken());
				br.from[i] = Byte.parseByte(tok.nextToken());
				br.to[i] = Byte.parseByte(tok.nextToken());
				br.times[i] = Double.parseDouble(tok.nextToken());
			}
			if (snap.branches.put(key, br) != null) {
				throw new IllegalArgumentException("state file lists clade " + key + " twice");
			}
		}
		pendingSnapshot = snap;
	}

	private static void expectToken(java.util.StringTokenizer tok, String expected) {
		String got = tok.hasMoreTokens() ? tok.nextToken() : "<end of text>";
		if (!got.equals(expected)) {
			throw new IllegalArgumentException("MutationStore state: expected '" + expected + "' but found '" + got + "'");
		}
	}

	// a store on the same tree and data, holding the same history
	@Override
	public StateNode copy() {
		MutationStore copy = new MutationStore();
		copy.setID(getID());
		copy.treeInput.setValue(treeInput.get(), copy);
		copy.dataInput.setValue(dataInput.get(), copy);
		copy.initializeArrays(mutationCounts.length);
		copy.assignFrom(this);
		return copy;
	}

	@Override
	public void assignTo(StateNode other) {
		((MutationStore) other).assignFrom(this);
	}

	@Override
	public void assignFrom(StateNode other) {
		copyFrom((MutationStore) other);
	}

	// used by State.restoreFromFile with the copy that fromXML was called on
	@Override
	public void assignFromFragile(StateNode other) {
		copyFrom((MutationStore) other);
	}

	// takes the whole history of other. If other holds a parsed state file entry it is placed on this
	// store's tree through the clade keys; otherwise the two stores share a tree and node numbers
	private void copyFrom(MutationStore other) {
		Snapshot snap = other.pendingSnapshot;
		for (int nodeId = 0; nodeId < mutationCounts.length; nodeId++) mutationCounts[nodeId] = 0;
		if (snap != null) {
			if (snap.roots.length != rootStates.length) {
				throw new IllegalArgumentException("state file has " + snap.roots.length + " sites but the alignment has " + rootStates.length);
			}
			long[] keys = cladeKeys(treeInput.get());
			Map<Long, Integer> nodeOfClade = new HashMap<>();
			for (int nodeId = 0; nodeId < keys.length; nodeId++) nodeOfClade.put(keys[nodeId], nodeId);
			for (Map.Entry<Long, Branch> e : snap.branches.entrySet()) {
				Integer nodeId = nodeOfClade.get(e.getKey());
				if (nodeId == null) {
					throw new IllegalStateException("mutation history in the state file is on a clade that is not in the restored tree: "
							+ "the tree must be listed before the mutation store in <state> so that it is restored first");
				}
				Branch b = e.getValue();
				setBranch(nodeId, b.sites, b.from, b.to, b.times);
			}
			System.arraycopy(snap.roots, 0, rootStates, 0, rootStates.length);
			System.arraycopy(snap.cats, 0, siteCategory, 0, siteCategory.length);
		} else {
			for (int nodeId = 0; nodeId < mutationCounts.length; nodeId++) {
				int count = other.mutationCounts[nodeId];
				setBranch(nodeId, Arrays.copyOf(other.siteIndices[nodeId], count), Arrays.copyOf(other.fromStates[nodeId], count),
						Arrays.copyOf(other.toStates[nodeId], count), Arrays.copyOf(other.mutationTimes[nodeId], count));
			}
			System.arraycopy(other.rootStates, 0, rootStates, 0, rootStates.length);
			System.arraycopy(other.siteCategory, 0, siteCategory, 0, siteCategory.length);
		}
		rebuildDerivedData();
		// nothing saved for undo any more, and the next store() must take a real snapshot
		for (int k = 0; k < nSavedNodes; k++) nodeSaved[savedNodes[k]] = false;
		for (int k = 0; k < nSavedSites; k++) siteSaved[savedSites[k]] = false;
		nSavedNodes = 0;
		nSavedSites = 0;
		undoLogOpen = false;
		changedSinceLastStore = true;
		setEverythingDirty(true);
	}

	// sets the mutations of one branch, growing its arrays if needed
	private void setBranch(int nodeId, int[] sites, byte[] from, byte[] to, double[] times) {
		int count = sites.length;
		int capacity = Math.max(initialCapacityPerBranch, siteIndices[nodeId].length);
		while (capacity < count) capacity *= 2;
		if (capacity != siteIndices[nodeId].length) {
			siteIndices[nodeId] = new int[capacity];
			fromStates[nodeId] = new byte[capacity];
			toStates[nodeId] = new byte[capacity];
			mutationTimes[nodeId] = new double[capacity];
		}
		System.arraycopy(sites, 0, siteIndices[nodeId], 0, count);
		System.arraycopy(from, 0, fromStates[nodeId], 0, count);
		System.arraycopy(to, 0, toStates[nodeId], 0, count);
		System.arraycopy(times, 0, mutationTimes[nodeId], 0, count);
		mutationCounts[nodeId] = count;
	}

	// recomputes everything derived from the per-branch arrays: the per-site counts, the branches
	// of each site, and the active and multi-mutation site sets
	private void rebuildDerivedData() {
		Arrays.fill(mutationCountsPerSiteCache, 0);
		Arrays.fill(multiMutationSlot, -1);
		multiMutationCount = 0;
		Arrays.fill(activeSlot, -1);
		activeCount = 0;
		for (int nodeId = 0; nodeId < mutationCounts.length; nodeId++) {
			for (int i = 0; i < mutationCounts[nodeId]; i++) {
				int site = siteIndices[nodeId][i];
				mutationCountsPerSiteCache[site]++;
				addSiteMutationNodeId(site, nodeId); // expects the count to be incremented already
			}
		}
		for (int site = 0; site < mutationCountsPerSiteCache.length; site++) {
			refreshMultiMutationMembership(site);
		}
	}

	@Override
	public int scale(double scale) {
		// TODO Auto-generated method stub
		return 0;
	}
	
	// helper function to remove a mutation
	public void removeMutation(int nodeId, int index) {
		startEditing(null);
		int site = siteIndices[nodeId][index];
		// mark site and node as touched
		touchNode(nodeId);
		touchSite(site);
		
		int count = mutationCounts[nodeId];
		if (index < 0 || index >= count) {
			throw new IndexOutOfBoundsException("invalid mutation index: " + index);
		}

		// shift elements left to overwrite removed mutation
		int numMoved = count - index - 1;
		if (numMoved > 0) {
			System.arraycopy(siteIndices[nodeId], index + 1, siteIndices[nodeId], index, numMoved);
	        System.arraycopy(fromStates[nodeId], index + 1, fromStates[nodeId], index, numMoved);
	        System.arraycopy(toStates[nodeId], index + 1, toStates[nodeId], index, numMoved);
	        System.arraycopy(mutationTimes[nodeId], index + 1, mutationTimes[nodeId], index, numMoved);
		}

		mutationCounts[nodeId]--;
		removeSiteMutationNodeId(site, nodeId, mutationCountsPerSiteCache[site]);
		mutationCountsPerSiteCache[site]--;
		refreshMultiMutationMembership(site);

		setEverythingDirty(true);
		
		changedSinceLastStore = true;
	}
	
	// helper function to add a mutation
	// time is a fraction of branch's length [0,1]
	public void addMutationToNode(int nodeId, int site, byte fromState, byte toState, double time) {
	    startEditing(null);
	    
	    // mark site and node as touched
		touchNode(nodeId);
		touchSite(site);
		
	    int count = mutationCounts[nodeId];

	    if (count >= siteIndices[nodeId].length) {
	        int newCapacity = siteIndices[nodeId].length * 2;
	        siteIndices[nodeId] = Arrays.copyOf(siteIndices[nodeId], newCapacity);
	        fromStates[nodeId] = Arrays.copyOf(fromStates[nodeId], newCapacity);
	        toStates[nodeId] = Arrays.copyOf(toStates[nodeId], newCapacity);
	        mutationTimes[nodeId] = Arrays.copyOf(mutationTimes[nodeId], newCapacity);
	    }

	    siteIndices[nodeId][count] = site;
	    fromStates[nodeId][count] = fromState;
	    toStates[nodeId][count] = toState;
	    mutationTimes[nodeId][count] = time;
	    mutationCounts[nodeId] = count + 1;
	    mutationCountsPerSiteCache[site]++;
	    refreshMultiMutationMembership(site);
	    addSiteMutationNodeId(site, nodeId);

	    setEverythingDirty(true);
	    
	    changedSinceLastStore = true;
	}
	
	// function to access state at site and time given mutation history
	// mutationTime is a fraction of the branch's length in [0,1]
	// 1.0 is child end, 0 is parent end
	public byte getStateAtTime(int nodeId, int site, double mutationTime) {
		TreeInterface tree = treeInput.get();
		Node node = tree.getNode(nodeId);
		if (node.isRoot()) {
			// fallback for root
			return getBaseStateAtNode(nodeId, site);
		}
		
		Node parentNode = node.getParent();
		int parentId = parentNode.getNr();
		
		// get state at parent node
		byte currentState = getBaseStateAtNode(parentId, site);
		
		// collect and sort existing mutations on this branch by time
		int count = mutationCounts[nodeId];
		if (count == 0) {
			return currentState; // if no mutations, no state change
		}
		
		// copy existing mutation times and states to be sorted
		int[] branchSites = siteIndices[nodeId];
		byte[] branchToStates = toStates[nodeId];
		double[] branchTimes = mutationTimes[nodeId];
		
		// go through mutations chronologically from parent to child
		// only the last mutation on the branch matters
		double bestTime = -1.0;
		for (int i = 0; i < count; i++) {
			if (branchSites[i] == site && branchTimes[i] <= mutationTime && branchTimes[i] >= bestTime) {
				// update current state if there was a mutation
				currentState = branchToStates[i];
				bestTime = branchTimes[i];
			}
		}
		
		return currentState;
	}

	// get state at node for a given site by tracing mutations
	private byte getBaseStateAtNode(int nodeId, int site) {
		TreeInterface tree = treeInput.get();
		Node node = tree.getNode(nodeId);
		
		// build path from node up to root
		List<Node> pathFromRoot = new ArrayList<>();
		Node current = node;
		while (current != null) {
			pathFromRoot.add(0, current); // add at index 0 so root is first
			current = current.getParent();
		}
		
		// start with ancestral root state
		byte state = rootStates[site];
		
		// traverse down root --> node, applying mutations
		for (Node pathNode : pathFromRoot) {
			int nId = pathNode.getNr();
			int count = mutationCounts[nId];
			
		    // apply the last mutation at this site on the branch
		    double bestTime = -1.0;
		    for (int i = 0; i < count; i++) {
		        if (siteIndices[nId][i] == site && mutationTimes[nId][i] >= bestTime) {
		            state = toStates[nId][i];
		            bestTime = mutationTimes[nId][i];
		        }
		    }
		}
		return state;
	}
	
	public void setFromState(int nodeId, int index, byte newFromState) {
		// set from state if needed based on what happened in mutation deletion operator
		startEditing(null);
		
		touchNode(nodeId);
		
		fromStates[nodeId][index] = newFromState;
		setEverythingDirty(true);
		
		changedSinceLastStore = true;
	}
	
	private byte getAncestralRootState(int site) {
		// get root sequence from the alignment
		assert (dataInput.get() != null);
		int patternIndex = dataInput.get().getPatternIndex(site);
		return (byte) dataInput.get().getPattern(0, patternIndex);
	}
	
	// if we already know the node is a root, just look up the state directly
	public byte getRootState(int site) {
	    return rootStates[site];
	}
	
	// if we already know the gamma site category by site, just look it up
	public byte getSiteCategory(int site) {
		return siteCategory[site];
	}
	
	public List<int[]> getMutationPairs() {
		List<int[]> pairs = new ArrayList<>();
		int nodeCount = treeInput.get().getNodeCount();
		
		for (int nd = 0; nd < nodeCount; nd++) {
			Node node = treeInput.get().getNode(nd);
			int nodeId = nd;
			
			if (node.isRoot()) {
				continue;
			}
			
			int count = getMutationCount(nodeId);
			if (count < 2) {
				continue;
			}
			
			// group branch's mutation indices by site
			Map<Integer, List<Integer>> mutationIndicesBySite = new HashMap<>();
			for (int i = 0; i < count; i++) {
				int site = getSiteIndex(nodeId, i);
				mutationIndicesBySite.computeIfAbsent(site,  k -> new ArrayList<>()).add(i);
			}
			
			for (List<Integer> indices : mutationIndicesBySite.values()) {
				if (indices.size() < 2) {
					continue;
				}

				// avoid double counting mutations
				addNonOverlappingPairs(nodeId, indices, pairs);
			}
		}
		return pairs;
	}

	// avoid over counting overlapping pairs
	// ex. X --> Y --> X --> Y --> X
	// should count as 2 pairs not 3
	private void addNonOverlappingPairs(int nodeId, List<Integer> indices, List<int[]> pairs) {
		indices.sort((x, y) -> Double.compare(
				getMutationTimes(nodeId, x),
				getMutationTimes(nodeId, y)));

		// stack of {state, eventIndex}; eventIndex == -1 marks the base state (no event to pair with)
		Deque<int[]> stack = new ArrayDeque<>();
		stack.push(new int[] {getFromState(nodeId, indices.get(0)), -1});

		for (int idx : indices) {
			byte to = getToState(nodeId, idx);
			int[] top = stack.peek();
			java.util.Iterator<int[]> it = stack.iterator();
			it.next(); // skip 'top'
			if (it.hasNext() && it.next()[0] == to) {
				stack.pop(); // 'top' is cancelled by this event
				if (top[1] != -1) {
					pairs.add(new int[] {nodeId, top[1], idx});
				}
			} else {
				stack.push(new int[] {to, idx});
			}
		}
	}
	
	public int[] getMutationCountsPerSite() {
		return Arrays.copyOf(mutationCountsPerSiteCache, mutationCountsPerSiteCache.length);
	}

	// just get the cached value, don't change anything
	public int[] getMutationCountsPerSiteReadOnly() {
		return mutationCountsPerSiteCache;
	}
	
	public void addMutationPair(int nodeId, int site, byte baseState, byte midState, double t1, double t2) {
	    addMutationToNode(nodeId, site, baseState, midState, t1);
	    addMutationToNode(nodeId, site, midState, baseState, t2);
	    changedSinceLastStore = true;
	}
	
	// removes two mutations on one branch (a round trip pair)
	public void removeMutationPair(int nodeId, int index1, int index2) {
	    int hi = Math.max(index1, index2);
	    int lo = Math.min(index1, index2);
	    removeMutation(nodeId, hi);
	    removeMutation(nodeId, lo);
	    
	    changedSinceLastStore = true;
	}
	
	// get a list of mutations on a branch and site
	public List<Integer> getMutationsAtSiteAndBranch(int nodeId, int site) {
		List<Integer> mutationIndices = new ArrayList<>();
		
		int count = getMutationCount(nodeId);
		for (int i = 0; i < count; i++) {
			if (getSiteIndex(nodeId, i) == site) {
				mutationIndices.add(i);
			}
		}
		return mutationIndices;
	}
	
	public int getMutationCountAtSite(int site) {
		return mutationCountsPerSiteCache[site];
	}

	// add or drop site from the two-or-more set to match its current count. removal swaps
	// the last entry into the freed slot, so the set is unordered -- callers that need a
	// definite order have to sort it themselves
	private void refreshMultiMutationMembership(int site) {
		int count = mutationCountsPerSiteCache[site];
		multiMutationCount = refreshMembership(site, count >= 2, multiMutationSites,
				multiMutationSlot, multiMutationCount);
		activeCount = refreshMembership(site, count >= 1, activeSites, activeSlot, activeCount);
	}

	private int refreshMembership(int site, boolean belongs, int[] members, int[] slotOf, int n) {
		int slot = slotOf[site];
		if (belongs && slot < 0) {
			slotOf[site] = n;
			members[n++] = site;
		} else if (!belongs && slot >= 0) {
			int moved = members[--n];
			members[slot] = moved;
			slotOf[moved] = slot;
			slotOf[site] = -1;
		}
		return n;
	}

	public int getActiveSiteCount() {
		return activeCount;
	}

	// live array, valid up to getActiveSiteCount(). not to be modified
	public int[] getActiveSitesReadOnly() {
		return activeSites;
	}

	public int getMultiMutationSiteCount() {
		return multiMutationCount;
	}

	// live array, valid up to getMultiMutationSiteCount(). not to be modified
	public int[] getMultiMutationSitesReadOnly() {
		return multiMutationSites;
	}

	// valid entries are [0, getMutationCountAtSite(site)); don't change anything, no copy
	public int[] getMutationBranchesAtSiteReadOnly(int site) {
		return siteMutationNodeIds[site];
	}
	
	public void clearTouchedSites() {
		touchedSite = null;
	}
	
	
	public void markTouchedSite(int site) {
	    touchedSite = site;
	    touchedSiteWasConstant = getMutationCountAtSite(site) == 0;
	    touchedSiteOldRootState = rootStates[site];
	}
	
	@Override
	protected void store() {
	    if (undoLogOpen && somethingIsDirty()) {
	        return;              // second store() in the same proposal (BEAST's storeCalculationNodes) must not wipe the undo list
	    }
	    undoLogOpen = true;
	    
		for (int k = 0; k < nSavedNodes; k++) {
			nodeSaved[savedNodes[k]] = false;
		}
		
		nSavedNodes = 0;
		
		for (int k = 0; k <nSavedSites; k++) {
			siteSaved[savedSites[k]] = false;
		}
		
		nSavedSites = 0;
	}

	@Override
	public void restore() {
		undoLogOpen = false;
	    for (int k = 0; k < nSavedNodes; k++) {
	        int n = savedNodes[k];
	        int count = storedMutationCounts[n];
	        mutationCounts[n] = count;
	        System.arraycopy(storedSiteIndices[n], 0, siteIndices[n], 0, count);
	        System.arraycopy(storedFromStates[n], 0, fromStates[n], 0, count);
	        System.arraycopy(storedToStates[n], 0, toStates[n], 0, count);
	        System.arraycopy(storedMutationTimes[n], 0, mutationTimes[n], 0, count);
	        nodeSaved[n] = false;
	    }
	    for (int k = 0; k < nSavedSites; k++) {
	        int s = savedSites[k];
	        rootStates[s] = storedRootStates[s];
	        siteCategory[s] = storedSiteCategory[s];
	        int count = storedMutationCountsPerSiteCache[s];
	        mutationCountsPerSiteCache[s] = count;
	        refreshMultiMutationMembership(s);
	        System.arraycopy(storedSiteMutationNodeIds[s], 0, siteMutationNodeIds[s], 0, count);
	        siteSaved[s] = false;
	    }
	    nSavedNodes = 0;
	    nSavedSites = 0;
	}
	

	@Override
	public void accept() {
		// accept move
		super.accept();
	}
	
}