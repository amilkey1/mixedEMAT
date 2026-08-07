package mixedEMAT.mutations;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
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

// TODO: not sure if TreeLikelihood is the correct way to do this; doing this for now to access tree and alignment
public class MutationStore extends StateNode {
	
	// Inputs for XML parsing
    public final Input<Tree> treeInput = new Input<>(
        "tree", "Tree used to structure branch arrays", Validate.REQUIRED);

    public final Input<Alignment> dataInput = new Input<>(
        "data", "Sequence data used to initialize sites and taxons", Validate.OPTIONAL);
    
	// [nodeId][i]
	private int[][] siteIndices;
	private byte[][] fromStates;
	private byte[][] toStates;
	private int[] mutationCounts; // number of mutations per branch
	
	// Backup state arrays for MCMC store/restore operations
    private int[][] storedSiteIndices;
    private byte[][] storedFromStates;
    private byte[][] storedToStates;
    private int[] storedMutationCounts;
	
	private static final int initialCapacityPerBranch = 16; // 16 may be a safe start since most branches won't have near 16 mutations
	
	public MutationStore() {	
	}
	
	public MutationStore(int maxNodeCount, int initialCapacityPerBranch) {
		this.siteIndices = new int[maxNodeCount][initialCapacityPerBranch];
		this.fromStates = new byte[maxNodeCount][initialCapacityPerBranch];
		this.toStates = new byte[maxNodeCount][initialCapacityPerBranch];
		this.mutationCounts = new int[maxNodeCount];
	}

	@Override
	public void initAndValidate() {
		if (treeInput.get() == null) {
			return;
		}
		
		// set sizes based on number of nodes in tree
		int maxNodes = treeInput.get().getNodeCount();
		
		
		if (dataInput.get() != null) {
			initializeArrays(maxNodes);
			
			// initialize random mutations
			initializeMutations();
		}
	}

	private void initializeMutations() {
		// start by checking for 0 site alignment or no tree
		if (dataInput.get() == null || treeInput.get() == null) {
			return;
		}
		
		Alignment alignment = dataInput.get();
		TreeInterface tree = treeInput.get();
		
		int nodeCount = tree.getNodeCount();
		int siteCount = alignment.getSiteCount();
		int taxonCount = alignment.getTaxonCount();
		
		// make list of all non-root nodes
		List<Node> nonRootNodes = new ArrayList<>();
		for (int i = 0; i < nodeCount; i++) {
			Node node = tree.getNode(i);
			if (!node.isRoot()) {
				nonRootNodes.add(node);
			}
		}
		
		// get a random number
		Random rand = new Random();
		
		// loop over sites
		for (int site = 0; site < siteCount; site++) {
			// check if site is variable (if constant, don't initialize a mutation)
			// save the tip states
			Set<Byte> observedStates = new HashSet<>();
			for (int taxon = 0; taxon < taxonCount; taxon++) {
				// find pattern index
				int patternIndex = alignment.getPatternIndex(site);
				
				// find state
				byte state = (byte) alignment.getPattern(patternIndex)[taxon];
				
				// HashSet drops duplicates silently - only store unique states
				if (state >=0 && state < 4) { // don't count ambiguities
					observedStates.add(state);
				}
			}
			
			// if the site is variable, assign mutations on random branches
			if (observedStates.size() > 1) {
				List<Byte> statesList = new ArrayList<>(observedStates);
				
				// base state is arbitrarily the state at the first taxon
				byte baseState = statesList.get(0);
				
				// loop through the rest of the unique states and randomly add a mutation
				for (int s = 1; s < statesList.size(); s++) {
					// access the current state
					byte currState = statesList.get(s);
					
					// choose a random branch
					Node randomNode = nonRootNodes.get(rand.nextInt(nonRootNodes.size()));
					addMutationToNode(randomNode.getNr(), site, baseState, currState);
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
		}
		
		// update arrays containing mutation information
		siteIndices[nodeId][count] = site;
		fromStates[nodeId][count] = fromState;
		toStates[nodeId][count] = toState;
		mutationCounts[nodeId] = count + 1;
	}

	private void initializeArrays(int maxNodes) {
		siteIndices = new int[maxNodes][initialCapacityPerBranch];
        fromStates = new byte[maxNodes][initialCapacityPerBranch];
        toStates = new byte[maxNodes][initialCapacityPerBranch];
        mutationCounts = new int[maxNodes];

        storedSiteIndices = new int[maxNodes][initialCapacityPerBranch];
        storedFromStates = new byte[maxNodes][initialCapacityPerBranch];
        storedToStates = new byte[maxNodes][initialCapacityPerBranch];
        storedMutationCounts = new int[maxNodes];
	}
	
	// accessors
	public int getMutationCount(int nodeId) {
		return mutationCounts[nodeId];
	}
	
	public int getSiteIndex(int nodeId, int index) {
		return siteIndices[nodeId][index];
	}
	
	public byte getFromState(int nodeId, int index) {
		return fromStates[nodeId][index];
	}
	
	public byte getToState(int nodeId, int index) {
		return toStates[nodeId][index];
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
		
	}

	@Override
	public StateNode copy() {
		// TODO Auto-generated method stub
		return null;
	}

	@Override
	public void assignTo(StateNode other) {
		// TODO Auto-generated method stub
		
	}

	@Override
	public void assignFrom(StateNode other) {
		// TODO Auto-generated method stub
		
	}

	@Override
	public void assignFromFragile(StateNode other) {
		// TODO Auto-generated method stub
		
	}

	@Override
	public void fromXML(org.w3c.dom.Node node) {
		// TODO Auto-generated method stub
		
	}

	@Override
	public int scale(double scale) {
		// TODO Auto-generated method stub
		return 0;
	}

	@Override
	protected void store() {
		// TODO Auto-generated method stub
		
	}

	@Override
	public void restore() {
		// TODO Auto-generated method stub
		
	}
	
//	public void storeState() {
//		int maxNodes = mutationCounts.length;
//		System.arraycopy(mutationCounts, 0, storedMutationCounts, 0, maxNodes);
//		
//		for (int i = 0; i < maxNodes; i++) {
//			int count = mutationCounts[i];
//			if (storedSiteIndices[i].length < siteIndices[i].length) {
//				storedSiteIndices[i] = new int[siteIndices[i].length];
//				storedFromStates[i] = new byte[fromStates[i].length];
//				storedToStates[i] = new byte[toStates[i].length];
//			}
//			System.arraycopy(siteIndices[i], 0, storedSiteIndices[i], 0, count);
//			System.arraycopy(fromStates[i], 0, storedFromStates[i], 0, count);
//			System.arraycopy(toStates[i], 0, storedToStates[i], 0, count);
//		}
//	}
	
	// --- StateNode Overrides ---

//    @Override
//    public int getDimension() {
//        return mutationCounts != null ? mutationCounts.length : 1;
//    }

//    @Override
//    public void setEverythingDirty(boolean isDirty) {
//    }

//    @Override
//    public StateNode copy() {
//    	MutationStore copy = new MutationStore();
//    	copy.initAndValidate();
//    	copy.assignFrom(this);
//    	return copy;
//    }

//    @Override
//    public void restore() {
//        int maxNodes = storedMutationCounts.length;
//        System.arraycopy(storedMutationCounts, 0, mutationCounts, 0, maxNodes);
//
//        for (int i = 0; i < maxNodes; i++) {
//            int count = storedMutationCounts[i];
//            System.arraycopy(storedSiteIndices[i], 0, siteIndices[i], 0, count);
//            System.arraycopy(storedFromStates[i], 0, fromStates[i], 0, count);
//            System.arraycopy(storedToStates[i], 0, toStates[i], 0, count);
//        }
//    }

//    @Override
//    public void assignFrom(StateNode other) {
//        if (other instanceof MutationStore) {
//            MutationStore store = (MutationStore) other;
//            int maxNodes = store.mutationCounts.length;
//
//            if (this.mutationCounts == null || this.mutationCounts.length != maxNodes) {
//                initializeArrays(maxNodes);
//            }
//
//            System.arraycopy(store.mutationCounts, 0, this.mutationCounts, 0, maxNodes);
//
//            for (int i = 0; i < maxNodes; i++) {
//                int count = store.mutationCounts[i];
//                if (this.siteIndices[i].length < store.siteIndices[i].length) {
//                    this.siteIndices[i] = new int[store.siteIndices[i].length];
//                    this.fromStates[i] = new byte[store.fromStates[i].length];
//                    this.toStates[i] = new byte[store.toStates[i].length];
//                }
//                System.arraycopy(store.siteIndices[i], 0, this.siteIndices[i], 0, count);
//                System.arraycopy(store.fromStates[i], 0, this.fromStates[i], 0, count);
//                System.arraycopy(store.toStates[i], 0, this.toStates[i], 0, count);
//            }
//        }
//    }

//    @Override
//    public void assignFromFragile(StateNode other) {
//        assignFrom(other);
//    }

//    @Override
//    public int scale(double scale) {
//        throw new UnsupportedOperationException("MutationStore cannot be scaled directly.");
//    }
    
//    @Override
//    public void assignTo(StateNode other) {
//    	if (other instanceof MutationStore) {
//    		((MutationStore) other).assignFrom(this);
//    	}
//    }
    
//    @Override
//    public double getArrayValue(int i) {
//        // Returns total mutation count on node/branch i
//        if (mutationCounts != null && i >= 0 && i < mutationCounts.length) {
//            return mutationCounts[i];
//        }
//        return 0.0;
//    }
    
//    @Override
//    public void store() {
//    	storeState();
//    }
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
}