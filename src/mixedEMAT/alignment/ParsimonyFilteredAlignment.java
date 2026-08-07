package mixedEMAT.alignment;

import java.util.ArrayList;
import java.util.List;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.datatype.DataType;

@Description("Filters an alignment into parsimony informative or parsimony uninformative sites.")
public class ParsimonyFilteredAlignment extends Alignment {

    public final Input<Alignment> rawAlignmentInput = new Input<>(
            "alignment", 
            "The source alignment to filter.", 
            Input.Validate.REQUIRED);

    public final Input<Boolean> keepInformativeInput = new Input<>(
            "keepInformative", 
            "If true, retains only parsimony-informative sites. If false, retains uninformative sites.", 
            true);

    @Override
    public void initAndValidate() {
    	
        Alignment rawAlignment = rawAlignmentInput.get();
        
        // Check if source alignment exists and contains sites
        if (rawAlignment == null || rawAlignment.getSiteCount() == 0) {
            throw new IllegalArgumentException("Source alignment is null or empty!");
        }
        
        // 1. Initialize/clear stateCounts inherited from standard Alignment
        if (this.stateCounts == null) {
            this.stateCounts = new ArrayList<>();
        } else {
            this.stateCounts.clear();
        }

        // 2. Populate stateCounts from the source alignment or DataType
        boolean keepInformative = keepInformativeInput.get();
        
        this.taxaNames = rawAlignment.getTaxaNames();
        this.m_dataType = rawAlignment.getDataType();
        
        int siteCount = rawAlignment.getSiteCount();
        int taxonCount = rawAlignment.getTaxonCount();
        DataType dataType = rawAlignment.getDataType();
        
        int dataTypeStateCount = rawAlignment.getDataType().getStateCount();
        
        for (int i = 0; i < rawAlignment.getTaxonCount(); i++) {
            this.stateCounts.add(dataTypeStateCount);
        }
        
        List<Integer> selectedSiteIndices = new ArrayList<>();

        for (int site = 0; site < siteCount; site++) {
            boolean isInformative = isSiteInformative(rawAlignment, site, taxonCount, dataType);
            if (keepInformative == isInformative) {
                selectedSiteIndices.add(site);
            }
        }
        
        // account for possibility of 0 sites in either group
        if (selectedSiteIndices.isEmpty()) {
        	System.out.println(String.format("alignment %s is empty", getID()));
        	
        	// make up a new unknown site
        	this.counts = new ArrayList<>();
        	int unknownState = dataType.getStateCount();
        	
        	for (int i = 0; i < taxonCount; i++) {
                List<Integer> taxonStates = new ArrayList<>();
                taxonStates.add(unknownState);
                this.counts.add(taxonStates);
            }
        	
        	calcPatterns();
        	
        	// set pattern weight to 0 so this site will not get included in the likelihood calculation
        	this.patternWeight = new int[]{0};
        	
            return;
        }

        // Initialize pattern structures for the selected sites
        filterSites(rawAlignment, selectedSiteIndices);
        
    }
    
    @Override
    public int getSiteCount() {
        // Returns 0 if patternWeight is empty
        return (patternWeight == null || patternWeight.length == 0) ? 0 : super.getSiteCount();
    }
    
    @Override
    public int getPatternCount() {
        // Standard BEAST 2 TreeLikelihood checks getPatternCount() first
        return (patternWeight == null || patternWeight.length == 0) ? 0 : super.getPatternCount();
    }

    private boolean isSiteInformative(Alignment alignment, int siteIndex, int taxonCount, DataType dataType) {
        // Count frequencies of observed states at this site, ignoring ambiguous/gap codes
        int maxStateCode = dataType.getStateCount();
        int[] stateCounts = new int[maxStateCode];

        for (int taxon = 0; taxon < taxonCount; taxon++) {
            int state = alignment.getPattern(taxon, alignment.getPatternIndex(siteIndex));
            if (state >= 0 && state < maxStateCode) {
                stateCounts[state]++;
            }
        }

        // Check parsimony informative rule: >= 2 states each appearing >= 2 times
        int statesWithCountTwoOrMore = 0;
        for (int count : stateCounts) {
            if (count >= 2) {
                statesWithCountTwoOrMore++;
            }
        }

        return statesWithCountTwoOrMore >= 2;
    }

    private void filterSites(Alignment source, List<Integer> siteIndices) {
        int numTaxa = source.getTaxonCount();
        
        counts = new ArrayList<>();
        for (int i = 0; i < numTaxa; i++) {
            counts.add(new ArrayList<>());
        }

        for (int siteIdx : siteIndices) {
            int patternIdx = source.getPatternIndex(siteIdx);
            
            int[] patternStates = source.getPattern(patternIdx);
            
            for (int taxon = 0; taxon < numTaxa; taxon++) {
                counts.get(taxon).add(source.getPattern(taxon, patternIdx));
            }
        }

        // Calculate site pattern frequencies
        calcPatterns();
    }
}