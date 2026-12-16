#### mixedEMAT package for [BEAST2](https://www.beast2.org/)

mixedEMAT is a [BEAST2](https://www.beast2.org/) package that calculates likelihoods through the Felsenstein pruning algorithm for parsimony-informative sites and through explicit mutation annotated trees (EMATs) for parsimony-uninformative sites.

Analyses are set up by editing an XML file directly.

#### Installation
You can use mixedEMAT through the following steps:
- git clone https://github.com/amilkey1/mixedEMAT/ in the package folder of your BEAST2 installation (for Mac, this is often /Users/<username>/Library/Application Support/BEAST/2.7/)
- Run ant build from the mixedEMAT directory

#### Using mixedEMAT
You can use the xml file in the `examples` folder as a reference. Key steps are splitting the alignment into parsimony informative and uninformative sites and adding mutation operators.

### Constant sites
Constant sites (without unknowns) can be routed to the Felsenstein likelihood or the EMAT likelihood. If a dataset has many mutations at constant sites, it may be more efficient to route these sites to the Felsenstein likelihood.

To move them to the Felsenstein likelihood, add fullyConstantSites="felsenstein" to the parsimony informative and uninformative alignments. Ex:

```
<data id="PIonly" fullyConstantSites="felsenstein" spec="mixedemat.alignment.SubtreePatternParsimonyFilteredAlignment" alignment="@SimDataset"
       	keepInformative="true"  keepConstant="false"/>
              
<data id="nonPI" fullyConstantSites="felsenstein"  spec="mixedemat.alignment.ParsimonyFilteredAlignment" alignment="@SimDataset"
       	keepInformative="false" keepConstant="false" includeConstantSites="true"/>
```

### Subtree pattern likelihoods
To use faster subtree pattern likelihoods, use 

```
<data id="PIonly" spec="mixedemat.alignment.SubtreePatternParsimonyFilteredAlignment"....
```

and
```
<distribution id="treeLikelihood" spec="mixedemat.likelihood.SubtreePatternTreeLikelihood"
                data="@PIonly" tree="@Tree.t:myTree" useSIMD="true">
      <siteModel idref="SiteModel"/>
      <branchRateModel idref="clock"/>
  </distribution>
```

### Interval scaling
To use faster coalescent interval calculations, replace `beast.base.evolution.tree.TreeIntervals` with `mixedemat.coalescent.IncrementalTreeIntervals`


### Caveats
The reported log likelihood includes a Jacobian term branch length for each mutation. The reported likelihood should not be used for model comparisons such as marginal likelihood estimation.

Likelihood scaling cannot be used with subtree pattern likelihoods. Subtree pattern likelihoods may not start with a random starting tree; UPGMA starting trees should be used.
