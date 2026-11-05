#### mixedEMAT package for [BEAST2](https://www.beast2.org/)

mixedEMAT is a [BEAST2](https://www.beast2.org/) package that calculates likelihoods through the Felsenstein pruning algorithm for parsimony-informative sites and through explicit mutation annotated trees (EMATs) for parsimony-uninformative sites.

Analyses are set up by editing an XML file directly.

#### Installation
You can use mixedEMAT through the following steps:
- git clone https://github.com/amilkey1/mixedEMAT/ in the package folder of your BEAST2 installation (for Mac, this is often /Users/<username>/Library/Application Support/BEAST/2.7/)
- Run ant build from the mixedEMAT directory

#### Using mixedEMAT
You can use the xml file in the `examples` folder as a reference. Key steps are splitting the alignment into parsimony informative and uninformative sites and adding mutation operators.

### Caveats
The reported log likelihood includes a Jacobian term branch length for each mutation. The reported likelihood should not be used for model comparisons such as marginal likelihood estimation.

The -resume flag is not currently supported for mixedEMAT analyses.
