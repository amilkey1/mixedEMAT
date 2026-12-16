`test.xml` contains a basic xml file for the mixedEMAT package. Assuming BEAST2 and mixedEMAT are installed, it can be run:

`beast -overwrite test.xml`

`test_subtree.xml` contains the same xml with the subtree likelihood implementation along with the faster coalescent intervals. Assuming BEAST2, mixedEMAT, and TargetedBeast (https://github.com/nicfel/targetedbeast) are installed, it can be run:

`beast -overwrite test_subtree.xml`

This will produce .log, .trees, and .state files.
