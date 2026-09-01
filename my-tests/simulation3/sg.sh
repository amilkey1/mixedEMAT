seq-gen -mGTR -l10000 -n1 -p1 -f 0.1 0.4 0.3 0.2  -r 1.0 3.0 2.0 1.0 3.0 4.0 -on -s 0.005 -z123 < tree.txt > simdata.nex

# -mHKY                       use the HKY substitution model
#                             (HKY, F84, GTR, JTT, WAG, PAM, BLOSUM, MTREV, CPREV or GENERAL)
# -l10000                     sequence length (number of sites to simulate)
# -n1                         number of data sets to simulate from this gene tree
# -p1                         number of data partitions
# -f 0.25 0.25 0.25 0.25      nucleotide frequencies
# -t2.0                       transition/transversion ratio (not the rate ratio!)
# -r 1.0 4.0 1.0 1.0 4.0 1.0  GTR exchangeabilities)
# -a0.5                       shape parameter of gamma among-site rate heterogeneity
# -i0.5                       proportion of invariable sites
# -z123579                    random number seed
# -on                         output format (on=nexus, op=phylip, or=relaxed phylip)
# -x paupblock.txt            insert contents of the file paupblock.txt after each simulated data set
# -s1.0                       branch length scaling factor (1.0 says to not scale branch lengths at all)
#
# tree.txt should look something like this:
# (A:1.0,B:1.0,((C:1.0,D:1.0):1.0,(E:1.0,F:1.0):1.0):1.0)
#
# paupblock.txt, if used, should look something like this:
# begin paup;
#   set crit=like;
#   lset nst=1 basefreq=equal rates=equal;
#   hsearch;
# end;
