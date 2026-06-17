# bang.awk: count how often each method is top-ranked (a "!" in its
# tier column) in far_trees.csv. The method's name sits one column
# left of the "!" (the *_win header), cached from line 1.
#   gawk -F, -f bang.awk far_trees.csv
NR==1 { for(i=1; i<=NF; i++) name[i]=$i; next }      # cache header
      { for(i=1; i<=NF; i++) if($i=="!") bang[name[i-1]]++ }
END   { for(m in bang) { k=m; sub(/_win/,"",k)
                         print bang[m], k | "sort -n" } }
