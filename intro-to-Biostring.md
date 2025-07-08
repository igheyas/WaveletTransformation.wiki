Next steps
Go ahead and run your toy‐FASTA code now that the package is loaded. For example, in your R script:
```r
library(Biostrings)

# 1. Build a DNAStringSet
seqs_set <- DNAStringSet(c("ATGCGTACGTTAG",
                           "GGGAAACCCGGGTTT",
                           "TTATTAGCCG"))
names(seqs_set) <- c("seq1","seq2","seq3")

# 2. Write it to your target directory
out_path <- "C:/Users/IAGhe/OneDrive/Documents/Learning/bio/toy.fasta"
writeXStringSet(seqs_set, out_path)

# 3. Confirm it wrote correctly
cat(readLines(out_path), sep = "\n")

```
![image](https://github.com/user-attachments/assets/f0aab084-d89f-4388-afd8-5485a9726483)
```r
# 1. Load Biostrings
library(Biostrings)

# 2. Read your FASTA file
fasta_path <- "C:/Users/IAGhe/OneDrive/Documents/Learning/bio/toy.fasta"
seqs <- readDNAStringSet(fasta_path)

# 3. Compute GC counts and sequence lengths
#    letterFrequency(seqs, letters, as.prob=FALSE) gives raw counts
gc_counts    <- letterFrequency(seqs, letters = c("G","C"), as.prob = FALSE)
total_bases  <- width(seqs)   # vector of sequence lengths

# 4. Compute GC percentage
gc_percent <- rowSums(gc_counts) / total_bases * 100

# 5. Build a nice summary table
df_gc <- data.frame(
  Name       = names(seqs),
  Length     = total_bases,
  G_count    = gc_counts[, "G"],
  C_count    = gc_counts[, "C"],
  GC_count   = rowSums(gc_counts),
  GC_percent = round(gc_percent, 2)
)

print(df_gc)

```
### Output:
![image](https://github.com/user-attachments/assets/39f73d33-edf1-4f92-9c41-927765b86178)
