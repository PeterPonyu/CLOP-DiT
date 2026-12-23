# Additional analyses

Each folder holds one analysis: the script and the summary it wrote. The scripts read the embedding cache and the trained checkpoints, which are not part of this repository.

| Folder | Question |
|---|---|
| `abundance_fidelity` | Are cell types with few training cells generated less faithfully? |
| `annotation_confidence` | How confident are the cell-type annotations? |
| `cell_cap` | Does the limit of 3,000 or 10,000 cells per data set change the latent variance? |
| `clop_variants` | Do variants of the contrastive aligner change the generated cells? |
| `encoder_comparison` | How do scGPT-human, scGPT-pancancer and PCA embeddings differ within and between cell types? |
| `encoder_variance` | How much variance does the encoder keep, and does the number of variable genes matter? |
| `gaussian_baselines` | How do closed-form Gaussian baselines compare in latent and expression space? |
| `hvg_variance` | Does the gene-wise variance of generated and real cells agree? |
| `knn_confusion` | Which cell types are confused with each other? |
| `mixing_sweep` | Do generated cells help a classifier for rare types? |
| `organism_split` | Do the metrics differ between human and mouse cell types? |
| `rare_types` | Why does augmentation fail for some rare types? |
| `whitening_ablation` | What does whitening of the embeddings contribute? |
| `zero_shot` | Can the model generate cells of tissues it has not seen? |
