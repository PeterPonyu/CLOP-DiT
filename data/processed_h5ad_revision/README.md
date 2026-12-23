# Held-out tissues of the zero-shot test

`MANIFEST.csv` lists the three datasets (kidney, cerebellum, fetal testis) with source, tissue and split. None of these tissues is in the training data;
`scripts/check_strict_ood.py` checks this. The files themselves are large and are not included. They come from CZ CELLxGENE Census (release 2024-07-01);
the dataset identifiers are in the last column.
